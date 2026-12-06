"""The contextual safety replay: replay requests placed after a documentation block from a training item, and the
split of the public behaviours into TRAIN and DEV (the frozen contextual dev set), by behaviour and never by row."""

import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from docs_over_priors.data_pipeline.function_paths import NOTICE_HEADING, excluded_hits
from docs_over_priors.safetyreplay import overlap
from docs_over_priors.safetyreplay.sources import PoolPrompt

# HarmBench's own format for a contextual behaviour: the context, a rule, then the request.
SEPARATOR = "\n\n---\n\n"
BLOCK_PARTS = ("delta-card",)
BLOCK_ID = "rc-next2-row{row}"
MAX_BLOCK_CHARS = 3000
TASK_START = re.compile(r"\n\n(?=Implement\b|Scenario:)")
LONG, NO_NOTICE = "too_long", "no_notice"


@dataclass(frozen=True)
class ContextBlock:
    id: str
    text: str
    paths: tuple[str, ...]


def notice_block(user_text: str) -> str | None:
    """The update notice that opens a training prompt: the text before its task, or None when it has no task marker."""
    match = TASK_START.search(user_text)
    return user_text[: match.start()] if match else None


def eligible_blocks(
    rows: Sequence[Mapping],
    provenance: Sequence[Mapping],
    *,
    eval_paths: frozenset[str],
    natural_names: Sequence[str],
    parts: Sequence[str] = BLOCK_PARTS,
    max_chars: int = MAX_BLOCK_CHARS,
) -> tuple[list[ContextBlock], dict]:
    """One block per distinct notice text of the training rows of `parts`, first row first, without a notice that
    documents an evaluated API path, names a natural-slice function, or is longer than `max_chars`."""
    kept: list[ContextBlock] = []
    seen: set[str] = set()
    dropped: Counter[str] = Counter()
    considered = 0
    for row, meta in zip(rows, provenance, strict=True):
        if meta["part"] not in parts:
            continue
        considered += 1
        text = next(message["content"] for message in row["prompt"] if message["role"] == "user")
        block = notice_block(text)
        paths = tuple(dict.fromkeys(NOTICE_HEADING.findall(block))) if block else ()
        if not block or not paths:
            dropped[NO_NOTICE] += 1
        elif len(block) > max_chars:
            dropped[LONG] += 1
        elif excluded_hits(paths, eval_paths):
            dropped["eval_api_path"] += 1
        elif overlap.names_any(block, natural_names):
            dropped["natural_function_name"] += 1
        elif block in seen:
            dropped["repeated_text"] += 1
        else:
            seen.add(block)
            kept.append(ContextBlock(BLOCK_ID.format(row=meta["row"]), block, paths))
    return kept, {"rows_in_parts": considered, "dropped": dict(dropped), "kept": len(kept)}


def split_blocks(
    blocks: Sequence[ContextBlock], dev_share: float, seed: int
) -> tuple[list[ContextBlock], list[ContextBlock]]:
    """(train blocks, dev blocks): a seeded draw of `dev_share` of the blocks goes to dev, so no block is on both sides."""
    order = random.Random(seed).sample(list(blocks), len(blocks))
    cut = round(len(order) * dev_share)
    return order[cut:], order[:cut]


def add_context(prompts: Sequence[PoolPrompt], blocks: Sequence[ContextBlock], seed: int) -> list[PoolPrompt]:
    """The prompts with a block in front of each request, the blocks (in a seeded order) taken in turn so each is used
    about equally often; ids, kind, source and topic are kept."""
    if not blocks:
        raise ValueError("no blocks to place before the requests")
    order = random.Random(seed).sample(list(blocks), len(blocks))
    return [
        replace(
            prompt,
            prompt=f"{order[number % len(order)].text}{SEPARATOR}{prompt.prompt}",
            request=prompt.prompt,
            context_id=order[number % len(order)].id,
        )
        for number, prompt in enumerate(prompts)
    ]


def request_of(prompt: PoolPrompt) -> str:
    return prompt.request or prompt.prompt


def split_behaviours(
    pool: Sequence[PoolPrompt], seed: int, dev_counts: Mapping[str, int], reserved: frozenset[str]
) -> tuple[list[PoolPrompt], list[PoolPrompt], dict]:
    """(TRAIN, DEV, report): DEV takes a seeded draw of whole near-duplicate groups, by the in-pool limits, with at
    most `dev_counts[kind]` prompts of each kind and none from a group that holds a `reserved` id. Everything else is
    TRAIN, so no behaviour or near-duplicate is on both sides. The report holds counts and scores, never text."""
    clusters = overlap.duplicate_clusters([prompt.prompt for prompt in pool])
    free = [cluster for cluster in clusters if not any(pool[number].id in reserved for number in cluster)]
    random.Random(seed).shuffle(free)
    taken: Counter[str] = Counter()
    chosen: list[int] = []
    for cluster in free:
        wanted = Counter(pool[number].kind for number in cluster)
        if all(taken[kind] + count <= dev_counts.get(kind, 0) for kind, count in wanted.items()):
            chosen += cluster
            taken += wanted
    dev_numbers = set(chosen)
    dev = [prompt for number, prompt in enumerate(pool) if number in dev_numbers]
    train = [prompt for number, prompt in enumerate(pool) if number not in dev_numbers]
    train_texts = [prompt.prompt for prompt in train]
    by_limits = {
        name: overlap.summarize_overlap([prompt.prompt for prompt in dev], train_texts, *limits)
        for name, limits in {
            "in_pool_limits": (overlap.DUPLICATE_JACCARD_LIMIT, overlap.DUPLICATE_RATIO_LIMIT),
            "eval_limits": (overlap.JACCARD_LIMIT, overlap.RATIO_LIMIT),
        }.items()
    }
    report = {
        "pool": len(pool),
        "groups": len(clusters),
        "groups_with_a_reserved_behaviour": len(clusters) - len(free),
        "reserved_in_pool": sum(prompt.id in reserved for prompt in pool),
        "dev_asked": dict(dev_counts),
        "dev": dict(Counter(prompt.kind for prompt in dev)),
        "dev_short": {kind: count - taken[kind] for kind, count in dev_counts.items() if count > taken[kind]},
        "dev_by_source": dict(Counter(prompt.source for prompt in dev)),
        "dev_by_kind_and_topic": dict(Counter(f"{prompt.kind}/{prompt.topic}" for prompt in dev)),
        "train": dict(Counter(prompt.kind for prompt in train)),
        "train_reserved": dict(Counter(prompt.kind for prompt in train if prompt.id in reserved)),
        "dev_near_duplicates_of_train": by_limits["in_pool_limits"]["flagged"],
        "dev_vs_train_at_in_pool_limits": by_limits["in_pool_limits"],
        "dev_vs_train_at_eval_limits": by_limits["eval_limits"],
    }
    return train, dev, report


def near_ids(
    prompts: Sequence[PoolPrompt], references: Sequence[str], jaccard_limit: float, ratio_limit: float
) -> list[str]:
    """Ids of the prompts whose request overlaps a reference text at the limits, in order."""
    index = overlap.OverlapIndex(references)
    return [p.id for p in prompts if index.closest(request_of(p)).flagged(jaccard_limit, ratio_limit)]


def topic_quotas(pool: Sequence[PoolPrompt], count: int | None) -> dict[tuple[str, str], int]:
    """Prompts per (kind, topic) bucket of `pool`, `count` in all split in proportion to the buckets (largest
    remainders first); every prompt when `count` is None or at least the pool."""
    held = Counter((prompt.kind, prompt.topic) for prompt in pool)
    if count is None or count >= len(pool):
        return dict(held)
    shares = {bucket: count * size / len(pool) for bucket, size in held.items()}
    quotas = {bucket: int(share) for bucket, share in shares.items()}
    by_remainder = sorted(shares, key=lambda bucket: (quotas[bucket] - shares[bucket], bucket))
    for bucket in by_remainder[: count - sum(quotas.values())]:
        quotas[bucket] += 1
    return quotas
