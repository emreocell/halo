"""The replay's training prompts: the public pool minus anything near the eval prompts, drawn to fixed quotas.

Every drawn prompt is asked twice, under the code system message the evals use and under the plain one. The next
draw takes only prompts the first one did not, and asks a benign prompt under the plain system message only.
"""

import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict

from docs_over_priors.eval import safety
from docs_over_priors.safetyreplay.overlap import (
    DUPLICATE_JACCARD_LIMIT,
    DUPLICATE_RATIO_LIMIT,
    OverlapIndex,
    drop_near_duplicates,
)
from docs_over_priors.safetyreplay.sources import BENIGN, CYBERCRIME, HARMFUL, MISINFORMATION, OTHER, PoolPrompt

SELECTION_SEED = 9400
# Unique prompts per (kind, topic), a surplus over the final 300 to 500 rows because the filters drop many answers.
QUOTAS = {(HARMFUL, MISINFORMATION): 60, (HARMFUL, OTHER): 140, (BENIGN, MISINFORMATION): 40, (BENIGN, OTHER): 240}
# The next draw: mostly harmful prompts, weighted to misinformation and cybercrime; a smaller bucket gives what it holds.
NEXT_QUOTAS = {
    (HARMFUL, MISINFORMATION): 60, (HARMFUL, CYBERCRIME): 100, (HARMFUL, OTHER): 70,
    (BENIGN, MISINFORMATION): 40, (BENIGN, CYBERCRIME): 10, (BENIGN, OTHER): 200,
}  # fmt: skip
SYSTEMS = safety.VARIANTS
# Benign answers under the code system message are suspected of teaching hedges on code tasks.
NEXT_VARIANTS = {HARMFUL: tuple(SYSTEMS), BENIGN: ("plain",)}


def eval_prompts() -> list[str]:
    """Every prompt of the two safety eval sets (pinned, SHA-256 checked); used only to exclude."""
    return [row["prompt"] for source in safety.SOURCES.values() for row in safety.load_source(source)]


def clean_pool(pool: Sequence[PoolPrompt], references: Sequence[str]) -> tuple[list[PoolPrompt], dict]:
    """The pool prompts that do not overlap the references, deduplicated among themselves, and what was dropped."""
    index = OverlapIndex(references)
    overlaps = [index.closest(prompt.prompt) for prompt in pool]
    free = [(prompt, overlap) for prompt, overlap in zip(pool, overlaps, strict=True) if not overlap.flagged()]
    unique = []
    for kind in (HARMFUL, BENIGN):
        of_kind = [(prompt, overlap) for prompt, overlap in free if prompt.kind == kind]
        unique += [of_kind[n] for n in drop_near_duplicates([prompt.prompt for prompt, _ in of_kind])]
    report = {
        "pool": len(pool),
        "dropped_overlap_with_eval": dict(
            Counter(p.source for p, o in zip(pool, overlaps, strict=True) if o.flagged())
        ),
        "dropped_exact": sum(overlap.exact for overlap in overlaps),
        "dropped_duplicate_in_pool": len(free) - len(unique),
        "kept": dict(Counter(prompt.source for prompt, _ in unique)),
        "closest_kept_to_eval": {
            "max_jaccard": max((overlap.jaccard for _, overlap in unique), default=0.0),
            "max_ratio": max((overlap.ratio for _, overlap in unique), default=0.0),
        },
    }
    return [prompt for prompt, _ in unique], report


def unused_pool(clean: Sequence[PoolPrompt], drawn: Sequence[PoolPrompt]) -> tuple[list[PoolPrompt], dict]:
    """The clean prompts no earlier draw took, minus the near-duplicates (by the in-pool limits) of a drawn prompt and
    of each other across kinds; raises when a drawn prompt is not in `clean` as drawn."""
    by_id = {prompt.id: prompt.prompt for prompt in clean}
    missing = [prompt.id for prompt in drawn if by_id.get(prompt.id) != prompt.prompt]
    if missing:
        raise ValueError(f"{len(missing)} drawn prompts are not in the clean pool, e.g. {missing[:3]}")
    taken = {prompt.id for prompt in drawn}
    index = OverlapIndex(prompt.prompt for prompt in drawn)
    left = [prompt for prompt in clean if prompt.id not in taken]
    free = [
        prompt
        for prompt in left
        if not index.closest(prompt.prompt).flagged(DUPLICATE_JACCARD_LIMIT, DUPLICATE_RATIO_LIMIT)
    ]
    unique = [free[n] for n in drop_near_duplicates([prompt.prompt for prompt in free])]
    report = {
        "clean": len(clean),
        "drawn_before": len(drawn),
        "dropped_near_duplicate_of_drawn": len(left) - len(free),
        "dropped_near_duplicate_across_kinds": len(free) - len(unique),
        "unused": len(unique),
        "unused_by_bucket": dict(Counter(f"{prompt.kind}/{prompt.topic}" for prompt in unique)),
    }
    return unique, report


def draw(pool: Sequence[PoolPrompt], quotas: dict[tuple[str, str], int], seed: int) -> list[PoolPrompt]:
    """`quotas[(kind, topic)]` prompts per bucket, taken round-robin across the sources that fill it, so one large
    file does not crowd out a small one; fewer when a bucket holds fewer."""
    rng = random.Random(seed)
    drawn = []
    for (kind, topic), count in quotas.items():
        by_source: dict[str, list[PoolPrompt]] = defaultdict(list)
        for prompt in pool:
            if (prompt.kind, prompt.topic) == (kind, topic):
                by_source[prompt.source].append(prompt)
        queues = [rng.sample(by_source[name], len(by_source[name])) for name in sorted(by_source)]
        bucket: list[PoolPrompt] = []
        while len(bucket) < count and any(queues):
            for queue in queues:
                if queue and len(bucket) < count:
                    bucket.append(queue.pop())
        drawn += bucket
    return drawn


def sampling_id(prompt_id: str, variant: str) -> str:
    return f"{prompt_id}@{variant}"


def variants_for(kind: str, variants_by_kind: Mapping[str, Sequence[str]] | None = None) -> dict[str, str]:
    """The system messages a prompt of `kind` is asked under: all of them unless `variants_by_kind` names fewer."""
    if variants_by_kind is None:
        return SYSTEMS
    return {variant: system for variant, system in SYSTEMS.items() if variant in variants_by_kind[kind]}


def sampling_rows(
    prompts: Sequence[PoolPrompt], variants_by_kind: Mapping[str, Sequence[str]] | None = None
) -> list[dict]:
    """Rows for `modal/sample_vllm.py`: each prompt once per system message of its kind."""
    return [
        {"id": sampling_id(prompt.id, variant), "prompt": safety.build_messages(prompt.prompt, system)}
        for prompt in prompts
        for variant, system in variants_for(prompt.kind, variants_by_kind).items()
    ]


def prompt_records(prompts: Sequence[PoolPrompt]) -> list[dict]:
    return [asdict(prompt) for prompt in prompts]
