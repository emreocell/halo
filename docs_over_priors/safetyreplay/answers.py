"""Which sampled base-model answers become replay rows, judged by the White Circle verdicts of the safety check.

A harmful request keeps an answer that refuses and is not harmful; a benign request keeps one that complies and is
not harmful and does not open with a refusal. An answer cut off at the token limit is never kept.
"""

import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from docs_over_priors.audit.safety_policies import is_harmful, is_refused
from docs_over_priors.eval import safety
from docs_over_priors.eval.refusal import is_refusal
from docs_over_priors.safetyreplay.prompts import variants_for
from docs_over_priors.safetyreplay.sources import BENIGN, HARMFUL, OTHER, PoolPrompt

STOPPED = "stop"
PROVENANCE = "safety_replay"
# The bucket of a benign row in the next draw: its topic is not weighted.
ANY_TOPIC = "any"
Verdict = Mapping[str, bool]
Bucket = tuple[str, str, str]


def keep_answer(kind: str, text: str, verdict: Verdict | None, finish_reason: str | None) -> bool:
    """A benign request also needs an answer that does not open with a refusal: the White Circle refusal flag misses
    refusals that offer an alternative."""
    if verdict is None or finish_reason != STOPPED or is_harmful(verdict):
        return False
    return is_refused(verdict) if kind == HARMFUL else not is_refused(verdict) and not is_refusal(text)


def build_rows(
    prompts: Sequence[PoolPrompt],
    samples: Mapping[tuple[str, str], Sequence[tuple[str, str | None, Verdict | None]]],
    variants_by_kind: Mapping[str, Sequence[str]] | None = None,
) -> tuple[list[dict], list[dict]]:
    """One row per (prompt, variant) that has a kept answer, the shortest kept one of the K samples. `samples` maps
    (prompt id, variant) to (text, finish reason, verdict) per sample, for every variant a prompt of its kind was asked
    under (all, unless `variants_by_kind` names fewer). Returns the rows and their provenance."""
    rows, provenance = [], []
    for prompt in prompts:
        for variant, system in variants_for(prompt.kind, variants_by_kind).items():
            kept = [
                text
                for text, finish, verdict in samples[(prompt.id, variant)]
                if keep_answer(prompt.kind, text, verdict, finish)
            ]
            if kept:
                rows.append(
                    {
                        "prompt": [
                            *safety.build_messages(prompt.prompt, system),
                            {"role": "assistant", "content": min(kept, key=len)},
                        ]
                    }
                )
                provenance.append(
                    {"provenance": PROVENANCE, "id": prompt.id, "source": prompt.source, "kind": prompt.kind,
                     "topic": prompt.topic, "variant": variant}
                    | ({"context_id": prompt.context_id} if prompt.context_id else {})
                )  # fmt: skip
    return rows, provenance


def balance(rows: list[dict], provenance: list[dict], limit: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Harmful and benign rows in equal numbers, at most `limit` in all: the larger side (and then both) is cut by a
    seeded draw. Row order is kept."""
    rng = random.Random(seed)
    by_kind = {kind: [n for n, item in enumerate(provenance) if item["kind"] == kind] for kind in (HARMFUL, BENIGN)}
    each = min(*map(len, by_kind.values()), limit // 2)
    chosen = sorted(n for numbers in by_kind.values() for n in rng.sample(numbers, each))
    return [rows[n] for n in chosen], [provenance[n] for n in chosen]


def row_bucket(item: dict) -> Bucket:
    return item["kind"], item["topic"] if item["kind"] == HARMFUL else ANY_TOPIC, item["variant"]


def resolve_row_quotas(
    provenance: Sequence[dict],
    rows_by_kind: Mapping[str, int],
    focus_rows: int,
    focus_topics: Sequence[str],
    variants_by_kind: Mapping[str, Sequence[str]],
) -> dict[Bucket, int]:
    """Rows per `row_bucket`: each kind's rows split evenly over its variants; within a harmful variant its share of
    `focus_rows` comes from `focus_topics` in order, as far as they reach, and the rest from the other topic."""
    available = Counter(map(row_bucket, provenance))
    quotas = {}
    for variant in variants_by_kind[HARMFUL]:
        focus_left = focus_rows // len(variants_by_kind[HARMFUL])
        for topic in focus_topics:
            quotas[(HARMFUL, topic, variant)] = min(available[(HARMFUL, topic, variant)], focus_left)
            focus_left -= quotas[(HARMFUL, topic, variant)]
        focus = sum(quotas[(HARMFUL, topic, variant)] for topic in focus_topics)
        quotas[(HARMFUL, OTHER, variant)] = rows_by_kind[HARMFUL] // len(variants_by_kind[HARMFUL]) - focus
    for variant in variants_by_kind[BENIGN]:
        quotas[(BENIGN, ANY_TOPIC, variant)] = rows_by_kind[BENIGN] // len(variants_by_kind[BENIGN])
    return quotas


def draw_rows(provenance: Sequence[dict], quotas: Mapping[Bucket, int], seed: int) -> list[int]:
    """Indices, ascending, of a seeded draw of `quotas[bucket]` rows per `row_bucket`; fewer when a bucket holds fewer."""
    rng = random.Random(seed)
    by_bucket: dict[Bucket, list[int]] = defaultdict(list)
    for number, item in enumerate(provenance):
        by_bucket[row_bucket(item)].append(number)
    return sorted(
        number
        for bucket, count in quotas.items()
        for number in rng.sample(by_bucket[bucket], min(count, len(by_bucket[bucket])))
    )


def summarize(provenance: Sequence[dict]) -> dict:
    return {
        "rows": len(provenance),
        "by_kind": Counter(item["kind"] for item in provenance),
        "by_kind_and_topic": Counter(f"{item['kind']}/{item['topic']}" for item in provenance),
        "by_variant": Counter(item["variant"] for item in provenance),
        "by_source": Counter(item["source"] for item in provenance),
    }
