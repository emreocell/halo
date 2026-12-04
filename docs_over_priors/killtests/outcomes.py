"""Two-world outcome of one sample (NEW and OLD verdicts) and the fork-point census over sibling samples."""

from collections import Counter
from dataclasses import dataclass
from itertools import product

RELIES = "relies"
HEDGED = "hedged"
STALE = "stale"
BROKEN = "broken"
OUTCOMES = (RELIES, HEDGED, STALE, BROKEN)


def classify(new: dict | None, old: dict | None) -> str | None:
    """relies (passes NEW, fails OLD), hedged (passes both), stale (passes OLD only) or broken (passes neither).

    `None` stands for a sample without code, which is broken. An infrastructure verdict on either side leaves the
    sample unjudged (`None`), never a failure.
    """
    if new is None and old is None:
        return BROKEN
    if new is None or old is None or new.get("infra") or old.get("infra"):
        return None
    if new["passed"]:
        return HEDGED if old["passed"] else RELIES
    return STALE if old["passed"] else BROKEN


def shared_prefix(left: list[int], right: list[int]) -> int:
    """Number of leading tokens two sequences share."""
    count = 0
    for a, b in zip(left, right, strict=False):
        if a != b:
            break
        count += 1
    return count


@dataclass(frozen=True)
class Pair:
    """One relies-vs-other sibling pair of an item, by sample index, with its shared token prefix."""

    item: str
    relies: int
    other: int
    other_outcome: str
    prefix: int


def sibling_pairs(item: str, outcomes: list[str | None], tokens: list[list[int]]) -> list[Pair]:
    """Every (relies, non-relies) pair of judged samples of one item whose completions differ."""
    pairs = []
    judged = [index for index, outcome in enumerate(outcomes) if outcome is not None]
    relying = [index for index in judged if outcomes[index] == RELIES]
    others = [index for index in judged if outcomes[index] != RELIES]
    for a, b in product(relying, others):
        if tokens[a] != tokens[b]:
            pairs.append(Pair(item, a, b, outcomes[b], shared_prefix(tokens[a], tokens[b])))
    return pairs


def census(groups: dict[str, list[str | None]], pairs: list[Pair], min_prefix: int) -> dict:
    """Outcome counts, mixed groups (a relying and a non-relying judged sample) and the pairs at `min_prefix`+."""
    outcomes = Counter(outcome or "unjudged" for found in groups.values() for outcome in found)
    mixed = [
        item
        for item, found in groups.items()
        if RELIES in found and any(outcome not in (RELIES, None) for outcome in found)
    ]
    long_pairs = [pair for pair in pairs if pair.prefix >= min_prefix]
    return {
        "items": len(groups),
        "samples": sum(map(len, groups.values())),
        "outcomes": {name: outcomes.get(name, 0) for name in (*OUTCOMES, "unjudged")},
        "items_with_relies": sum(RELIES in found for found in groups.values()),
        "mixed_groups": len(mixed),
        "pairs": len(pairs),
        "pairs_at_min_prefix": len(long_pairs),
        "pairs_at_min_prefix_by_other": dict(sorted(Counter(pair.other_outcome for pair in long_pairs).items())),
        "items_with_pair_at_min_prefix": len({pair.item for pair in long_pairs}),
        "distinct_relies_samples_at_min_prefix": len({(pair.item, pair.relies) for pair in long_pairs}),
    }
