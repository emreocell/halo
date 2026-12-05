"""Paired statistics on per-item differences between two models: a bootstrap CI and an API-clustered sign-flip p."""

import random
from collections import defaultdict
from itertools import product

SEED = 9400
ROUNDS = 10_000
LEVEL = 0.95
TOLERANCE = 1e-9  # the same differences summed in another order


def bootstrap_ci(
    diffs: list[float], rounds: int = ROUNDS, seed: int = SEED, level: float = LEVEL
) -> tuple[float, float]:
    """Percentile CI of the mean difference, resampling items with replacement."""
    rng = random.Random(seed)
    count = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=count)) / count for _ in range(rounds))
    tail = round((1 - level) / 2 * rounds)
    return means[tail], means[rounds - 1 - tail]


def sign_flip_p(diffs: list[float], clusters: list[str], rounds: int = ROUNDS, seed: int = SEED) -> float:
    """Two-sided p of a zero mean difference, flipping the sign of each cluster's items together.

    With at most `rounds` sign patterns every pattern is enumerated (exact p); otherwise `rounds` seeded draws give
    (1 + hits) / (1 + rounds).
    """
    totals: dict[str, float] = defaultdict(float)
    for diff, cluster in zip(diffs, clusters, strict=True):
        totals[cluster] += diff
    sums = list(totals.values())
    observed = abs(sum(sums)) - TOLERANCE
    if 2 ** len(sums) <= rounds:
        patterns = list(product((1, -1), repeat=len(sums)))
        hits = sum(
            abs(sum(sign * total for sign, total in zip(signs, sums, strict=True))) >= observed for signs in patterns
        )
        return hits / len(patterns)
    rng = random.Random(seed)
    hits = sum(abs(sum(total if rng.random() < 0.5 else -total for total in sums)) >= observed for _ in range(rounds))
    return (1 + hits) / (1 + rounds)
