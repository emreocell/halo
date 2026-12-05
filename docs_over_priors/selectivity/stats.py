"""Pre-registered paired statistics: exact McNemar, a paired cluster bootstrap and an exact cluster sign-flip.

The sign-flip p is exact by construction: integer family sums, the null distribution counted over all 2^F sign
patterns by dynamic programming, and the p value a Fraction.
"""

import random
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb

BOOTSTRAP_ROUNDS = 10_000
BOOTSTRAP_SEED = 20261205
LEVEL = 0.95


def mcnemar_exact(gains: int, losses: int) -> Fraction:
    """Two-sided exact McNemar p: twice the smaller binomial tail of the discordant pairs at 1/2, capped at 1."""
    if gains < 0 or losses < 0:
        raise ValueError("discordant counts must be non-negative")
    total = gains + losses
    if total == 0:
        return Fraction(1)
    tail = sum(comb(total, k) for k in range(min(gains, losses) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**total))


def family_sums(diffs: list[int], families: list[str]) -> dict[str, int]:
    """Integer sum of the per-task differences of each family."""
    sums: dict[str, int] = defaultdict(int)
    for diff, family in zip(diffs, families, strict=True):
        if type(diff) is not int:
            raise ValueError(f"differences must be integers, got {diff!r}")
        sums[family] += diff
    return dict(sums)


def sign_flip_exact(sums: list[int]) -> Fraction:
    """Two-sided p of a zero total: the share of the 2^F family sign patterns whose |total| reaches the observed one."""
    observed = abs(sum(sums))
    counts = Counter({0: 1})
    for value in sums:
        step: Counter = Counter()
        for total, ways in counts.items():
            step[total + value] += ways
            step[total - value] += ways
        counts = step
    extreme = sum(ways for total, ways in counts.items() if abs(total) >= observed)
    return Fraction(extreme, 2 ** len(sums))


def cluster_bootstrap(
    diffs: list[int], families: list[str], rounds: int = BOOTSTRAP_ROUNDS, seed: int = BOOTSTRAP_SEED
) -> tuple[float, float]:
    """Percentile interval (LEVEL) of the task-weighted mean difference, resampling families with replacement."""
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for diff, family in zip(diffs, families, strict=True):
        totals[family][0] += diff
        totals[family][1] += 1
    names = sorted(totals)
    rng = random.Random(seed)
    means = []
    for _ in range(rounds):
        drawn = rng.choices(names, k=len(names))
        means.append(sum(totals[name][0] for name in drawn) / sum(totals[name][1] for name in drawn))
    means.sort()
    tail = round((1 - LEVEL) / 2 * rounds)
    return means[tail], means[rounds - 1 - tail]


def paired(left: list[bool], right: list[bool], families: list[str]) -> dict:
    """Right minus left on one binary outcome over the same tasks: rates, difference (points), discordant counts,
    exact McNemar p, cluster bootstrap interval and exact cluster sign-flip p."""
    if not (len(left) == len(right) == len(families)) or not left:
        raise ValueError("paired outcomes need equal, non-empty lists")
    diffs = [int(r) - int(lo) for lo, r in zip(left, right, strict=True)]
    gains, losses = diffs.count(1), diffs.count(-1)
    low, high = cluster_bootstrap(diffs, families)
    sums = family_sums(diffs, families)
    return {
        "tasks": len(diffs),
        "families": len(sums),
        "left_pct": round(100 * sum(left) / len(left), 2),
        "right_pct": round(100 * sum(right) / len(right), 2),
        "diff_pp": round(100 * sum(diffs) / len(diffs), 2),
        "gains": gains,
        "losses": losses,
        "mcnemar_p": float(mcnemar_exact(gains, losses)),
        "bootstrap_ci95_pp": [round(100 * low, 2), round(100 * high, 2)],
        "sign_flip_p": float(sign_flip_exact(list(sums.values()))),
    }
