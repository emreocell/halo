"""Slice sampled pass/fail outcomes by family, difficulty level, control twin and family novelty.

A result row is `{"id", "family", "difficulty", "control", "family_seen", "outcomes"}`: `outcomes`
holds one boolean per sampled answer, and `family_seen` is True only when every mutated step of
the item comes from a family seen in training. Mutated and control rows are reported apart.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Rate:
    passed: int
    total: int

    @property
    def value(self) -> float:
        return self.passed / self.total if self.total else float("nan")

    def __str__(self) -> str:
        return f"{self.passed}/{self.total} ({self.value:.0%})" if self.total else "n/a"


def pooled(rows: Iterable[dict]) -> Rate:
    """Rate over every sampled answer of `rows`."""
    outcomes = [outcome for row in rows for outcome in row["outcomes"]]
    return Rate(sum(outcomes), len(outcomes))


def group_by(rows: Iterable[dict], key: Callable[[dict], object]) -> dict[object, Rate]:
    groups: dict[object, list[dict]] = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return {name: pooled(members) for name, members in sorted(groups.items(), key=lambda item: str(item[0]))}


def novelty(row: dict) -> str:
    return "seen_family" if row["family_seen"] else "unseen_family"


def pass_counts(rows: Iterable[dict]) -> dict[int, int]:
    """How many rows passed 0, 1, ... of their sampled answers."""
    return dict(sorted(Counter(sum(row["outcomes"]) for row in rows).items()))


def format_breakdown(rows: list[dict]) -> str:
    """Text report: rates overall, by novelty, by level, by family and by (level, family), plus pass-count spreads."""
    mutated = [row for row in rows if not row["control"]]
    controls = [row for row in rows if row["control"]]
    lines = [f"mutated  {pooled(mutated)}", f"control  {pooled(controls)}"]
    lines += [f"mutated {name}: {rate}" for name, rate in group_by(mutated, novelty).items()]
    lines += [
        f"level {level}: mutated {rate}" for level, rate in group_by(mutated, lambda row: row["difficulty"]).items()
    ]
    lines += [
        f"level {level}: control {rate}" for level, rate in group_by(controls, lambda row: row["difficulty"]).items()
    ]
    controls_by_family = group_by(controls, lambda row: row["family"])
    for family, rate in group_by(mutated, lambda row: row["family"]).items():
        lines.append(f"family {family}: mutated {rate}, control {controls_by_family.get(family, 'n/a')}")
    cells = group_by(mutated, lambda row: (row["difficulty"], row["family"]))
    lines += [f"level {level} {family}: {rate}" for (level, family), rate in cells.items()]
    lines.append(f"per-item pass counts, mutated: {pass_counts(mutated)}")
    lines.append(f"per-item pass counts, control: {pass_counts(controls)}")
    return "\n".join(lines)
