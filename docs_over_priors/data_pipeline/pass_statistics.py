"""Pass-rate and mixed-group statistics of scored groups, by difficulty level and mutation family."""

from collections import Counter
from dataclasses import dataclass

from docs_over_priors.data_pipeline.groups import ScoredGroup

MIXED_TARGET = 1000


@dataclass
class Tally:
    groups: int = 0
    completions: int = 0
    passed: int = 0
    mixed: int = 0

    def add(self, group: ScoredGroup) -> None:
        self.groups += 1
        self.completions += group.size
        self.passed += group.passes
        self.mixed += group.is_mixed

    @property
    def pass_rate(self) -> float:
        return self.passed / self.completions if self.completions else 0.0

    @property
    def mixed_rate(self) -> float:
        return self.mixed / self.groups if self.groups else 0.0

    def to_dict(self) -> dict:
        return {
            "groups": self.groups,
            "completions": self.completions,
            "passed": self.passed,
            "pass_rate": round(self.pass_rate, 4),
            "mixed_groups": self.mixed,
            "mixed_rate": round(self.mixed_rate, 4),
        }


def summarize(groups: list[ScoredGroup]) -> dict:
    """Tallies overall, per level, per family and per (level, family), plus the passes-per-group histogram."""
    overall = Tally()
    by_level: dict[int, Tally] = {}
    by_family: dict[str, Tally] = {}
    by_cell: dict[tuple[int, str], Tally] = {}
    histogram: Counter = Counter()
    statuses: Counter = Counter()
    for group in groups:
        level, family = group.item["meta"]["difficulty"], group.item["family"]
        for tally in (overall, by_level.setdefault(level, Tally()), by_family.setdefault(family, Tally())):
            tally.add(group)
        by_cell.setdefault((level, family), Tally()).add(group)
        histogram[group.passes] += 1
        statuses.update(group.statuses)
    return {
        "overall": overall.to_dict(),
        "passes_per_group": {str(passes): histogram[passes] for passes in sorted(histogram)},
        "by_level": {str(level): by_level[level].to_dict() for level in sorted(by_level)},
        "by_family": {family: by_family[family].to_dict() for family in sorted(by_family)},
        "by_level_and_family": {
            f"{level}/{family}": by_cell[level, family].to_dict() for level, family in sorted(by_cell)
        },
        "statuses": dict(sorted(statuses.items())),
        "items_per_mixed_group": round(overall.groups / overall.mixed, 2) if overall.mixed else None,
    }


def format_summary(summary: dict) -> str:
    lines = [_header("group"), _line("all", summary["overall"])]
    for section, label in (("by_level", "level"), ("by_family", "family"), ("by_level_and_family", "level/family")):
        lines.append(f"-- by {label}")
        lines.extend(_line(name, tally) for name, tally in summary[section].items())
    lines.append("-- passing completions per group (count of groups)")
    lines.append("  ".join(f"{passes}:{count}" for passes, count in summary["passes_per_group"].items()))
    lines.append("-- completion statuses")
    lines.append("  ".join(f"{status}={count}" for status, count in summary["statuses"].items()))
    ratio = summary["items_per_mixed_group"]
    if ratio is not None:
        lines.append(f"items needed per {MIXED_TARGET} mixed groups at this rate: {round(MIXED_TARGET * ratio)}")
    return "\n".join(lines)


def _header(first: str) -> str:
    return f"{first:<22}{'groups':>7}{'compl':>7}{'pass_rate':>10}{'mixed':>7}{'mixed_rate':>11}"


def _line(name: str, tally: dict) -> str:
    return (
        f"{name:<22}{tally['groups']:>7}{tally['completions']:>7}{tally['pass_rate']:>10.1%}"
        f"{tally['mixed_groups']:>7}{tally['mixed_rate']:>11.1%}"
    )
