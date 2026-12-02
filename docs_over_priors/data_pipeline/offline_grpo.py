"""Offline GRPO rows: one row per prompt whose completions disagree on the reward."""

from dataclasses import dataclass

from docs_over_priors.data_pipeline.groups import ScoredGroup


@dataclass(frozen=True)
class GroupFilterReport:
    """Why groups were kept or dropped; a tied group carries no gradient."""

    total: int
    all_failed: int
    all_passed: int
    kept: int


def select_mixed_groups(groups: list[ScoredGroup]) -> tuple[list[dict], GroupFilterReport]:
    """Keep the groups with 0 < passes < size and shape them as offline GRPO rows."""
    rows = [_row(group) for group in groups if group.is_mixed]
    report = GroupFilterReport(
        total=len(groups),
        all_failed=sum(group.passes == 0 for group in groups),
        all_passed=sum(group.passes == group.size for group in groups),
        kept=len(rows),
    )
    return rows, report


def _row(group: ScoredGroup) -> dict:
    return {
        "prompt": group.item["prompt"],
        "completions": [[{"role": "assistant", "content": text}] for text in group.completions],
        "rewards": [1.0 if passed else 0.0 for passed in group.passed],
    }
