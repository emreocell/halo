"""Join items, sampled completions and their scores into one group per prompt."""

from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.data_pipeline.records import missing_item_ids, require_record_id


@dataclass(frozen=True)
class ScoredGroup:
    """The completions sampled for one item, with the scorer's verdict on each, in sampling order."""

    item: dict
    completions: tuple[str, ...]
    passed: tuple[bool, ...]
    statuses: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.completions)

    @property
    def passes(self) -> int:
        return sum(self.passed)

    @property
    def is_mixed(self) -> bool:
        return 0 < self.passes < self.size


def load_scores(path: Path) -> dict[str, dict[int, tuple[bool, str]]]:
    """Map item id to {completion index: (passed, status)}."""
    scores: dict[str, dict[int, tuple[bool, str]]] = {}
    for row in read_jsonl(path):
        item_id = require_record_id(row, path)
        index, passed, status = row.get("index"), row.get("passed"), row.get("status")
        if type(index) is not int or index < 0:
            raise ValueError(f"{path}: item {item_id!r} score index must be a nonnegative integer")
        if not isinstance(passed, bool):
            raise ValueError(f"{path}: item {item_id!r} score passed must be a boolean")
        if not isinstance(status, str):
            raise ValueError(f"{path}: item {item_id!r} score status must be a string")
        by_index = scores.setdefault(item_id, {})
        if index in by_index:
            raise ValueError(f"{path}: duplicate score for {item_id!r} completion {index}")
        by_index[index] = (passed, status)
    return scores


def join_groups(
    items: list[dict], samples: dict[str, list[str]], scores: dict[str, dict[int, tuple[bool, str]]]
) -> list[ScoredGroup]:
    """One group per item; raises when a sample or score does not line up, since a gap would skew every statistic."""
    known = {item["id"] for item in items}
    for name, source in (("samples", samples), ("scores", scores)):
        stray = sorted(set(source) - known)
        if stray:
            raise ValueError(f"{name} for unknown item ids, first: {stray[0]!r}")
    missing = missing_item_ids(items, samples, scores)
    if missing:
        raise ValueError(f"item {missing[0]!r} lacks samples or scores")
    groups = []
    for item in items:
        item_id = item["id"]
        completions = samples[item_id]
        by_index = scores[item_id]
        if sorted(by_index) != list(range(len(completions))):
            raise ValueError(f"item {item_id!r}: scores do not cover its {len(completions)} completions exactly")
        verdicts = [by_index[index] for index in range(len(completions))]
        groups.append(
            ScoredGroup(
                item=item,
                completions=tuple(completions),
                passed=tuple(passed for passed, _ in verdicts),
                statuses=tuple(status for _, status in verdicts),
            )
        )
    return groups
