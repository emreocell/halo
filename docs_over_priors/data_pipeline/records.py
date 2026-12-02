"""Read and validate records at the data pipeline's stage boundaries."""

from collections.abc import Mapping
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl as read_jsonl


def require_record_id(row: object, path: Path) -> str:
    if not isinstance(row, dict):
        raise ValueError(f"{path}: expected a JSON object")
    item_id = row.get("id")
    if not isinstance(item_id, str):
        raise ValueError(f"{path}: record id must be a string")
    return item_id


def missing_item_ids(items: list[dict], *sources: Mapping[str, object]) -> list[str]:
    return [item["id"] for item in items if any(item["id"] not in source for source in sources)]


def _require_completions(row: dict, path: Path, item_id: str) -> list[str]:
    completions = row.get("completions")
    if not isinstance(completions, list) or not all(isinstance(text, str) for text in completions):
        raise ValueError(f"{path}: item {item_id!r} completions must be a list of strings")
    return completions


def validate_scoring_record(row: dict, path: Path) -> None:
    """Raise on a malformed scoring-stage row before dispatching it."""
    item_id = require_record_id(row, path)
    _require_completions(row, path, item_id)
    if not isinstance(row.get("shim_source"), str):
        raise ValueError(f"{path}: item {item_id!r} shim_source must be a string")
    if not isinstance(row.get("tests"), dict):
        raise ValueError(f"{path}: item {item_id!r} tests must be a JSON object")


def _validate_prompt(prompt: object, path: Path, item_id: str) -> None:
    if not isinstance(prompt, list) or not all(
        isinstance(turn, dict) and isinstance(turn.get("role"), str) and isinstance(turn.get("content"), str)
        for turn in prompt
    ):
        raise ValueError(f"{path}: item {item_id!r} prompt must be a list of messages with string role and content")


def load_items(paths: list[Path], *, allow_controls: bool = False) -> list[dict]:
    """Read item files; a repeated id is refused, and so is an unmutated control twin unless `allow_controls`.

    Training data must not hold control twins. Eval files built with controls hold them as well, and their prompts count
    for the overlap check.
    """
    items: list[dict] = []
    seen: set[str] = set()
    for path in paths:
        for row in read_jsonl(path):
            item_id = require_record_id(row, path)
            if not isinstance(row.get("control"), bool):
                raise ValueError(f"{path}: item {item_id!r} control must be a boolean")
            if row["control"] and not allow_controls:
                raise ValueError(f"{path}: control twin {item_id!r} is not training data")
            if item_id in seen:
                raise ValueError(f"{path}: duplicate item id {item_id!r}")
            if "prompt" in row:
                _validate_prompt(row["prompt"], path, item_id)
            seen.add(item_id)
            items.append(row)
    return items


def load_samples(path: Path) -> dict[str, list[str]]:
    """Map item id to its sampled completion texts."""
    samples: dict[str, list[str]] = {}
    for row in read_jsonl(path):
        item_id = require_record_id(row, path)
        if item_id in samples:
            raise ValueError(f"{path}: duplicate sample row for {item_id!r}")
        samples[item_id] = _require_completions(row, path, item_id)
    return samples
