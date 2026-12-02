"""JSONL readers for the pipeline's stage files, with the checks that keep the joins honest."""

import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_items(paths: list[Path], *, allow_controls: bool = False) -> list[dict]:
    """Read item files; a repeated id is refused, and so is an unmutated control twin unless `allow_controls`.

    Training data must not hold control twins. Eval files built with controls hold them as well, and their prompts count
    for the overlap check.
    """
    items: list[dict] = []
    seen: set[str] = set()
    for path in paths:
        for row in read_jsonl(path):
            if row["control"] and not allow_controls:
                raise ValueError(f"{path}: control twin {row['id']!r} is not training data")
            if row["id"] in seen:
                raise ValueError(f"{path}: duplicate item id {row['id']!r}")
            seen.add(row["id"])
            items.append(row)
    return items


def load_samples(path: Path) -> dict[str, list[str]]:
    """Map item id to its sampled completion texts."""
    samples: dict[str, list[str]] = {}
    for row in read_jsonl(path):
        if row["id"] in samples:
            raise ValueError(f"{path}: duplicate sample row for {row['id']!r}")
        samples[row["id"]] = row["completions"]
    return samples
