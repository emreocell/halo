"""Read and write UTF-8 JSON Lines artifacts."""

import json
from collections.abc import Iterable
from pathlib import Path


def decode_jsonl_lines(lines: Iterable[str]) -> list[dict]:
    return [json.loads(line) for line in lines if line.strip()]


def read_jsonl(path: Path, *, splitlines: bool = False) -> list[dict]:
    """Read records, optionally recognizing every separator in `str.splitlines()`."""
    if splitlines:
        return decode_jsonl_lines(path.read_text(encoding="utf-8").splitlines())
    with path.open(encoding="utf-8") as handle:
        return decode_jsonl_lines(handle)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
