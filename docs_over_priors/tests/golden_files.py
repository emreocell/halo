"""Golden files for the parity tests: compare computed values with the stored copy, or rewrite the copy on purpose.

A golden file is a JSON object of named values under `golden/`. Tests compare by default; run the suite with
`DOP_UPDATE_GOLDEN=1` to rewrite the files from the current behaviour, then review the diff before committing it.
"""

import difflib
import hashlib
import json
import os
from pathlib import Path

GOLDEN_DIR = Path(__file__).with_name("golden")
UPDATE_ENV = "DOP_UPDATE_GOLDEN"
MAX_DRIFT_LINES = 60
INLINE_CHARS = 160


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(value: object) -> str:
    """Hash of the value as the dataset writer serializes it (ASCII-escaped, key order kept)."""
    return sha256_text(json.dumps(value, ensure_ascii=True))


def check_golden(name: str, actual: dict) -> None:
    """Fail with one line per drifted key (a text diff for long strings) unless `DOP_UPDATE_GOLDEN` is set."""
    path = GOLDEN_DIR / f"{name}.json"
    if os.environ.get(UPDATE_ENV):
        _write(path, actual)
        return
    if not path.exists():
        raise AssertionError(f"golden file {path.name} is missing; create it with {UPDATE_ENV}=1")
    expected = json.loads(path.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(actual))
    if expected == actual:
        return
    lines = _drift(expected, actual)
    shown = lines[:MAX_DRIFT_LINES] + (
        [f"... {len(lines) - MAX_DRIFT_LINES} more"] if len(lines) > MAX_DRIFT_LINES else []
    )
    raise AssertionError(
        f"{path.name} drifted in {len(lines)} place(s); rerun with {UPDATE_ENV}=1 only if the change is intended:\n"
        + "\n".join(shown)
    )


def _write(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = ",\n".join(
        f"{json.dumps(key)}: {json.dumps(value, separators=(',', ':'))}" for key, value in values.items()
    )
    path.write_text("{\n" + body + "\n}\n", encoding="utf-8", newline="\n")


def _drift(expected: dict, actual: dict) -> list[str]:
    lines = []
    for key in [*expected, *(key for key in actual if key not in expected)]:
        if key not in actual:
            lines.append(f"{key}: missing from the current output")
        elif key not in expected:
            lines.append(f"{key}: not in the golden file")
        elif expected[key] != actual[key]:
            lines.extend(_describe(key, expected[key], actual[key]))
    return lines


def _describe(key: str, expected: object, actual: object) -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        return _drift(
            {f"{key}.{inner}": value for inner, value in expected.items()},
            {f"{key}.{inner}": value for inner, value in actual.items()},
        )
    if isinstance(expected, str) and isinstance(actual, str) and max(len(expected), len(actual)) > INLINE_CHARS:
        diff = difflib.unified_diff(expected.splitlines(), actual.splitlines(), "golden", "current", lineterm="", n=1)
        return [f"{key}:", *list(diff)[:MAX_DRIFT_LINES]]
    return [f"{key}: expected {_short(expected)}, got {_short(actual)}"]


def _short(value: object) -> str:
    text = json.dumps(value)
    return text if len(text) <= INLINE_CHARS else text[:INLINE_CHARS] + "..."
