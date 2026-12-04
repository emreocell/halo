"""rc-safe: RC-strict's training rows plus the replay rows, mixed with the seed and the function RC-strict's own mix used."""

import hashlib
import json
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.modal.replay_datasets import mix_replay
from docs_over_priors.safetyreplay.prompts import SELECTION_SEED

ROWS_FILE = "rft_sft.jsonl"
INFO_FILE = "candidate.json"


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def row_key(row: dict) -> str:
    return json.dumps(row["prompt"], sort_keys=True)


def assemble(base_rows: list[dict], replay_rows: list[dict], seed: int = SELECTION_SEED) -> list[dict]:
    """The base rows and the replay rows, shuffled together; refuses a replay row the base rows already hold."""
    held = {row_key(row) for row in base_rows}
    if any(row_key(row) in held for row in replay_rows):
        raise ValueError("a replay row is already one of the base rows")
    return mix_replay(base_rows, replay_rows, None, seed)


def write_dataset(base_path: Path, replay_path: Path, out_dir: Path, base_teacher_rows: int) -> dict:
    base, replay = read_jsonl(base_path), read_jsonl(replay_path)
    rows = assemble(base, replay)
    write_jsonl(out_dir / ROWS_FILE, rows)
    info = {
        "path": str(out_dir / ROWS_FILE),
        "rows": len(rows),
        "base_rows": len(base),
        "base_sha256": file_sha256(base_path),
        "safety_replay_rows": len(replay),
        "safety_replay_file": str(replay_path),
        "teacher_rows": base_teacher_rows,
        "teacher_share": base_teacher_rows / len(rows),
        "seed": SELECTION_SEED,
        "sha256": file_sha256(out_dir / ROWS_FILE),
    }
    (out_dir / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
