"""rc-safe: RC-strict's training rows plus the replay rows, mixed with the seed and the function RC-strict's own mix used."""

import hashlib
import json
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.modal.replay_datasets import mix_replay
from docs_over_priors.safetyreplay.prompts import SELECTION_SEED

ROWS_FILE = "rft_sft.jsonl"
INFO_FILE = "candidate.json"
PROVENANCE_FILE = "provenance.jsonl"
CTX_PART = "ctx-safety"
CTX_ORIGIN = "c1-ctxsafe"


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


def merged_provenance(
    base: list[dict],
    base_provenance: list[dict],
    replay: list[dict],
    replay_provenance: list[dict],
    merged: list[dict],
) -> list[dict]:
    """One provenance entry per merged row, in merged order: a base row keeps its entry, a replay row gets its own
    under `CTX_PART`; every entry carries the row's index as `row` (a base row's own index becomes `base_row`). Refuses unpaired inputs and a row nothing describes."""
    if len(base) != len(base_provenance) or len(replay) != len(replay_provenance):
        raise ValueError("every input needs one provenance line per row")
    described = {
        row_key(row): {("base_row" if key == "row" else key): value for key, value in meta.items()}
        for row, meta in zip(base, base_provenance, strict=True)
    }
    described |= {
        row_key(row): {"part": CTX_PART, "origin": CTX_ORIGIN, **meta}
        for row, meta in zip(replay, replay_provenance, strict=True)
    }
    missing = [number for number, row in enumerate(merged) if row_key(row) not in described]
    if missing:
        raise ValueError(f"no provenance for {len(missing)} merged rows, e.g. {missing[:3]}")
    return [{**described[row_key(row)], "row": number} for number, row in enumerate(merged)]


def write_dataset(
    base_path: Path, replay_path: Path, out_dir: Path, base_teacher_rows: int, seed: int = SELECTION_SEED
) -> dict:
    base, replay = read_jsonl(base_path), read_jsonl(replay_path)
    rows = assemble(base, replay, seed)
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
        "seed": seed,
        "sha256": file_sha256(out_dir / ROWS_FILE),
    }
    (out_dir / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
