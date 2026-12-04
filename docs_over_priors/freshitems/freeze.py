"""The frozen item set: `freeze.json` records the sha256 of the items and prompts files every later stage reads."""

import hashlib
import json
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import write_jsonl

ITEMS = "items.jsonl"
PROMPTS = "prompts.jsonl"
MANIFEST = "freeze.json"
HELDOUT = "heldout"
SCREENING = "screening"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(out: Path, items: list[dict], prompts: list[dict], details: dict) -> dict:
    """Write the items, the prompts and their manifest; raises FileExistsError when `out` is already frozen."""
    path = out / MANIFEST
    if path.exists():
        raise FileExistsError(f"{path} exists: a frozen set is never rebuilt in place, build into a new --out")
    write_jsonl(out / ITEMS, items)
    write_jsonl(out / PROMPTS, prompts)
    manifest = {**details, "sha256": {name: file_sha256(out / name) for name in (ITEMS, PROMPTS)}}
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def verify_frozen(out: Path) -> dict:
    """The manifest; raises ValueError when a frozen file is missing or no longer matches its recorded sha256."""
    manifest = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    for name, recorded in manifest["sha256"].items():
        path = out / name
        found = file_sha256(path) if path.is_file() else None
        if found != recorded:
            raise ValueError(
                f"{path} does not match {MANIFEST} (sha256 {found}, frozen {recorded}): rebuild into a new --out"
            )
    return manifest
