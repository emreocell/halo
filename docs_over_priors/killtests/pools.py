"""Verified real-change items the kill tests draw from: an assembled `items.jsonl`, or a work directory's gate-kept
drafts (read only; the verification row must still match its draft)."""

import random
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.realchange.mass_cli import VERIFICATION, load_drafts
from docs_over_priors.realchange.mass_items import item_row, record_digest


def verified_work_items(work: Path) -> list[dict]:
    """Items of the drafts a work directory's STRICT gate kept, in draft order; a stale verification row is refused."""
    judged = {row["id"]: row for row in read_jsonl(work / VERIFICATION)}
    items = []
    for record in load_drafts(work):
        row = judged.get(record["id"])
        if row is None or not row["gate"]["kept"]:
            continue
        if row["record_sha256"] != record_digest(record):
            raise ValueError(f"draft {record['id']!r} changed after verification")
        items.append(item_row(record, row))
    return items


def draw(items: list[dict], count: int, seed: int) -> list[dict]:
    """`count` items drawn without replacement, reproducibly (by id order, then a seeded sample)."""
    ordered = sorted(items, key=lambda item: item["id"])
    if count > len(ordered):
        raise ValueError(f"asked for {count} items of {len(ordered)}")
    return random.Random(seed).sample(ordered, count)


def prompt_row(item_id: str, messages: list[dict]) -> dict:
    """A row for `modal/sample_vllm.py`."""
    return {"id": item_id, "prompt": messages}


def load_samples(path: Path) -> dict[str, list[str]]:
    """Completions per prompt id from a sampling output file."""
    return {row["id"]: row["completions"] for row in read_jsonl(path)}
