"""The screening holdout: whole libraries whose verified real-change items are never trained on.

A holdout file (`ids.json`) names the held-out libraries, the frozen item ids and their change ids. A record or a
training row is covered when its item id, its change id or its library is held out, so a later variant of a held-out
change or a new item of a held-out library is dropped too. Dropping is opt-in: builders change nothing without a file.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Holdout:
    libraries: frozenset[str]
    ids: frozenset[str]
    candidate_ids: frozenset[str]

    def covers(self, record: dict) -> bool:
        """Whether a draft record, an item or a training row (fields under `meta`) belongs to the holdout."""
        fields = {**record.get("meta", {}), **record}
        item = fields.get("item", fields.get("id"))
        return (
            item in self.ids
            or fields.get("candidate_id") in self.candidate_ids
            or fields.get("library") in self.libraries
        )


def id_list_sha256(ids: list[str]) -> str:
    """The digest the screening README records: SHA-256 of the sorted ids, one per line, UTF-8, no trailing newline."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def build_holdout_file(libraries: list[str], items: list[dict]) -> dict:
    """The `ids.json` content of a screening set; raises ValueError on an item outside the named libraries."""
    outside = [item["id"] for item in items if item["library"] not in libraries]
    if outside:
        raise ValueError(f"{len(outside)} items outside the held-out libraries, first {outside[0]!r}")
    ids = sorted(item["id"] for item in items)
    return {
        "libraries": sorted(libraries),
        "ids": ids,
        "candidate_ids": sorted({item["candidate_id"] for item in items}),
        "ids_sha256": id_list_sha256(ids),
    }


def load_holdout(path: Path) -> Holdout:
    """Read a holdout file; raises ValueError when its id list no longer matches its recorded digest."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if id_list_sha256(data["ids"]) != data["ids_sha256"]:
        raise ValueError(f"{path}: the id list does not match ids_sha256")
    return Holdout(frozenset(data["libraries"]), frozenset(data["ids"]), frozenset(data["candidate_ids"]))


def drop_held_out(records: list[dict], holdout: Holdout | None) -> tuple[list[dict], int]:
    """The records the holdout does not cover, and how many it dropped; `None` keeps every record."""
    if holdout is None:
        return records, 0
    kept = [record for record in records if not holdout.covers(record)]
    return kept, len(records) - len(kept)
