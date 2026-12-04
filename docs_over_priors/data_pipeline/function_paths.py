"""Exclude training data by the fully qualified path of the real function it trains on (CodeUpdateArena's, say).

A text-overlap check misses a row that trains on exactly a function an evaluation set scores. An in-place item is
matched by its plan's real callables, a chat row by its update notice's section headings (`=== re.sub ===`, or
`=== re.sub -> re.replace ===` for a rename), which in-place and real-change notices share.
"""

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from docs_over_priors.catalog.in_place import IN_PLACE, IN_PLACE_TARGETS

NOTICE_HEADING = re.compile(r"^=== (\S+)(?: -> \S+)? ===$", re.MULTILINE)


def build_cua_paths(arena_rows: Iterable[dict]) -> list[str]:
    """The sorted `api_path` of every CodeUpdateArena row (`arena-ungrouped.jsonl`)."""
    return sorted({row["update"]["api_path"] for row in arena_rows})


def load_paths(path: Path) -> frozenset[str]:
    """An excluded-path list: a JSON list of dotted paths; raises ValueError on any other shape."""
    paths = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(paths, list) or not paths or not all(isinstance(item, str) and "." in item for item in paths):
        raise ValueError(f"{path}: expected a non-empty JSON list of dotted function paths")
    return frozenset(paths)


def in_place_paths(function: str, steps: Iterable[dict]) -> tuple[str, ...]:
    """The real callables of an in-place plan: its primary pool function's, then each step's (item `meta["steps"]`)."""
    names = [function, *(step["function"] for step in steps)]
    return tuple(dict.fromkeys(IN_PLACE_TARGETS[name].path for name in names))


def item_paths(item: dict) -> tuple[str, ...]:
    """The real callables an in-place item's plan calls; a `lib_api` item calls none."""
    if item["meta"].get("presentation") != IN_PLACE:
        return ()
    return in_place_paths(item["function"], item["meta"]["steps"])


def row_paths(row: dict) -> tuple[str, ...]:
    """The released paths an update notice in a chat row's user messages documents, in order."""
    messages = row.get("prompt") or row.get("messages") or []
    text = "\n".join(message["content"] for message in messages if message["role"] == "user")
    return tuple(dict.fromkeys(NOTICE_HEADING.findall(text)))


def excluded_hits(paths: Iterable[str], excluded: frozenset[str]) -> tuple[str, ...]:
    return tuple(path for path in paths if path in excluded)


def drop_excluded_items(items: list[dict], excluded: frozenset[str]) -> tuple[list[dict], dict[str, tuple[str, ...]]]:
    """The items that call no excluded path, and the hits of every dropped one by item id."""
    kept, dropped = [], {}
    for item in items:
        hits = excluded_hits(item_paths(item), excluded)
        if hits:
            dropped[item["id"]] = hits
        else:
            kept.append(item)
    return kept, dropped


def flag_rows(rows: Iterable[dict], excluded: frozenset[str]) -> dict:
    """Which chat rows document an excluded path: `{rows, flagged_rows, rows_by_path, flagged: {index: [paths]}}`.

    A row documenting two excluded paths counts once in `flagged_rows` and once under each path.
    """
    flagged: dict[int, list[str]] = {}
    total = 0
    for index, row in enumerate(rows):
        total += 1
        hits = excluded_hits(row_paths(row), excluded)
        if hits:
            flagged[index] = list(hits)
    by_path = Counter(path for hits in flagged.values() for path in hits)
    return {
        "rows": total,
        "flagged_rows": len(flagged),
        "rows_by_path": dict(by_path.most_common()),
        "flagged": flagged,
    }
