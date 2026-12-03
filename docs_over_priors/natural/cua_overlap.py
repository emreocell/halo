"""Check that no natural change reproduces a CodeUpdateArena update (same package, function and change).

    python -m docs_over_priors.natural.cua_overlap [--arena FILE]

The natural slice is an external check beside CodeUpdateArena, so one of its changes must not be an update
that benchmark already holds. A change's function paths come from its signature lines; any CodeUpdateArena
row whose `api_path` equals one of them is reported with its description for a person to compare. A change
that names no function (a syntax change) has no path and cannot overlap by function; its report line says so.
The command exits with status 1 when a path overlaps.
"""

import argparse
import json
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.natural.change import Change
from docs_over_priors.natural.changes import CHANGES

ARENA_FILE = "arena-ungrouped.jsonl"
SIGNATURE_PATH = re.compile(r"^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\s*(?:\(|$)")


@dataclass(frozen=True)
class Overlap:
    change: str
    path: str
    rows: int
    descriptions: tuple[str, ...]


def default_arena_path() -> Path:
    return Path(tempfile.gettempdir()) / "docs_over_priors_external" / ARENA_FILE


def function_paths(change: Change) -> tuple[str, ...]:
    """The dotted paths of the callables a change's signature lines name, in order."""
    paths = (SIGNATURE_PATH.match(signature) for signature in change.signatures)
    return tuple(dict.fromkeys(match.group(1) for match in paths if match))


def load_updates(arena: Path) -> dict[str, list[str]]:
    """CodeUpdateArena's update descriptions, grouped by `api_path`."""
    updates = defaultdict(list)
    with arena.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                update = json.loads(line)["update"]
                updates[update["api_path"]].append(update["description"])
    return updates


def find_overlaps(changes: dict[str, Change], updates: dict[str, list[str]]) -> list[Overlap]:
    found = []
    for key, change in changes.items():
        for path in function_paths(change):
            if path in updates:
                descriptions = tuple(dict.fromkeys(updates[path]))
                found.append(Overlap(key, path, len(updates[path]), descriptions))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.natural.cua_overlap", description=__doc__)
    parser.add_argument("--arena", type=Path, default=default_arena_path(), help=f"local copy of {ARENA_FILE}")
    args = parser.parse_args(argv)
    if not args.arena.is_file():
        sys.stderr.write(f"{args.arena} not found: run run_eval --external code_update_arena once or pass --arena\n")
        return 2
    updates = load_updates(args.arena)
    overlaps = find_overlaps(CHANGES, updates)
    sys.stdout.write(f"{len(CHANGES)} changes against {sum(map(len, updates.values()))} CodeUpdateArena rows\n")
    for key, change in CHANGES.items():
        paths = function_paths(change)
        hits = [overlap for overlap in overlaps if overlap.change == key]
        status = "OVERLAP" if hits else ("no function path" if not paths else "clear")
        sys.stdout.write(f"{status:<16} {key:<40} {', '.join(paths)}\n")
        for hit in hits:
            sys.stdout.write(f"    {hit.path}: {hit.rows} arena rows, e.g. {hit.descriptions[0]!r}\n")
    return 1 if overlaps else 0


if __name__ == "__main__":
    sys.exit(main())
