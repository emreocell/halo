"""Drop candidates whose function CodeUpdateArena or the natural slice already uses.

A candidate's function paths come from its signature lines (`math.hypot(*coordinates)` gives `math.hypot`; a builtin
such as `zip(...)` gives `builtins.zip`). The match is by function, not by change, on purpose: a train item must not
touch a function an evaluation set holds, whatever change either one describes.
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.natural.changes import CHANGES
from docs_over_priors.natural.cua_overlap import function_paths as natural_function_paths
from docs_over_priors.realchange.candidates import Candidate

SIGNATURE_PATH = re.compile(r"^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*(?:\(|$)")


@dataclass(frozen=True)
class OverlapHit:
    path: str
    against: str
    detail: str


def function_paths(candidate: Candidate) -> tuple[str, ...]:
    """The dotted paths a candidate's signatures name, plus its `api` (a builtin's path starts with `builtins`)."""
    names = [candidate.api, *candidate.signatures]
    paths = []
    for name in names:
        found = SIGNATURE_PATH.match(name.strip())
        if found:
            path = found.group(1)
            paths.append(
                path if "." in path and path.split(".")[0] == candidate.module else f"{candidate.module}.{path}"
            )
    return tuple(dict.fromkeys(paths))


def arena_updates(rows: list[dict]) -> dict[str, list[str]]:
    """CodeUpdateArena's update descriptions grouped by `api_path`."""
    updates: defaultdict[str, list[str]] = defaultdict(list)
    for row in rows:
        updates[row["update"]["api_path"]].append(row["update"]["description"])
    return dict(updates)


def natural_paths(changes: list[dict]) -> dict[str, str]:
    """Function path -> natural change key, from records of `{"key", "paths"}` (see `natural_records`)."""
    return {path: record["key"] for record in changes for path in record["paths"]}


def find_hits(candidate: Candidate, arena: dict[str, list[str]], natural: dict[str, str]) -> list[OverlapHit]:
    """Hits on a candidate's function paths (see `path_hits`)."""
    return path_hits(function_paths(candidate), arena, natural)


def path_hits(paths: tuple[str, ...], arena: dict[str, list[str]], natural: dict[str, str]) -> list[OverlapHit]:
    """Hits on function paths; a method's class path (`collections.Counter` for `.total`) counts too."""
    hits = []
    for path in paths:
        for owner in dict.fromkeys((path, path.rpartition(".")[0])):
            if owner in arena:
                hits.append(OverlapHit(path, "code_update_arena", arena[owner][0][:160]))
            if owner in natural:
                hits.append(OverlapHit(path, "natural_slice", natural[owner]))
    return hits


def split_overlaps(
    candidates: list[Candidate], arena: dict[str, list[str]], natural: dict[str, str]
) -> tuple[list[Candidate], dict[str, list[OverlapHit]]]:
    """The candidates with no overlap, and the hits of every dropped one by candidate id."""
    kept, dropped = [], {}
    for candidate in candidates:
        hits = find_hits(candidate, arena, natural)
        if hits:
            dropped[candidate.id] = hits
        else:
            kept.append(candidate)
    return kept, dropped


def load_natural_records(path: Path) -> list[dict]:
    """The `[{"key", "paths", ...}]` JSON list that describes the natural slice's changes."""
    return json.loads(path.read_text(encoding="utf-8"))


def natural_records() -> list[dict]:
    """The natural slice's changes as they are on this branch, in the form `recheck` reads."""
    return [
        {
            "key": key,
            "module": change.module,
            "paths": list(natural_function_paths(change)),
            "text": "\n".join([change.quote, *change.signatures]),
        }
        for key, change in CHANGES.items()
    ]
