"""Re-check kept real-change items against the full natural slice and CodeUpdateArena, by function path and by text.

A natural record is `{"key", "module", "paths", "text"}` (`text` is the change's quote and signatures). An item is
dropped when its change names a function a record holds (the pilot's rule), when its change's text mentions a function
name of a record of the same module, or when the two texts share long word runs. A change on the class that holds a
natural method is only reported as a near hit.
"""

import re
from dataclasses import dataclass

from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.overlap import OverlapHit, function_paths, path_hits

WORD = re.compile(r"\w+")
RUN_WORDS = 6
SHARED_RUN_FRACTION = 0.25
MIN_NAME_CHARS = 3


@dataclass(frozen=True)
class Verdict:
    """Why an item's change overlaps (`hits`, each `"<kind>: <detail>"`) or only nears (`near`) an evaluation set."""

    change: str
    hits: tuple[str, ...]
    near: tuple[str, ...]


def word_runs(text: str) -> set[tuple[str, ...]]:
    words = WORD.findall(text.lower())
    return {tuple(words[start : start + RUN_WORDS]) for start in range(len(words) - RUN_WORDS + 1)}


def shared_runs(left: str, right: str) -> float:
    """The fraction of the shorter text's word runs the other text also holds."""
    runs_left, runs_right = word_runs(left), word_runs(right)
    if not runs_left or not runs_right:
        return 0.0
    return len(runs_left & runs_right) / min(len(runs_left), len(runs_right))


def candidate_text(candidate: Candidate) -> str:
    return "\n".join([candidate.quote, *candidate.signatures, candidate.new_behavior])


def function_names(record: dict) -> set[str]:
    """The last name of each path of a record, dunder underscores stripped, short names left out."""
    names = {path.rpartition(".")[2].strip("_") for path in record["paths"]}
    return {name for name in names if len(name) >= MIN_NAME_CHARS}


def named_in(name: str, text: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", text) is not None


def classify(candidate: Candidate, arena: dict[str, list[str]], natural: list[dict]) -> Verdict:
    """The path, name and text hits of one change, plus near hits (same class as a natural method)."""
    paths = function_paths(candidate)
    return classify_change(
        candidate.id, candidate.api, candidate.module, paths, candidate_text(candidate), arena, natural
    )


def classify_change(
    change: str,
    shown: str,
    module: str,
    paths: tuple[str, ...],
    text: str,
    arena: dict[str, list[str]],
    natural: list[dict],
) -> Verdict:
    """`classify` for a change given by its id, shown name, module, function paths and text."""
    by_path = {path: record["key"] for record in natural for path in record["paths"]}
    hits = [f"{hit.against}: {hit.path} ({hit.detail[:60]})" for hit in path_hits(paths, arena, by_path)]
    near = []
    for record in natural:
        if record["module"] == module:
            for name in sorted(function_names(record)):
                if named_in(name, text):
                    hits.append(f"natural_slice: text names {name!r} of {record['key']}")
            fraction = shared_runs(text, record["text"])
            if fraction >= SHARED_RUN_FRACTION:
                hits.append(f"natural_slice: {fraction:.2f} of word runs shared with {record['key']}")
        classes = {path.rpartition(".")[0] for path in record["paths"]}
        if set(paths) & classes:
            near.append(f"natural_slice: {shown} is the class of {record['key']}")
    for path, descriptions in arena.items():
        if path.split(".")[0] == module and any(
            shared_runs(text, description) >= SHARED_RUN_FRACTION for description in descriptions
        ):
            hits.append(f"code_update_arena: text shares word runs with an update of {path}")
    return Verdict(change, tuple(dict.fromkeys(hits)), tuple(dict.fromkeys(near)))


def split_rows(rows: list[dict], verdicts: dict[str, Verdict]) -> tuple[list[dict], list[dict]]:
    """Kept rows, and dropped rows, by their `meta.change`."""
    kept, dropped = [], []
    for row in rows:
        (dropped if verdicts[row["meta"]["change"]].hits else kept).append(row)
    return kept, dropped


def split_by_text(
    candidates: list[Candidate], arena: dict[str, list[str]], natural: list[dict]
) -> tuple[list[Candidate], dict[str, list[OverlapHit]]]:
    """The candidates with no path, name or text hit, and the hits of every dropped one by candidate id."""
    kept, dropped = [], {}
    for candidate in candidates:
        verdict = classify(candidate, arena, natural)
        if verdict.hits:
            dropped[candidate.id] = [OverlapHit(candidate.api, "recheck", hit) for hit in verdict.hits]
        else:
            kept.append(candidate)
    return kept, dropped
