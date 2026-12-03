"""Leaderboard tables computed from per-item scored rows, on the items every compared row scored.

A row's numbers are recomputed here from its scored completions, never copied from a summary, so two rows in one
table always rest on the same items even when their runs built slightly different item sets.
"""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.bench.dataset import NATURAL_V1, Benchmark
from docs_over_priors.build.splits import BOTH_POOLS, FAMILY_ORDER
from docs_over_priors.catalog import FAMILIES
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import run_eval
from docs_over_priors.eval.breakdown import Rate
from docs_over_priors.natural import evaluation as natural_evaluation

SEED_VIEW, MEAN_VIEW = "seed0", "mean"
HEADLINE_COLUMNS = (
    ("mutated", "mutated"),
    ("in_place", "mutated_in_place"),
    ("module", "mutated_module"),
    ("control", "control"),
)
LOCAL, ENDPOINT = "local weights, HF generate", "endpoint, provider's serving stack"


class LeaderboardError(ValueError):
    """A result file or entry list cannot be turned into leaderboard rows."""


@dataclass(frozen=True)
class Entry:
    label: str
    serving: str
    k: str
    temperature: float | None
    notes: str
    own: list[dict]
    natural: list[dict]


def _k(max_new_tokens: int, reasoning_tokens: int = 0) -> str:
    return f"{max_new_tokens}+{reasoning_tokens}" if reasoning_tokens else str(max_new_tokens)


def _split_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    own = [row for row in rows if "outcomes" in row and "control" in row and "benchmark" not in row]
    natural = [row for row in rows if row.get("benchmark") == natural_evaluation.NAME]
    return own, natural


def entry_from_rows(rows: list[dict], spec: dict) -> Entry:
    """A row of the leaderboard from scored completions; `spec` names it and states its protocol."""
    missing = [name for name in ("label", "serving", "k") if not spec.get(name)]
    if missing:
        raise LeaderboardError(f"{spec.get('label', 'an entry')} needs {', '.join(missing)}")
    own, natural = _split_rows(rows)
    if not own:
        raise LeaderboardError(f"{spec['label']}: no own-eval rows among the scored completions")
    return Entry(
        spec["label"], spec["serving"], str(spec["k"]), spec.get("temperature"), spec.get("notes", ""), own, natural
    )


def entry_from_report(path: Path) -> Entry:
    """A row from a report `run` wrote, with the completions file it names beside it."""
    report = json.loads(path.read_text(encoding="utf-8"))
    protocol, model = report["protocol"], report["model"]
    spec = {
        "label": model["label"],
        "serving": LOCAL if model["kind"] == "hf" else ENDPOINT,
        "k": _k(protocol["max_new_tokens"], protocol["reasoning_tokens"]),
        "temperature": protocol["temperature"],
    }
    return entry_from_rows(read_jsonl(path.parent / report["completions"]), spec)


def load_entries(path: Path) -> list[Entry]:
    """Entries listed in a JSON file, each naming a scored-completions file beside it and its expected sha256."""
    entries = []
    for spec in json.loads(path.read_text(encoding="utf-8"))["entries"]:
        source = path.parent / spec["path"]
        if "sha256" in spec and hashlib.sha256(source.read_bytes()).hexdigest() != spec["sha256"]:
            raise LeaderboardError(f"{spec['path']} does not match the sha256 in {path.name}")
        entries.append(entry_from_rows(read_jsonl(source), spec))
    return entries


def _seeds(rows: list[dict]) -> set[int]:
    return {row["seed"] for row in rows}


def _pairs(rows: list[dict]) -> set[tuple[int, str]]:
    return {(row["seed"], row["id"]) for row in rows}


def _stats(rows: list[dict]) -> dict:
    """`run_eval`'s slice and family statistics of own-eval rows, grouped by seed."""
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
    return run_eval.summarize(dict(sorted(by_seed.items())), BOTH_POOLS, run_eval.MIXED)


def _cell(stats: dict | None, view: str) -> dict | None:
    if not stats or stats["mean"] is None:
        return None
    if view == SEED_VIEW:
        return {"rate": stats["per_seed"][0], "passed": stats["passed"][0], "total": stats["total"][0]}
    return {"rate": stats["mean"], "std": stats["std"]}


def _natural_stats(rows: list[dict], seeds: list[int]) -> dict:
    return run_eval.slice_stats(
        [
            Rate(sum(row["passed"] for row in rows if row["seed"] == seed), sum(row["seed"] == seed for row in rows))
            for seed in seeds
        ]
    )


def build_view(entries: list[Entry], release: Benchmark, view: str, natural_slice: str = NATURAL_V1) -> dict:
    """Rows of one view: seed 0 of every entry, or the seeds shared by the entries with several, best first."""
    if view == SEED_VIEW:
        members = [entry for entry in entries if 0 in _seeds(entry.own)]
        seeds = [0]
    else:
        members = [entry for entry in entries if len(_seeds(entry.own)) > 1]
        seeds = sorted(set.intersection(*(_seeds(entry.own) for entry in members))) if members else []
    if not members:
        return {"items": {}, "rows": []}
    released = {(row["eval_seed"], row["id"]) for row in release.own}
    shared = set.intersection(*(_pairs(entry.own) for entry in members)) & released
    shared = {pair for pair in shared if pair[0] in seeds}
    natural_ids = {row["id"] for row in release.natural.get(natural_slice, [])}
    holders = [entry for entry in members if {row["seed"] for row in entry.natural} >= set(seeds)]
    shared_natural = (
        set.intersection(*({row["id"] for row in entry.natural} for entry in holders)) & natural_ids
        if holders
        else set()
    )
    rows = []
    first = _stats([row for row in members[0].own if (row["seed"], row["id"]) in shared])
    for entry in members:
        stats = _stats([row for row in entry.own if (row["seed"], row["id"]) in shared])
        natural = None
        if entry in holders and shared_natural:
            kept = [row for row in entry.natural if row["id"] in shared_natural and row["seed"] in seeds]
            natural = _cell(_natural_stats(kept, seeds), view)
        cells = {name: _cell(stats["slices"].get(key), view) for name, key in HEADLINE_COLUMNS} | {"natural": natural}
        families = {
            family: _cell(stats["families"][family]["mutated"], view) if family in stats["families"] else None
            for family in FAMILY_ORDER
        }
        rows.append({"model": entry.label, "metrics": cells, "families": families})
    items = {
        "seeds": seeds,
        "mutated_per_seed": first["slices"]["mutated"]["total"],
        "control_per_seed": first["slices"]["control"]["total"],
        "natural": len(shared_natural),
    }
    return {"items": items, "rows": sorted(rows, key=lambda row: -row["metrics"]["mutated"]["rate"])}


def protocol_rows(entries: list[Entry]) -> list[dict]:
    return [
        {
            "model": entry.label,
            "serving": entry.serving,
            "k": entry.k,
            "temperature": entry.temperature,
            "seeds": sorted(_seeds(entry.own)),
            "natural": bool(entry.natural),
            "notes": entry.notes,
        }
        for entry in entries
    ]


def cell(value: dict | None) -> str:
    if value is None:
        return "n/a"
    text = f"{value['rate'] * 100:.1f}"
    if "std" in value:
        return text if value["std"] is None else f"{text} ± {value['std'] * 100:.1f}"
    return f"{text} ({value['passed']}/{value['total']})"


def _markdown(header: list[str], body: list[list[str]], numeric: bool = True) -> list[str]:
    aligned = ["---", *(("---:" if numeric else "---") for _ in header[1:])]
    return [f"| {' | '.join(header)} |", f"| {' | '.join(aligned)} |", *(f"| {' | '.join(row)} |" for row in body)]


def _family_header(family: str) -> str:
    return family if FAMILIES[family].seen_in_training else f"{family}†"


def _view_markdown(title: str, note: str, view: dict) -> list[str]:
    items, rows = view["items"], view["rows"]
    metrics = [name for name, _ in HEADLINE_COLUMNS]
    head = _markdown(
        ["Model", *metrics, "natural"],
        [[row["model"], *(cell(row["metrics"][name]) for name in (*metrics, "natural"))] for row in rows],
    )
    by_family = _markdown(
        ["Model", *map(_family_header, FAMILY_ORDER)],
        [[row["model"], *(cell(row["families"][family]) for family in FAMILY_ORDER)] for row in rows],
    )
    counts = lambda name: "/".join(map(str, items[f"{name}_per_seed"]))  # noqa: E731
    scope = (
        f"Items every row below scored ({'seed' if len(items['seeds']) == 1 else 'seeds'} "
        f"{','.join(map(str, items['seeds']))}, one count each): {counts('mutated')} mutated and "
        f"{counts('control')} control own-eval rows, {items['natural']} natural items where run."
    )
    return [f"## {title}", "", note, scope, "", *head, "", "Mutated pass@1 per family:", "", *by_family, ""]


def render_markdown(entries: list[Entry], release: Benchmark, natural_slice: str = NATURAL_V1) -> str:
    lines = ["# Docs-over-Priors Bench leaderboard", ""]
    seed_view = build_view(entries, release, SEED_VIEW, natural_slice)
    mean_view = build_view(entries, release, MEAN_VIEW, natural_slice)
    if seed_view["rows"]:
        lines += _view_markdown(
            "Evaluation seed 0 (every row)",
            "Pass@1 in percent with passed/total. Seed 0 is the only seed measured for every row, so these rows "
            "compare like with like; `natural` is n/a where the slice was not run.",
            seed_view,
        )
    if mean_view["rows"]:
        lines += _view_markdown(
            "All seeds (rows measured on several)",
            "Pass@1 in percent, mean ± standard deviation over evaluation seeds.",
            mean_view,
        )
    lines += [
        "## Protocol of each row",
        "",
        *_markdown(
            ["Model", "Serving", "K (answer + reasoning tokens)", "Temperature", "Seeds", "Natural", "Notes"],
            [
                [
                    row["model"],
                    row["serving"],
                    row["k"],
                    "n/a" if row["temperature"] is None else f"{row['temperature']:g}",
                    ",".join(map(str, row["seeds"])),
                    "yes" if row["natural"] else "no",
                    row["notes"] or "-",
                ]
                for row in protocol_rows(entries)
            ],
            numeric=False,
        ),
        "",
        "† family held out of our recipe's training (a label of our rows; it says nothing about the other models). Hosted rows ran at the provider's serving stack and sampling defaults beyond "
        "temperature; local rows sample with plain temperature sampling. Scores are comparable across rows only "
        "where the protocol columns agree.",
        "",
    ]
    return "\n".join(lines)


def render_json(entries: list[Entry], release: Benchmark, natural_slice: str = NATURAL_V1) -> str:
    document = {
        "views": {view: build_view(entries, release, view, natural_slice) for view in (SEED_VIEW, MEAN_VIEW)},
        "protocol": protocol_rows(entries),
    }
    return json.dumps(document, indent=2) + "\n"
