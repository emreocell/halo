"""One comparison table from stored scored completions; it generates and scores nothing.

Our adapters keep their stored K=3 completions: the table gives the mean over their training runs of each run's
per-item sample means (an estimate of the K=1 rate) with the spread (max - min) between runs. Hosted models have one
sample per prompt. A second view restricts every model to the item IDs the hosted runs scored. A metric without
stored results is None; nothing is estimated.

python -m docs_over_priors.eval.compare_models --spec spec.json --out-json report.json --out-md report.md
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

from docs_over_priors.anywhere.seed_replicas import arena_rates
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import humaneval
from docs_over_priors.eval.paired import CUA_BENCHMARK, collect_metrics

CUA_RATES = ("pass", "upass", "hedged", "undocumented_pass")
OWN_RATES = ("mutated", "control")
RATES = (*CUA_RATES, *OWN_RATES, humaneval.NAME)
MISSING = "—"


def _read(paths: list[str]) -> list[dict]:
    return [row for path in paths for row in read_jsonl(Path(path))]


def hosted_ids(paths: list[str]) -> set[str]:
    """IDs of the documented CUA completions in the given hosted scored files."""
    return {
        row["id"] for row in _read(paths) if row.get("benchmark") == CUA_BENCHMARK and row["condition"] == "documented"
    }


def _mean_of_items(items: dict[tuple, list[float]] | None) -> float | None:
    return statistics.fmean(statistics.fmean(values) for values in items.values()) if items else None


def run_rates(run: dict, ids: set[str] | None = None, own_seeds: set[int] | None = None) -> dict:
    """Rates of one run's stored files. `ids` restricts the CUA items, `own_seeds` the own-eval seeds."""
    rates: dict = dict.fromkeys(RATES)
    counts = {"cua_items": 0, "own_mutated": 0, "own_control": 0, "humaneval": 0}
    cua_rows = [
        row
        for row in _read(run.get("cua", []))
        if row.get("benchmark") == CUA_BENCHMARK and (ids is None or row["id"] in ids)
    ]
    arena = arena_rates(cua_rows)
    if arena is not None:
        rates.update({rate: arena[rate] for rate in CUA_RATES})
        counts["cua_items"] = arena["items"]
    own_rows = [
        row
        for row in _read(run.get("own", []))
        if "outcomes" in row and "control" in row and (own_seeds is None or row["seed"] in own_seeds)
    ]
    own = collect_metrics(own_rows)
    for name in OWN_RATES:
        rates[name] = _mean_of_items(own.get(name))
        counts[f"own_{name}"] = len(own.get(name, {}))
    he_rows = [row for row in _read(run.get("humaneval", [])) if row.get("benchmark") == humaneval.NAME]
    he = collect_metrics(he_rows)
    rates[humaneval.NAME] = _mean_of_items(he.get(humaneval.NAME))
    counts["humaneval"] = len(he.get(humaneval.NAME, {}))
    return {"name": run["name"], "rates": rates, "counts": counts}


def model_rates(model: dict, ids: set[str] | None = None, own_seeds: set[int] | None = None) -> dict:
    """Mean over the model's runs for every rate that all of its runs have, and the spread between runs."""
    runs = [run_rates(run, ids, own_seeds) for run in model["runs"]]
    summary: dict = {"runs": runs, "mean": dict.fromkeys(RATES), "spread": dict.fromkeys(RATES)}
    for rate in RATES:
        points = [run["rates"][rate] for run in runs]
        if runs and None not in points:
            summary["mean"][rate] = statistics.fmean(points)
            if len(points) > 1:
                summary["spread"][rate] = max(points) - min(points)
    return summary


def build(spec: dict) -> dict:
    ids = hosted_ids(spec["hosted_ids_from"])
    models = []
    for model in spec["models"]:
        models.append(
            {
                "label": model["label"],
                "kind": model["kind"],
                "params": model.get("params", MISSING),
                "note": model.get("note", ""),
                "all_items": model_rates(model),
                "same_items": model_rates(model, ids),
                "own_seed_0": model_rates(model, own_seeds={0}),
            }
        )
    return {"hosted_item_count": len(ids), "models": models}


def _percent(value: float | None) -> str:
    return MISSING if value is None else f"{100 * value:.1f}"


def _cell(summary: dict, rate: str) -> str:
    mean, spread = summary["mean"][rate], summary["spread"][rate]
    if mean is None:
        return MISSING
    text = _percent(mean)
    return text if spread is None else f"{text} (Δ{100 * spread:.1f})"


def _count_cell(summary: dict, rate: str, counts_key: str) -> str:
    """Hosted K=1 cell with its count, e.g. `58.7 (373/635)`."""
    mean = summary["mean"][rate]
    if mean is None:
        return MISSING
    total = summary["runs"][0]["counts"][counts_key]
    return f"{_percent(mean)} ({round(mean * total)}/{total})"


def _row(model: dict, view: str, rates: tuple[str, ...]) -> list[str]:
    summary = model[view]
    hosted = model["kind"] == "hosted"
    cells = []
    for rate in rates:
        counts_key = "cua_items" if rate in CUA_RATES else f"own_{rate}"
        cells.append(_count_cell(summary, rate, counts_key) if hosted and summary["runs"] else _cell(summary, rate))
    return cells


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def render_markdown(report: dict) -> str:
    models = report["models"]
    main = ("pass", "upass", "hedged", "undocumented_pass", "mutated", "control", humaneval.NAME)
    header = [
        "Model",
        "CUA doc pass",
        "CUA doc UPass",
        "Hedged share",
        "CUA undoc pass",
        "Own mutated",
        "Own control",
        "HumanEval",
        "Params (total / active)",
    ]
    lines = ["## Table 1: every model on its own item set (percent)", ""]
    lines += _table(header, [[m["label"], *_row(m, "all_items", main), m["params"]] for m in models])
    lines += [
        "",
        f"## Table 2: documented view restricted to the {report['hosted_item_count']} hosted items (percent)",
        "",
    ]
    same = ("pass", "upass", "hedged", "undocumented_pass")
    lines += _table(
        ["Model", "Items", "CUA doc pass", "CUA doc UPass", "Hedged share", "CUA undoc pass"],
        [
            [
                m["label"],
                str(m["same_items"]["runs"][0]["counts"]["cua_items"]) if m["same_items"]["runs"] else MISSING,
                *_row(m, "same_items", same),
            ]
            for m in models
        ],
    )
    lines += ["", "## Table 3: own-eval on seed 0 only (the slice the hosted models saw; percent)", ""]
    own = ("mutated", "control")
    lines += _table(
        ["Model", "Own mutated", "Own control"], [[m["label"], *_row(m, "own_seed_0", own)] for m in models]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build(json.loads(args.spec.read_text(encoding="utf-8")))
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
