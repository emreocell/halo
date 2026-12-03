"""Comparison table of eval result JSON files against a baseline, in percentage points.

    python -m docs_over_priors.modal.experiment_report --baseline base.json eval_ref.json eval_rft.json

Each cell is a mean over the eval seeds with its standard deviation (`72.4 +-1.2`) or, for CodeUpdateArena, a rate over
the scorable items, followed by the change against the baseline in points. UPass counts a pass that also fails
without the update. A result of the evaluation-only natural slice adds a `natural pass` column.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

POINTS = 100.0
EXTERNAL = "code_update_arena"
NATURAL = "natural"
NATURAL_COLUMN = "natural pass"
SLICE_COLUMNS = (
    ("unseen mut", "unseen_family_mutated"),
    ("seen mut", "seen_family_mutated"),
    ("mutated", "mutated"),
    ("control", "control"),
)
OPTIONAL_SLICE_COLUMNS = (
    ("primary unseen mut", "primary_unseen_family_mutated"),
    ("mut in_place", "mutated_in_place"),
    ("mut module", "mutated_module"),
)
CUA_COLUMNS = (
    ("CUA doc UPass", "documented", "upass"),
    ("CUA doc pass", "documented", "pass"),
    ("CUA undoc UPass", "undocumented", "upass"),
)


@dataclass(frozen=True)
class Metric:
    """A rate in [0, 1] with its standard deviation over seeds, when there is one."""

    value: float
    std: float | None = None


def load_result(path: Path) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    if "slices" not in result:
        raise ValueError(f"{path.name}: not an eval result (no `slices`)")
    if result.get("incomplete"):
        raise ValueError(f"{path.name}: an incomplete checkpoint, not a finished eval result")
    return result


def extract_metrics(result: dict) -> dict[str, Metric | None]:
    """Every table column of one result; None where the result has no such number (a skipped external eval)."""
    metrics: dict[str, Metric | None] = {}
    for label, name in (*SLICE_COLUMNS, *OPTIONAL_SLICE_COLUMNS):
        stats = result["slices"].get(name)
        metrics[label] = None if not stats or stats["mean"] is None else Metric(stats["mean"], stats["std"])
    external = result.get("external", {}).get(EXTERNAL, {})
    conditions = external.get("conditions") if external.get("status") == "ok" else None
    # With several samples per item the pooled rate replaces the sample-0 one.
    pooled = external.get("samples", {}).get("conditions") or conditions
    for label, condition, kind in CUA_COLUMNS:
        rate = pooled[condition][kind]["rate"] if pooled else None
        metrics[label] = None if rate is None else Metric(rate)
    natural = result.get("external", {}).get(NATURAL, {})
    summary = natural["pass"] if natural.get("status") == "ok" else None
    metrics[NATURAL_COLUMN] = None if summary is None else Metric(summary["mean"], summary["std"])
    return metrics


def format_cell(metric: Metric | None, reference: Metric | None) -> str:
    if metric is None:
        return "n/a"
    text = f"{metric.value * POINTS:.1f}"
    if metric.std is not None:
        text += f" +-{metric.std * POINTS:.1f}"
    if reference is not None:
        text += f" ({(metric.value - reference.value) * POINTS:+.1f})"
    return text


def column_names(all_metrics: Sequence[dict[str, Metric | None]]) -> list[str]:
    optional = [label for label, _ in OPTIONAL_SLICE_COLUMNS if any(metrics[label] for metrics in all_metrics)]
    natural = [NATURAL_COLUMN] if any(metrics[NATURAL_COLUMN] for metrics in all_metrics) else []
    return [label for label, _ in SLICE_COLUMNS] + optional + [label for label, _, _ in CUA_COLUMNS] + natural


def scorable_items(result: dict) -> str:
    references = result.get("external", {}).get(EXTERNAL, {}).get("references")
    return "n/a" if not references else str(references["scorable"])


def natural_items(result: dict) -> int | None:
    natural = result.get("external", {}).get(NATURAL, {})
    return natural["items"] if natural.get("status") == "ok" else None


def format_table(baseline: tuple[str, dict], runs: Sequence[tuple[str, dict]]) -> str:
    """One row per model, the baseline first; cells show the change against the baseline in points."""
    base_label, base_result = baseline
    base_metrics = extract_metrics(base_result)
    entries = [(base_label, base_metrics, base_result), *((label, extract_metrics(r), r) for label, r in runs)]
    names = column_names([metrics for _, metrics, _ in entries])
    rows = [
        ["model", *names],
        [base_label, *(format_cell(base_metrics[name], None) for name in names)],
        *(
            [label, *(format_cell(metrics[name], base_metrics[name]) for name in names)]
            for label, metrics, _ in entries[1:]
        ),
    ]
    widths = [max(len(row[column]) for row in rows) for column in range(len(names) + 1)]
    lines = ["  ".join(cell.ljust(widths[column]) for column, cell in enumerate(row)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * width for width in widths))
    notes = [f"{label}: CodeUpdateArena scorable items {scorable_items(result)}" for label, _, result in entries]
    notes += [
        f"{label}: natural slice items {count}" for label, _, result in entries if (count := natural_items(result))
    ]
    return "\n".join([*lines, "", "values are percent; (+x.x) is the change against the baseline in points", *notes])


def label_for(path: Path) -> str:
    return path.stem.removeprefix("eval_")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m docs_over_priors.modal.experiment_report",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--baseline", type=Path, required=True, help="eval result JSON of the model to compare against"
    )
    parser.add_argument("results", type=Path, nargs="+", help="eval result JSON files, one row each")
    parser.add_argument("--labels", nargs="+", default=None, help="row labels (default: file names)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.labels is not None and len(args.labels) != len(args.results):
        parser.error("--labels needs one label per result file")
    try:
        baseline = (label_for(args.baseline) or "baseline", load_result(args.baseline))
        labels = args.labels or [label_for(path) for path in args.results]
        runs = [(label, load_result(path)) for label, path in zip(labels, args.results, strict=True)]
    except (OSError, ValueError, KeyError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    sys.stdout.write(format_table(baseline, runs) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
