"""Command line for the data pipeline: stage files for the Modal jobs, then the training datasets."""

import argparse
import json
import sys
from pathlib import Path

from docs_over_priors.data_pipeline.dataset_artifacts import (
    OFFLINE_GRPO_FILE as OFFLINE_GRPO_FILE,
)
from docs_over_priors.data_pipeline.dataset_artifacts import (
    REFERENCE_SFT_FILE as REFERENCE_SFT_FILE,
)
from docs_over_priors.data_pipeline.dataset_artifacts import (
    REJECTION_SFT_FILE as REJECTION_SFT_FILE,
)
from docs_over_priors.data_pipeline.dataset_artifacts import (
    REPORT_FILE as REPORT_FILE,
)
from docs_over_priors.data_pipeline.dataset_artifacts import write_dataset_artifacts
from docs_over_priors.data_pipeline.function_paths import build_cua_paths, drop_excluded_items, flag_rows, load_paths
from docs_over_priors.data_pipeline.groups import join_groups, load_scores
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.data_pipeline.leakage import check_train_items
from docs_over_priors.data_pipeline.records import load_items, load_samples
from docs_over_priors.data_pipeline.stage_inputs import prompt_rows, scoring_rows


def run_prompts(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    check_train_items(items)
    write_jsonl(args.out, prompt_rows(items))
    sys.stdout.write(f"prompts={len(items)} out={args.out}\n")


def run_score_input(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    rows = scoring_rows(items, load_samples(args.samples))
    write_jsonl(args.out, rows)
    sys.stdout.write(f"items={len(rows)} completions={sum(len(row['completions']) for row in rows)} out={args.out}\n")


def run_datasets(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    samples, scores = load_samples(args.samples), load_scores(args.scores)
    if args.exclude_function_paths is not None:
        items, dropped = drop_excluded_items(items, load_paths(args.exclude_function_paths))
        samples = {key: value for key, value in samples.items() if key not in dropped}
        scores = {key: value for key, value in scores.items() if key not in dropped}
        sys.stdout.write(f"excluded_function_path_items={len(dropped)}\n")
    eval_items = load_items(args.eval_items, allow_controls=True) if args.eval_items is not None else None
    if eval_items is not None and not eval_items:
        raise ValueError("--eval-items holds no rows, so there is nothing to check the training items against")
    check_train_items(items, eval_items)
    groups = join_groups(items, samples, scores)
    summary = write_dataset_artifacts(
        items,
        groups,
        args.out_dir,
        eval_item_count=len(eval_items) if eval_items is not None else None,
        max_per_prompt=args.max_per_prompt,
        easy_max_per_prompt=args.easy_max_per_prompt,
    )
    sys.stdout.write(summary)


def run_cua_paths(args: argparse.Namespace) -> None:
    paths = build_cua_paths(read_jsonl(args.arena))
    args.out.write_text(json.dumps(paths, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"paths={len(paths)} out={args.out}\n")


def run_exclude_paths(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.rows)
    report = flag_rows(rows, load_paths(args.paths))
    if args.out is not None:
        write_jsonl(args.out, (row for index, row in enumerate(rows) if index not in report["flagged"]))
    if args.report is not None:
        args.report.write_text(json.dumps({"rows_file": str(args.rows), **report}, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"rows={report['rows']} excluded={report['flagged_rows']} by_path={report['rows_by_path']}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.data_pipeline", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prompts = commands.add_parser("prompts", help="write the prompt file that modal/sample_vllm.py reads")
    prompts.add_argument("--items", type=Path, nargs="+", required=True, help="train item JSONL files")
    prompts.add_argument("--out", type=Path, required=True)
    prompts.set_defaults(handler=run_prompts)

    scoring = commands.add_parser("score-input", help="write the file that modal/score_batch.py reads")
    scoring.add_argument("--items", type=Path, nargs="+", required=True)
    scoring.add_argument("--samples", type=Path, required=True, help="output of modal/sample_vllm.py")
    scoring.add_argument("--out", type=Path, required=True)
    scoring.set_defaults(handler=run_score_input)

    datasets = commands.add_parser("datasets", help="write the offline GRPO, RFT-SFT and reference-SFT datasets")
    datasets.add_argument("--items", type=Path, nargs="+", required=True)
    datasets.add_argument("--samples", type=Path, required=True)
    datasets.add_argument("--scores", type=Path, required=True, help="output of modal/score_batch.py")
    datasets.add_argument("--out-dir", type=Path, required=True)
    datasets.add_argument(
        "--eval-items", type=Path, nargs="*", default=None, help="eval item files to check for overlap"
    )
    datasets.add_argument("--max-per-prompt", type=int, default=2, help="passing completions kept per hard prompt")
    datasets.add_argument(
        "--easy-max-per-prompt",
        type=int,
        default=None,
        help="cap for prompts whose completions all passed (default: --max-per-prompt); small values favour hard prompts",
    )
    datasets.add_argument(
        "--exclude-function-paths",
        type=Path,
        default=None,
        help="JSON list of function paths (cua-paths); drop every in-place item whose plan calls one",
    )
    datasets.set_defaults(handler=run_datasets)

    cua_paths = commands.add_parser("cua-paths", help="write the function paths CodeUpdateArena evaluates")
    cua_paths.add_argument("--arena", type=Path, required=True, help="arena-ungrouped.jsonl")
    cua_paths.add_argument("--out", type=Path, required=True)
    cua_paths.set_defaults(handler=run_cua_paths)

    exclude = commands.add_parser(
        "exclude-paths", help="flag (and with --out drop) chat rows whose update notice documents an excluded path"
    )
    exclude.add_argument("--paths", type=Path, required=True, help="JSON list of function paths (cua-paths)")
    exclude.add_argument("--rows", type=Path, required=True, help="chat rows (rft_sft.jsonl)")
    exclude.add_argument("--out", type=Path, default=None, help="write the rows that document no excluded path")
    exclude.add_argument("--report", type=Path, default=None, help="write the flagged row indices and counts")
    exclude.set_defaults(handler=run_exclude_paths)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.handler is run_datasets and (args.max_per_prompt < 1 or (args.easy_max_per_prompt or 0) < 0):
        parser.error("--max-per-prompt must be at least 1 and --easy-max-per-prompt non-negative")
    args.handler(args)
    return 0
