"""Command line for the data pipeline: stage files for the Modal jobs, then the training datasets."""

import argparse
import json
import sys
from pathlib import Path

from docs_over_priors.build.cli import write_jsonl
from docs_over_priors.data_pipeline.groups import join_groups, load_scores
from docs_over_priors.data_pipeline.leakage import check_train_items
from docs_over_priors.data_pipeline.offline_grpo import select_mixed_groups
from docs_over_priors.data_pipeline.pass_statistics import format_summary, summarize
from docs_over_priors.data_pipeline.records import load_items, load_samples
from docs_over_priors.data_pipeline.reference_sft import build_reference_rows
from docs_over_priors.data_pipeline.rejection_sft import select_passing
from docs_over_priors.data_pipeline.stage_inputs import prompt_rows, scoring_rows

OFFLINE_GRPO_FILE = "offline_grpo.jsonl"
REJECTION_SFT_FILE = "rft_sft.jsonl"
REFERENCE_SFT_FILE = "reference_sft.jsonl"
REPORT_FILE = "report.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.data_pipeline", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prompts = commands.add_parser("prompts", help="write the prompt file that modal/sample_vllm.py reads")
    prompts.add_argument("--items", type=Path, nargs="+", required=True, help="train item JSONL files")
    prompts.add_argument("--out", type=Path, required=True)

    scoring = commands.add_parser("score-input", help="write the file that modal/score_batch.py reads")
    scoring.add_argument("--items", type=Path, nargs="+", required=True)
    scoring.add_argument("--samples", type=Path, required=True, help="output of modal/sample_vllm.py")
    scoring.add_argument("--out", type=Path, required=True)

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
    return parser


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
    eval_items = load_items(args.eval_items, allow_controls=True) if args.eval_items is not None else None
    if eval_items is not None and not eval_items:
        raise ValueError("--eval-items holds no rows, so there is nothing to check the training items against")
    check_train_items(items, eval_items)
    groups = join_groups(items, load_samples(args.samples), load_scores(args.scores))

    grpo_rows, filter_report = select_mixed_groups(groups)
    rft_rows = select_passing(groups, args.max_per_prompt, args.easy_max_per_prompt)
    reference_rows = build_reference_rows(items)
    summary = summarize(groups)

    files = {OFFLINE_GRPO_FILE: grpo_rows, REJECTION_SFT_FILE: rft_rows, REFERENCE_SFT_FILE: reference_rows}
    for name, rows in files.items():
        write_jsonl(args.out_dir / name, rows)
    report = {
        "items": len(items),
        "leakage_checked_against_eval_items": len(eval_items) if eval_items is not None else None,
        "offline_grpo_filter": vars(filter_report),
        "rows": {name: len(rows) for name, rows in files.items()},
        "max_per_prompt": args.max_per_prompt,
        "easy_max_per_prompt": args.easy_max_per_prompt,
        **summary,
    }
    (args.out_dir / REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"{format_summary(summary)}\n"
        f"offline GRPO groups: kept {filter_report.kept} of {filter_report.total} "
        f"(dropped {filter_report.all_failed} all-failed, {filter_report.all_passed} all-passed)\n"
        f"rows written: {', '.join(f'{name}={len(rows)}' for name, rows in files.items())}\n"
        f"out={args.out_dir}\n"
    )


COMMANDS = {"prompts": run_prompts, "score-input": run_score_input, "datasets": run_datasets}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "datasets" and (args.max_per_prompt < 1 or (args.easy_max_per_prompt or 0) < 0):
        parser.error("--max-per-prompt must be at least 1 and --easy-max-per-prompt non-negative")
    COMMANDS[args.command](args)
    return 0
