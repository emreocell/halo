"""Command line for the data pipeline: stage files for the Modal jobs, then the training datasets."""

import argparse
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
from docs_over_priors.data_pipeline.groups import join_groups, load_scores
from docs_over_priors.data_pipeline.jsonl import write_jsonl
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
    eval_items = load_items(args.eval_items, allow_controls=True) if args.eval_items is not None else None
    if eval_items is not None and not eval_items:
        raise ValueError("--eval-items holds no rows, so there is nothing to check the training items against")
    check_train_items(items, eval_items)
    groups = join_groups(items, load_samples(args.samples), load_scores(args.scores))
    summary = write_dataset_artifacts(
        items,
        groups,
        args.out_dir,
        eval_item_count=len(eval_items) if eval_items is not None else None,
        max_per_prompt=args.max_per_prompt,
        easy_max_per_prompt=args.easy_max_per_prompt,
    )
    sys.stdout.write(summary)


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
    datasets.set_defaults(handler=run_datasets)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.handler is run_datasets and (args.max_per_prompt < 1 or (args.easy_max_per_prompt or 0) < 0):
        parser.error("--max-per-prompt must be at least 1 and --easy-max-per-prompt non-negative")
    args.handler(args)
    return 0
