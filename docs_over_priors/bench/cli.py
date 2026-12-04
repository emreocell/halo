"""Command line of the benchmark: `run`, `report`, `verify` and (for maintainers) `freeze`.

python -m docs_over_priors.bench run --model <hub id or local path> [--adapter DIR]
python -m docs_over_priors.bench run --base-url http://host:8000/v1 --model-name <served name>
python -m docs_over_priors.bench report result.json ... [--entries leaderboard/entries.json]
"""

import argparse
import os
import sys
from pathlib import Path

from docs_over_priors.bench import dataset, freeze, leaderboard, runner
from docs_over_priors.bench.dataset import DEFAULT_DATA, NATURAL_V1
from docs_over_priors.build.splits import BOTH_POOLS, POOL_CHOICES
from docs_over_priors.eval.settings import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEEDS,
    DEFAULT_TEMPERATURE,
)


def add_data_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"release directory holding {dataset.MANIFEST_FILE} (default: ${dataset.DATA_ENV} or the packaged data)",
    )


def add_run_parser(commands) -> None:
    run = commands.add_parser("run", help="score a model and write its report and per-item completions")
    add_data_argument(run)
    run.add_argument("--model", help="Hugging Face Hub id or local directory of the weights to score")
    run.add_argument("--adapter", type=Path, help="LoRA adapter directory merged in memory into --model (its base)")
    run.add_argument("--adapter-label", help="name recorded for the adapter instead of its path")
    run.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    run.add_argument("--model-name", help="model name the endpoint serves (with --base-url)")
    run.add_argument("--api-key-env", help=f"environment variable holding the endpoint key (default {runner.KEY_ENV})")
    run.add_argument(
        "--reasoning-tokens",
        type=int,
        default=0,
        help="extra output budget for a reasoning endpoint (K = answer + this)",
    )
    run.add_argument("--label", help="name of the row in the report and the leaderboard")
    run.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="evaluation seeds to score")
    run.add_argument(
        "--pools", choices=POOL_CHOICES, default=BOTH_POOLS, help="items to score; numpy needs the container"
    )
    run.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="K, the answer token limit")
    run.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    run.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="prompts per generate call (local)")
    run.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parallel sandbox and API runs")
    run.add_argument("--natural-slices", nargs="+", help="natural slices to score (default: every active one)")
    run.add_argument("--skip-natural", action="store_true", help="score only the own-eval items")
    run.add_argument("--out", type=Path, help="report JSON (default: dop-bench_<model>.json)")
    run.add_argument("--completions-out", type=Path, help="scored rows with answers (default: beside --out)")
    run.add_argument("--dry-run", action="store_true", help="check the release and print the plan, generate nothing")


def add_freeze_parser(commands) -> None:
    freeze_parser = commands.add_parser("freeze", help="maintainers: build the release from an evaluation run")
    freeze_parser.add_argument("--items-dir", type=Path, required=True, help="directory holding eval_s<seed>.jsonl")
    freeze_parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    freeze_parser.add_argument("--scored", type=Path, required=True, help="completions file of one scored run")
    freeze_parser.add_argument("--reference", type=Path, required=True, help="validated seed-0 rows with controls")
    freeze_parser.add_argument("--out", type=Path, required=True)
    freeze_parser.add_argument("--generator-commit", required=True)
    freeze_parser.add_argument("--run-commit", required=True, help="commit the evaluated run was built with")
    freeze_parser.add_argument(
        "--natural-slice",
        action="append",
        default=[],
        metavar="NAME=FILE",
        help="an extra, already gated natural slice",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add_run_parser(commands)
    report = commands.add_parser("report", help="render a leaderboard from result files")
    add_data_argument(report)
    report.add_argument("results", nargs="*", type=Path, help="reports written by `run`")
    report.add_argument("--entries", type=Path, help="JSON list of result files with their protocol notes")
    report.add_argument("--natural-slice", default=NATURAL_V1)
    report.add_argument("--format", choices=("md", "json"), default="md")
    report.add_argument("--out", type=Path, help="write the table here instead of stdout")
    verify = commands.add_parser("verify", help="check the release against its manifest")
    add_data_argument(verify)
    add_freeze_parser(commands)
    return parser


def run_report(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        release = dataset.load(args.data)
        entries = leaderboard.load_entries(args.entries) if args.entries else []
        entries += [leaderboard.entry_from_report(path) for path in args.results]
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if not entries:
        parser.error("give result files or --entries")
    render = leaderboard.render_json if args.format == "json" else leaderboard.render_markdown
    text = render(entries, release, args.natural_slice)
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)
    return 0


def run_verify(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        bench = dataset.load(args.data)
    except dataset.BenchmarkError as error:
        parser.error(str(error))
    counts = bench.manifest["own"]["counts"]
    natural = {name: len(rows) for name, rows in bench.natural.items()}
    sys.stdout.write(
        f"{dataset.NAME} {bench.manifest['version']} ok: {counts['mutated']} mutated + {counts['control']} control "
        f"own-eval rows over seeds {bench.seeds}, natural slices {natural}, manifest sha256 {bench.sha256}\n"
    )
    return 0


def run_freeze(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    extra = {}
    for item in args.natural_slice:
        name, _, path = item.partition("=")
        if not name or not path:
            parser.error("--natural-slice takes NAME=FILE")
        extra[name] = Path(path)
    try:
        freeze.freeze(
            items_dir=args.items_dir,
            seeds=args.seeds,
            scored_path=args.scored,
            reference_path=args.reference,
            out=args.out,
            generator_commit=args.generator_commit,
            run_commit=args.run_commit,
            extra_natural=extra,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return run_verify(argparse.Namespace(data=args.out), parser)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return runner.run(args, parser)
    handlers = {"report": run_report, "verify": run_verify, "freeze": run_freeze}
    return handlers[args.command](args, parser)
