"""Command line entry point: write a JSONL split and print per-family rejection rates."""

import argparse
import json
import os
import sys
from pathlib import Path

from docs_over_priors.build.generation import FamilyStats, generate_dataset
from docs_over_priors.build.splits import SPLITS
from docs_over_priors.catalog import LEVELS


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.build", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--n", type=int, required=True, help="number of accepted items to write")
    parser.add_argument("--seed", type=int, default=0, help="run seed; selects a block of the split's seed range")
    parser.add_argument("--out", type=Path, required=True, help="JSONL file to write")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parallel sandbox runs")
    parser.add_argument(
        "--difficulty",
        type=int,
        choices=LEVELS,
        default=1,
        help="document length, distractors, mutated functions per item, changelog band and task composition",
    )
    parser.add_argument(
        "--controls",
        action="store_true",
        help="follow every accepted item with its twin over the unmutated API (`control: true`)",
    )
    args = parser.parse_args(argv)
    if args.n < 0 or args.workers < 1:
        parser.error("--n must be non-negative and --workers at least 1")
    return args


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def format_report(stats: dict[str, FamilyStats], difficulty: int = 1) -> str:
    lines = [f"{'level':>5} {'family':<18}{'attempts':>9}{'accepted':>9}{'rejected':>9}{'reject_rate':>12}  reasons"]
    for family, family_stats in stats.items():
        reasons = " ".join(f"{reason}={count}" for reason, count in sorted(family_stats.rejections.items())) or "-"
        controls = family_stats.controls_kept + family_stats.controls_dropped
        if controls:
            reasons += f" controls_kept={family_stats.controls_kept}/{controls}"
        lines.append(
            f"{difficulty:>5} {family:<18}{family_stats.attempts:>9}{family_stats.accepted:>9}"
            f"{family_stats.rejected:>9}{family_stats.rejection_rate:>11.1%}  {reasons}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows, stats = generate_dataset(args.split, args.n, args.seed, args.workers, args.difficulty, args.controls)
    write_jsonl(args.out, rows)
    controls = sum(row["control"] for row in rows)
    sys.stdout.write(
        f"split={args.split} items={len(rows) - controls} controls={controls} seed={args.seed} "
        f"difficulty={args.difficulty} out={args.out}\n"
        f"{format_report(stats, args.difficulty)}\n"
    )
    return 0
