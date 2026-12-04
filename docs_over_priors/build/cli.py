"""Command line entry point: write a JSONL split and print per-family rejection rates and per-library counts."""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

from docs_over_priors.build.generation import PRESENTATION_CHOICES, FamilyStats, generate_dataset
from docs_over_priors.build.splits import POOL_CHOICES, POOL_NAMES, SPLITS, STDLIB, pool_argument
from docs_over_priors.catalog import LEVELS
from docs_over_priors.catalog.in_place import MODULE
from docs_over_priors.catalog.item_options import DOC_STYLE_CHOICES, MAX_DISTRACTOR_CHANGES, ItemOptions
from docs_over_priors.data_pipeline.function_paths import load_paths
from docs_over_priors.data_pipeline.jsonl import write_jsonl as write_jsonl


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
    parser.add_argument(
        "--presentation",
        choices=PRESENTATION_CHOICES,
        default=MODULE,
        help="document the fictional lib_api (module), update the real standard library in place (in_place), "
        "or draw one of the two per attempt with equal odds (mixed)",
    )
    parser.add_argument(
        "--pools",
        type=pool_argument,
        default=STDLIB,
        help=f"base functions to draw from: one of {', '.join(POOL_CHOICES)} (`all` is the standard library and "
        f"numpy), or a comma list of {', '.join(POOL_NAMES)} such as `stdlib,numpy,pandas`",
    )
    parser.add_argument(
        "--distractors",
        type=int,
        choices=range(MAX_DISTRACTOR_CHANGES + 1),
        default=0,
        metavar="K",
        help="document K other implemented changes the task does not exercise (0 to 3; module presentation)",
    )
    parser.add_argument(
        "--doc-style",
        choices=DOC_STYLE_CHOICES,
        default="",
        help="render the documentation as versioned release notes above the reference (module presentation)",
    )
    parser.add_argument(
        "--multi-step",
        action="store_true",
        help="wrap the documented call in ordinary steps: a loop over requests and/or a small computation",
    )
    parser.add_argument(
        "--exclude-function-paths",
        type=Path,
        default=None,
        help="JSON list of function paths (data_pipeline cua-paths): reject every in-place attempt whose plan calls one",
    )
    args = parser.parse_args(argv)
    if args.n < 0 or args.workers < 1:
        parser.error("--n must be non-negative and --workers at least 1")
    args.options = ItemOptions(args.distractors, args.doc_style, args.multi_step)
    if args.presentation != MODULE and not args.options.is_default:
        parser.error("--distractors, --doc-style and --multi-step need --presentation module")
    return args


def format_report(stats: dict[str, FamilyStats], difficulty: int = 1, by_function: bool = False) -> str:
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
    attempts = sum((family_stats.library_attempts for family_stats in stats.values()), Counter())
    accepted = sum((family_stats.library_accepted for family_stats in stats.values()), Counter())
    lines.append(f"{'level':>5} {'library':<18}{'attempts':>9}{'accepted':>9}")
    lines.extend(
        f"{difficulty:>5} {library:<18}{attempts[library]:>9}{accepted[library]:>9}" for library in sorted(attempts)
    )
    if by_function:
        function_attempts = sum((family_stats.function_attempts for family_stats in stats.values()), Counter())
        function_accepted = sum((family_stats.function_accepted for family_stats in stats.values()), Counter())
        lines.append(f"{'level':>5} {'function':<18}{'attempts':>9}{'accepted':>9}")
        lines.extend(
            f"{difficulty:>5} {function:<18}{function_attempts[function]:>9}{function_accepted[function]:>9}"
            for function in sorted(function_attempts)
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows, stats = generate_dataset(
        args.split,
        args.n,
        args.seed,
        args.workers,
        args.difficulty,
        args.controls,
        args.presentation,
        args.pools,
        args.options,
        load_paths(args.exclude_function_paths) if args.exclude_function_paths is not None else frozenset(),
    )
    write_jsonl(args.out, rows)
    controls = sum(row["control"] for row in rows)
    pools = "" if args.pools == STDLIB else f" pools={args.pools}"
    features = "" if args.options.is_default else f" features={args.options.id_suffix().lstrip('-')}"
    sys.stdout.write(
        f"split={args.split} items={len(rows) - controls} controls={controls} seed={args.seed} "
        f"difficulty={args.difficulty} presentation={args.presentation}{pools}{features} out={args.out}\n"
        f"{format_report(stats, args.difficulty, args.pools != STDLIB)}\n"
    )
    return 0
