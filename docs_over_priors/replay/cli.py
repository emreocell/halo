"""General-coding replay in the model's own style: build tested tasks, then keep the model's passing answers.

python -m docs_over_priors.replay items --out-dir DIR
(sample DIR/prompts.jsonl, then `data_pipeline score-input` and `modal/score_batch.py` on DIR/items.jsonl)
python -m docs_over_priors.replay rows --items DIR/items.jsonl --samples S --scores C --out REPLAY.jsonl
"""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docs_over_priors.data_pipeline.groups import ScoredGroup, join_groups, load_scores
from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.data_pipeline.records import load_items, load_samples
from docs_over_priors.data_pipeline.rejection_sft import select_passing
from docs_over_priors.data_pipeline.stage_inputs import prompt_rows
from docs_over_priors.eval import humaneval
from docs_over_priors.eval.contamination import CODE, PROSE
from docs_over_priors.harness.extraction import extract_code_block
from docs_over_priors.modal.replay_datasets import validate_replay_row
from docs_over_priors.replay import mbpp, overlap
from docs_over_priors.replay.tasks import (
    GENERAL,
    MBPP,
    ReplayTask,
    find_reference_problem,
    general_replay_tasks,
    item_record,
)

ITEMS_FILE = "items.jsonl"
PROMPTS_FILE = "prompts.jsonl"
TASKS_REPORT = "tasks_report.json"
NEAR_DUPLICATE = {PROSE: "near_duplicate_prose", CODE: "near_duplicate_code"}


def _held_out(args: argparse.Namespace) -> overlap.HeldOut:
    options = humaneval.Options(args.humaneval_data, args.cache_dir, humaneval.DEFAULT_MAX_NEW_TOKENS)
    return overlap.load_held_out(options)


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


def _mbpp_tasks(cache_dir: Path, dropped: Counter, per_split: dict) -> list[ReplayTask]:
    tasks = []
    for split in mbpp.SPLIT_SHA256:
        rows = mbpp.read_split(mbpp.fetch_split(split, cache_dir))
        per_split[split] = {"rows": len(rows)}
        for row in rows:
            try:
                tasks.append(mbpp.convert(row, split))
            except mbpp.Unconvertible as error:
                dropped[error.reason] += 1
    return tasks


def run_items(args: argparse.Namespace) -> None:
    held_out = _held_out(args)
    dropped = {GENERAL: Counter(), MBPP: Counter()}
    mbpp_splits: dict[str, dict] = {}
    general = general_replay_tasks()
    tasks = general + _mbpp_tasks(args.cache_dir, dropped[MBPP], mbpp_splits)
    totals = {GENERAL: len(general), MBPP: sum(split["rows"] for split in mbpp_splits.values())}

    near = {}
    for name, text in ((PROSE, lambda task: task.statement), (CODE, lambda task: task.reference_solution)):
        flagged, near[name] = overlap.find_near_duplicates({task.id: text(task) for task in tasks}, name, held_out)
        near[name]["flagged_ids"] = flagged
        for task in tasks:
            if task.id in flagged:
                dropped[task.source][NEAR_DUPLICATE[name]] += 1
        tasks = [task for task in tasks if task.id not in flagged]

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        problems = list(executor.map(find_reference_problem, tasks))
    for task, problem in zip(tasks, problems, strict=True):
        if problem is not None:
            dropped[task.source][problem] += 1
    kept = [task for task, problem in zip(tasks, problems, strict=True) if problem is None]

    records = [item_record(task) for task in kept]
    overlap.require_distinct_prompts(records, held_out)
    write_jsonl(args.out_dir / ITEMS_FILE, records)
    write_jsonl(args.out_dir / PROMPTS_FILE, prompt_rows(records))
    for split, counts in mbpp_splits.items():
        counts["kept"] = sum(task.source == MBPP and task.split == split for task in kept)
    report = {
        "sources": {
            source: {
                "candidates": totals[source],
                "kept": sum(task.source == source for task in kept),
                "dropped": dict(sorted(dropped[source].items())),
            }
            for source in (GENERAL, MBPP)
        },
        "mbpp": {
            "repository": mbpp.REPOSITORY,
            "revision": mbpp.REVISION,
            "config": "full",
            "splits": mbpp_splits,
            "sha256": mbpp.SPLIT_SHA256,
            "license": mbpp.LICENSE,
            "attribution": mbpp.ATTRIBUTION,
            "test_split_used": False,
        },
        "held_out": held_out.description,
        "near_duplicates": {"settings": overlap.describe_settings(), **near},
        "items": len(records),
    }
    _write_report(args.out_dir / TASKS_REPORT, report)
    sys.stdout.write(
        f"items={len(records)} "
        + " ".join(f"{s}={report['sources'][s]['kept']}/{report['sources'][s]['candidates']}" for s in (GENERAL, MBPP))
        + f" out={args.out_dir}\n"
    )


def _source_summary(groups: list[ScoredGroup], rows_by_item: Counter) -> dict:
    completions = sum(group.size for group in groups)
    passed = sum(group.passes for group in groups)
    return {
        "tasks": len(groups),
        "completions": completions,
        "passed": passed,
        "pass_rate": round(passed / completions, 4) if completions else 0.0,
        "tasks_with_a_pass": sum(group.passes > 0 for group in groups),
        "tasks_all_passed": sum(group.passes == group.size for group in groups),
        "statuses": dict(sorted(Counter(status for group in groups for status in group.statuses).items())),
        "rows": sum(rows_by_item[group.item["id"]] for group in groups),
    }


def run_rows(args: argparse.Namespace) -> None:
    if args.out.exists():
        raise ValueError(f"{args.out} exists; replay files are never overwritten, choose a new path")
    held_out = _held_out(args)
    items = load_items([args.items])
    overlap.require_distinct_prompts(items, held_out)
    groups = join_groups(items, load_samples(args.samples), load_scores(args.scores))

    candidates = [(group.item["id"], row) for group in groups for row in select_passing([group], args.max_per_task)]
    keyed = {f"{item_id}#{index}": row for index, (item_id, row) in enumerate(candidates)}
    answers = {key: extract_code_block(row["prompt"][-1]["content"]) or "" for key, row in keyed.items()}
    flagged, near = overlap.find_near_duplicates(answers, CODE, held_out)
    near["flagged_ids"] = flagged
    rows, rows_by_item = [], Counter()
    for key, (item_id, row) in zip(keyed, candidates, strict=True):
        validate_replay_row(row, key)
        if key not in flagged:
            rows.append(row)
            rows_by_item[item_id] += 1
    overlap.require_distinct_prompts(rows, held_out)
    write_jsonl(args.out, rows)

    by_source = {source: [group for group in groups if group.item["source"] == source] for source in (GENERAL, MBPP)}
    report = {
        "sources": {source: _source_summary(found, rows_by_item) for source, found in by_source.items()},
        "max_per_task": args.max_per_task,
        "candidate_rows": len(candidates),
        "rows": len(rows),
        "dropped_near_duplicate_answers": len(flagged),
        "held_out": held_out.description,
        "near_duplicates": {"settings": overlap.describe_settings(), CODE: near},
        "out": str(args.out),
    }
    _write_report(args.report, report)
    sys.stdout.write(
        f"rows={len(rows)} (dropped {len(flagged)} near-duplicate answers) "
        + " ".join(f"{s}: {report['sources'][s]['rows']} rows" for s in by_source)
        + f" out={args.out}\n"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.replay", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    items = commands.add_parser("items", help="general train tasks and MBPP, checked, as items and sampling prompts")
    items.add_argument("--out-dir", type=Path, required=True)
    items.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parallel sandbox runs")
    items.set_defaults(handler=run_items)
    rows = commands.add_parser("rows", help="the model's passing completions as replay SFT rows")
    rows.add_argument("--items", type=Path, required=True, help=f"the {ITEMS_FILE} written by `items`")
    rows.add_argument("--samples", type=Path, required=True, help="sampled completions (id, completions)")
    rows.add_argument("--scores", type=Path, required=True, help="output of modal/score_batch.py")
    rows.add_argument("--out", type=Path, required=True, help="replay JSONL to create")
    rows.add_argument("--report", type=Path, required=True)
    rows.add_argument("--max-per-task", type=int, default=2, help="distinct passing completions kept per task")
    rows.set_defaults(handler=run_rows)
    for command in (items, rows):
        command.add_argument(
            "--cache-dir",
            type=Path,
            default=Path(tempfile.gettempdir()) / "docs_over_priors_external",
            help="where the pinned MBPP and HumanEval files are kept",
        )
        command.add_argument("--humaneval-data", type=Path, default=None, help="local copy of HumanEval.jsonl.gz")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "max_per_task", 1) < 1:
        parser.error("--max-per-task must be at least 1")
    args.handler(args)
    return 0
