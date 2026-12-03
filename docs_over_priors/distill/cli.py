"""Command line: hard prompts, teacher queries, probe report and the verified teacher rows.

Teacher run files live in one directory as `<slug>.journal.jsonl`, `<slug>.answers.jsonl` (for `data_pipeline
score-input`) and `<slug>.scores.jsonl` (from `modal/score_batch.py`), where the slug is the model id with `/` as `__`.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from docs_over_priors.data_pipeline.groups import join_groups, load_scores
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.data_pipeline.records import load_items, load_samples
from docs_over_priors.data_pipeline.sft_rows import build_sft_row
from docs_over_priors.distill import rationale, selection
from docs_over_priors.distill.teachers import TEACHERS, WORKERS, latest_requests, query_teacher, write_answers

PREFERRED_TEACHER = "mistral-large-4-0"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 16000
HARD_REPORT = "hard_report.json"


def slug(model: str) -> str:
    return model.replace("/", "__")


def run_file(directory: Path, model: str, kind: str) -> Path:
    return directory / f"{slug(model)}.{kind}.jsonl"


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_hard(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    groups = join_groups(items, load_samples(args.samples), load_scores(args.scores))
    hard = selection.hard_ids(groups)
    probe = selection.probe_ids(hard, args.probe_count, args.seed)
    prompts = {row["id"]: row for row in read_jsonl(args.prompts)}
    for name, ids in (("hard", hard), ("probe", probe)):
        chosen = set(ids)
        write_jsonl(args.out_dir / f"{name}_items.jsonl", (item for item in items if item["id"] in chosen))
        write_jsonl(args.out_dir / f"{name}_prompts.jsonl", ({"id": i, "prompt": prompts[i]["prompt"]} for i in ids))
    median = selection.passing_median_length(groups)
    report = {
        "prompts": len(groups),
        "hard": len(hard),
        "probe": probe,
        "seed": args.seed,
        "student_median_passing_chars": median,
        "max_chars": selection.LENGTH_FACTOR * median,
        "student_format_ok_passing": sum(
            selection.student_format_ok(text)
            for g in groups
            for text, ok in zip(g.completions, g.passed, strict=False)
            if ok
        ),
        "student_passing": sum(g.passes for g in groups),
    }
    write_json(args.out_dir / HARD_REPORT, report)
    sys.stdout.write(json.dumps({k: v for k, v in report.items() if k != "probe"}) + "\n")


def run_query(args: argparse.Namespace) -> None:
    teacher = TEACHERS[args.teacher]
    key = os.environ.get(teacher.key_env)
    if not key:
        raise SystemExit(f"{teacher.key_env} is not set; start through the key runner")
    prompts = read_jsonl(args.prompts)
    journal = run_file(args.out_dir, teacher.model, "journal")
    summary = query_teacher(
        teacher,
        prompts,
        journal,
        samples=args.samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        budget=args.budget,
        key=key,
    )
    write_answers(journal, prompts, args.samples, run_file(args.out_dir, teacher.model, "answers"))
    write_json(args.out_dir / f"{slug(teacher.model)}.report.json", summary)
    sys.stdout.write(json.dumps(summary) + "\n")


def score_teachers(args: argparse.Namespace) -> dict[str, list[selection.Answer]]:
    items = load_items([args.items])
    max_chars = json.loads((args.dir / HARD_REPORT).read_text(encoding="utf-8"))["max_chars"]
    judged = {}
    for model in args.teacher:
        groups = join_groups(
            items,
            load_samples(run_file(args.dir, model, "answers")),
            load_scores(run_file(args.dir, model, "scores")),
        )
        judged[model] = selection.judge_answers(model, groups, max_chars)
    return judged


def run_probe_report(args: argparse.Namespace) -> None:
    judged = score_teachers(args)
    prompts = selection.coverage(judged)
    report = {}
    for model, entry in prompts.items():
        journal = list(latest_requests(run_file(args.dir, model, "journal")).values())
        report[model] = {
            **{k: v for k, v in entry.items() if k != "prompts"},
            "prompts_covered": len(entry["prompts"]),
            "cost_usd": round(sum(row["cost"] for row in journal), 6),
            "requests": len(journal),
            "errors": sum(1 for row in journal if row["error"]),
            "completion_tokens": sum(row.get("completion_tokens", 0) for row in journal),
        }
    best = selection.best_unions(prompts)
    chosen = selection.choose_teachers(prompts, PREFERRED_TEACHER)
    result = {"teachers": report, "best_unions": best, "chosen": chosen, "preferred": PREFERRED_TEACHER}
    write_json(args.dir / "probe_report.json", result)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


def run_select(args: argparse.Namespace) -> None:
    judged = score_teachers(args)
    kept = selection.keep_answers(judged)
    items = {item["id"]: item for item in load_items([args.items])}
    base = read_jsonl(args.base_sft)
    rows = [build_sft_row(items[answer.item_id]["prompt"], answer.text) for answer in kept]
    write_jsonl(args.out_dir / "teacher_sft.jsonl", rows)
    write_jsonl(args.out_dir / "pipeline" / "rft_sft.jsonl", [*base, *rows])
    write_jsonl(
        args.out_dir / "teacher_rows.jsonl",
        (
            {
                "row": len(base) + number,
                "id": a.item_id,
                "teacher": a.teacher,
                "sample": a.sample,
                "chars": len(a.text),
            }
            for number, a in enumerate(kept)
        ),
    )
    report = selection.coverage(judged)
    summary = {
        "base_rows": len(base),
        "teacher_rows": len(kept),
        "kept_per_teacher": dict(Counter(a.teacher for a in kept)),
        "prompts_with_teacher_row": len({a.item_id for a in kept}),
        "per_teacher": {m: {k: v for k, v in e.items() if k != "prompts"} for m, e in report.items()},
        "answers_scored": {m: len(a) for m, a in judged.items()},
        "passed_unguarded": sum(e["passed_unguarded"] for e in report.values()),
        "dropped_format": sum(e["dropped_format"] for e in report.values()),
        "dropped_too_long": sum(e["dropped_too_long"] for e in report.values()),
    }
    write_json(args.out_dir / "select_report.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


ANNOTATIONS = "annotations.json"
ROW_MAP = "row_map.json"


def run_rationale_annotate(args: argparse.Namespace) -> None:
    key = os.environ.get(TEACHERS[rationale.ANNOTATOR].key_env)
    if not key:
        raise SystemExit(f"{TEACHERS[rationale.ANNOTATOR].key_env} is not set; start through the key runner")
    rows = read_jsonl(args.dataset)
    numbers = rationale.task_row_numbers(rows, read_jsonl(args.replay))
    comments, summary = rationale.annotate(
        rows, numbers, args.out_dir / "rationale.journal.jsonl", budget=args.budget, key=key, workers=args.workers
    )
    write_json(args.out_dir / ANNOTATIONS, {str(number): comment for number, comment in sorted(comments.items())})
    write_json(args.out_dir / "annotate_report.json", {"rows": len(rows), **summary})
    sys.stdout.write(json.dumps({"rows": len(rows), **summary}) + "\n")


def run_rationale_stage(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.dataset)
    comments = {
        int(number): text for number, text in json.loads((args.out_dir / ANNOTATIONS).read_text("utf-8")).items()
    }
    numbers = sorted(comments)
    scoring, where = rationale.scoring_input(rationale.apply_comments(rows, comments), numbers, load_items(args.items))
    write_jsonl(args.out_dir / "annotated_rft_sft.jsonl", rationale.apply_comments(rows, comments))
    write_jsonl(args.out_dir / "score_input.jsonl", scoring)
    write_json(args.out_dir / ROW_MAP, {str(number): found for number, found in where.items()})
    sys.stdout.write(f"rows={len(rows)} commented={len(numbers)} scoring_items={len(scoring)}\n")


def run_rationale_finalize(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.out_dir / "annotated_rft_sft.jsonl")
    where = {int(number): found for number, found in json.loads((args.out_dir / ROW_MAP).read_text("utf-8")).items()}
    kept, dropped = rationale.drop_unverified(rows, where, args.scores)
    write_jsonl(args.target, kept)
    report = {
        "rows_in": len(rows),
        "reverified": len(where),
        "dropped": len(dropped),
        "dropped_rows": dropped,
        "rows_out": len(kept),
    }
    write_json(args.out_dir / "finalize_report.json", report)
    sys.stdout.write(json.dumps(report) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.distill", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    hard = commands.add_parser("hard", help="find prompts with no passing student sample and draw the probe subset")
    hard.add_argument("--items", type=Path, nargs="+", required=True)
    hard.add_argument("--prompts", type=Path, required=True, help="the prompts the student saw")
    hard.add_argument("--samples", type=Path, required=True)
    hard.add_argument("--scores", type=Path, required=True)
    hard.add_argument("--out-dir", type=Path, required=True)
    hard.add_argument("--probe-count", type=int, default=40)
    hard.add_argument("--seed", type=int, default=0)
    hard.set_defaults(handler=run_hard)

    query = commands.add_parser("query", help="sample one teacher on a prompt file, journaled and spend-capped")
    query.add_argument("--teacher", choices=sorted(TEACHERS), required=True)
    query.add_argument("--prompts", type=Path, required=True)
    query.add_argument("--out-dir", type=Path, required=True)
    query.add_argument("--samples", type=int, required=True)
    query.add_argument("--budget", type=float, required=True, help="USD cap for this teacher, journal included")
    query.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    query.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    query.set_defaults(handler=run_query)

    for name, handler, helptext in (
        ("probe-report", run_probe_report, "verified passes, cost and union coverage per teacher"),
        ("select", run_select, "keep verified, style-guarded teacher answers and append them to the RFT rows"),
    ):
        command = commands.add_parser(name, help=helptext)
        command.add_argument("--items", type=Path, required=True, help="items the answers belong to")
        command.add_argument("--dir", type=Path, required=True, help="directory with the hard report and run files")
        command.add_argument("--teacher", choices=sorted(TEACHERS), nargs="+", required=True)
        command.set_defaults(handler=handler)
        if name == "select":
            command.add_argument("--base-sft", type=Path, required=True, help="RFT rows the teacher rows join")
            command.add_argument("--out-dir", type=Path, required=True)

    annotate = commands.add_parser(
        "rationale-annotate", help="ask mistral-large-4-0 for a rationale comment per answer"
    )
    annotate.add_argument("--dataset", type=Path, required=True, help="the SFT rows to annotate")
    annotate.add_argument("--replay", type=Path, required=True, help="replay rows, which stay unchanged")
    annotate.add_argument("--out-dir", type=Path, required=True)
    annotate.add_argument("--budget", type=float, required=True, help="USD cap, journal included")
    annotate.add_argument("--workers", type=int, default=WORKERS)
    annotate.set_defaults(handler=run_rationale_annotate)

    stage = commands.add_parser("rationale-stage", help="insert the comments and write the Modal scoring input")
    stage.add_argument("--dataset", type=Path, required=True)
    stage.add_argument("--items", type=Path, nargs="+", required=True, help="items the answers belong to")
    stage.add_argument("--out-dir", type=Path, required=True)
    stage.set_defaults(handler=run_rationale_stage)

    finalize = commands.add_parser("rationale-finalize", help="drop commented rows that failed re-verification")
    finalize.add_argument("--out-dir", type=Path, required=True)
    finalize.add_argument("--scores", type=Path, required=True, help="output of modal/score_batch.py")
    finalize.add_argument("--target", type=Path, required=True, help="the dataset file to write")
    finalize.set_defaults(handler=run_rationale_finalize)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "query" and args.samples < 1:
        raise SystemExit("--samples must be at least 1")
    args.handler(args)
    return 0
