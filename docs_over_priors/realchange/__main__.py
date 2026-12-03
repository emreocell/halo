"""Run one stage of the real-change pilot; every stage reads and writes files under `--work`.

    python -m docs_over_priors.realchange fetch --pages DIR            (Firecrawl, needs FIRECRAWL_API_KEY)
    python -m docs_over_priors.realchange extract --pages DIR --work DIR [--limit N] [--budget USD]
    python -m docs_over_priors.realchange draft --work DIR [--budget USD]
    python -m docs_over_priors.realchange prepare --work DIR --attempt N
    modal run docs_over_priors/realchange/modal_verify.py --jobs DIR/jobs-N.json --out DIR/runs-N.json
    python -m docs_over_priors.realchange judge --work DIR --attempt N
    python -m docs_over_priors.realchange repair --work DIR [--budget USD]
    python -m docs_over_priors.realchange variant --work DIR [--budget USD]    (then prepare/modal/judge --attempt 3)
    python -m docs_over_priors.realchange assemble --work DIR --arena FILE --natural FILE --out DIR
    python -m docs_over_priors.realchange report --work DIR --pages DIR --out DIR [--contamination FILE]

Stages that call the helper read `BASETEN_API_KEY` from the environment (start them through the key wrapper).
"""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.realchange.assemble import assemble, pick_verified, write_outputs
from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.drafts import REPAIR_ATTEMPT, VARIANT_ATTEMPT, Draft, draft_candidates
from docs_over_priors.realchange.helper import DEFAULT_HELPER, HELPERS, KEY_VARIABLE, ask_helper
from docs_over_priors.realchange.mine import extract_candidates
from docs_over_priors.realchange.overlap import arena_updates, load_natural_records, natural_paths
from docs_over_priors.realchange.pages import fetch_arguments, load_pages
from docs_over_priors.realchange.repair import repair_drafts
from docs_over_priors.realchange.report import render
from docs_over_priors.realchange.spans import build_spans
from docs_over_priors.realchange.variants import variant_drafts
from docs_over_priors.realchange.verification import Verdict, build_jobs, judge_all, summarize

MAX_TOKENS = 12000
DEFAULT_BUDGET = {"extract": 3.0, "draft": 5.0, "repair": 5.0, "variant": 5.0}


def _helper_key() -> str:
    key = os.environ.get(KEY_VARIABLE, "")
    if not key:
        raise SystemExit(f"{KEY_VARIABLE} is not set; run this stage through the key wrapper")
    return key


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _print(value: object) -> None:
    sys.stdout.write(json.dumps(value, indent=2) + "\n")


def _asker(args: argparse.Namespace, journal: str, summaries: list[dict]) -> Callable[[list[dict]], dict[str, str]]:
    def ask(prompts: list[dict]) -> dict[str, str]:
        replies, summary = ask_helper(
            prompts,
            args.work / f"{journal}-{args.model.rsplit('/', 1)[-1]}.journal.jsonl",
            model=args.model,
            budget=args.budget,
            key=_helper_key(),
            max_tokens=MAX_TOKENS,
        )
        summaries.append(summary)
        return replies

    return ask


def _candidates(work: Path) -> dict[str, Candidate]:
    return {row["id"]: Candidate.from_json(row) for row in read_jsonl(work / "candidates.jsonl")}


def _drafts(work: Path, attempt: int) -> list[Draft]:
    return [Draft.from_json(row) for row in read_jsonl(work / f"drafts-{attempt}.jsonl")]


def _verdicts(work: Path, attempt: int) -> list[Verdict]:
    return [Verdict(**row) for row in read_jsonl(work / f"verdicts-{attempt}.jsonl")]


def run_fetch(args: argparse.Namespace) -> int:
    """Run `natural.fetch` (the one module that reaches the network) in its own process, with this environment."""
    command = [sys.executable, "-m", "docs_over_priors.natural.fetch", *fetch_arguments(args.pages)]
    return subprocess.run(command, check=False).returncode


def run_extract(args: argparse.Namespace) -> int:
    pages = load_pages(args.pages)
    spans = build_spans(pages)[: args.limit]
    args.work.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    candidates, report = extract_candidates(spans, pages, _asker(args, "extract", summaries))
    report["helper"] = summaries[0]
    write_jsonl(args.work / "candidates.jsonl", (candidate.to_json() for candidate in candidates))
    _write_json(args.work / "extract_report.json", report)
    _print(report)
    return 0


def run_draft(args: argparse.Namespace) -> int:
    candidates = list(_candidates(args.work).values())
    summaries: list[dict] = []
    drafts, outcomes = draft_candidates(candidates, _asker(args, "draft", summaries), args.model)
    report = {"candidates": len(candidates), "outcomes": outcomes, "drafted": len(drafts), "helper": summaries[0]}
    write_jsonl(args.work / "drafts-1.jsonl", (draft.to_json() for draft in drafts))
    _write_json(args.work / "draft_report.json", report)
    _print(report)
    return 0


def run_prepare(args: argparse.Namespace) -> int:
    jobs = build_jobs(_drafts(args.work, args.attempt))
    (args.work / f"jobs-{args.attempt}.json").write_text(json.dumps(jobs), encoding="utf-8", newline="\n")
    sys.stdout.write(f"{len(jobs)} jobs written\n")
    return 0


def run_judge(args: argparse.Namespace) -> int:
    candidates = _candidates(args.work)
    results = json.loads((args.work / f"runs-{args.attempt}.json").read_text(encoding="utf-8"))
    verdicts = judge_all(_drafts(args.work, args.attempt), candidates, results)
    write_jsonl(args.work / f"verdicts-{args.attempt}.jsonl", (verdict.to_json() for verdict in verdicts))
    report = {
        **summarize(verdicts, candidates),
        "pythons": {version: result["python"] for version, result in results.items()},
        "container_seconds": {version: result["seconds"] for version, result in results.items()},
    }
    _write_json(args.work / f"verify_report-{args.attempt}.json", report)
    _print(report)
    return 0


def run_repair(args: argparse.Namespace) -> int:
    summaries: list[dict] = []
    repaired, outcomes = repair_drafts(
        _candidates(args.work),
        _drafts(args.work, 1),
        _verdicts(args.work, 1),
        _asker(args, "repair", summaries),
        args.model,
    )
    report = {"outcomes": outcomes, "drafted": len(repaired), "helper": summaries[0]}
    write_jsonl(args.work / f"drafts-{REPAIR_ATTEMPT}.jsonl", (draft.to_json() for draft in repaired))
    _write_json(args.work / "repair_report.json", report)
    _print(report)
    return 0


def run_variant(args: argparse.Namespace) -> int:
    attempts = [attempt for attempt in (1, REPAIR_ATTEMPT) if (args.work / f"verdicts-{attempt}.jsonl").exists()]
    chosen, _ = pick_verified(
        {attempt: _drafts(args.work, attempt) for attempt in attempts},
        {attempt: _verdicts(args.work, attempt) for attempt in attempts},
    )
    summaries: list[dict] = []
    variants, outcomes = variant_drafts(
        _candidates(args.work),
        {key: draft for key, (draft, _) in chosen.items()},
        _asker(args, "variant", summaries),
        args.model,
    )
    report = {"firsts": len(chosen), "outcomes": outcomes, "drafted": len(variants), "helper": summaries[0]}
    write_jsonl(args.work / f"drafts-{VARIANT_ATTEMPT}.jsonl", (draft.to_json() for draft in variants))
    _write_json(args.work / "variant_report.json", report)
    _print(report)
    return 0


def run_assemble(args: argparse.Namespace) -> int:
    attempts = [
        attempt
        for attempt in (1, REPAIR_ATTEMPT, VARIANT_ATTEMPT)
        if (args.work / f"verdicts-{attempt}.jsonl").exists()
    ]
    arena = arena_updates(read_jsonl(args.arena))
    natural = natural_paths(load_natural_records(args.natural))
    result = assemble(
        _candidates(args.work),
        {attempt: _drafts(args.work, attempt) for attempt in attempts},
        {attempt: _verdicts(args.work, attempt) for attempt in attempts},
        arena,
        natural,
    )
    write_outputs(result, args.out)
    _print(result.stages)
    return 0


def run_report(args: argparse.Namespace) -> int:
    contamination = json.loads(args.contamination.read_text(encoding="utf-8")) if args.contamination else None
    text = render(args.work, args.pages, args.out, contamination)
    (args.out / "report.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(f"wrote {args.out / 'report.md'}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.realchange", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download the source pages with Firecrawl")
    fetch.add_argument("--pages", type=Path, required=True, help="directory for the markdown and its fetch record")
    for name, text in (
        ("extract", "spans -> gated candidates"),
        ("draft", "candidates -> statically valid drafts"),
        ("repair", "failed first drafts -> second attempts"),
        ("variant", "verified changes -> a second, different task each"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--work", type=Path, required=True)
        command.add_argument("--model", choices=sorted(HELPERS), default=DEFAULT_HELPER)
        command.add_argument("--budget", type=float, default=DEFAULT_BUDGET[name], help="USD cap for this stage")
        if name == "extract":
            command.add_argument("--pages", type=Path, required=True, help="directory written by natural.fetch")
            command.add_argument("--limit", type=int, default=None, help="only the first N spans")
    for name in ("prepare", "judge"):
        command = commands.add_parser(
            name, help="drafts -> container jobs" if name == "prepare" else "runs -> verdicts"
        )
        command.add_argument("--work", type=Path, required=True)
        command.add_argument("--attempt", type=int, choices=(1, REPAIR_ATTEMPT, VARIANT_ATTEMPT), required=True)
    assemble_command = commands.add_parser("assemble", help="verdicts -> overlap-free items")
    assemble_command.add_argument("--work", type=Path, required=True)
    assemble_command.add_argument("--arena", type=Path, required=True, help="cached CodeUpdateArena JSONL")
    assemble_command.add_argument(
        "--natural", type=Path, required=True, help="JSON list of the natural slice's changes"
    )
    assemble_command.add_argument("--out", type=Path, required=True)
    report = commands.add_parser("report", help="artifacts -> report.md")
    report.add_argument("--work", type=Path, required=True)
    report.add_argument("--pages", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--contamination", type=Path, default=None, help="report of eval.contamination")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stages = {
        "fetch": run_fetch,
        "extract": run_extract,
        "draft": run_draft,
        "prepare": run_prepare,
        "judge": run_judge,
        "repair": run_repair,
        "variant": run_variant,
        "assemble": run_assemble,
        "report": run_report,
    }
    return stages[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
