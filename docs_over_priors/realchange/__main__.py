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
import datetime
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.natural.changes import CHANGES
from docs_over_priors.natural.cua_overlap import function_paths as natural_function_paths
from docs_over_priors.realchange.assemble import assemble, pick_verified, write_outputs
from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.drafts import (
    LAST_VARIANT_ATTEMPT,
    REPAIR_ATTEMPT,
    VARIANT_ATTEMPT,
    Draft,
    draft_candidates,
)
from docs_over_priors.realchange.helper import (
    DEFAULT_HELPER,
    HELPERS,
    PROVIDER_KEYS,
    PROVIDERS,
    WORKERS,
    ask_helper,
    reopen_truncated,
)
from docs_over_priors.realchange.mine import extract_candidates
from docs_over_priors.realchange.overlap import arena_updates, load_natural_records, natural_paths
from docs_over_priors.realchange.pages import (
    SCOPE_PILOT,
    SCOPE_STDLIB,
    TRAIN_VERSIONS,
    VERSIONS,
    fetch_arguments,
    load_pages,
)
from docs_over_priors.realchange.reasons import Reason, fetch_all, fetch_discussion, find_reasons
from docs_over_priors.realchange.repair import repair_drafts
from docs_over_priors.realchange.report import render
from docs_over_priors.realchange.search import KEY_VARIABLE as SEARCH_KEY_VARIABLE
from docs_over_priors.realchange.search import search_refs
from docs_over_priors.realchange.spans import build_spans
from docs_over_priors.realchange.variants import variant_drafts
from docs_over_priors.realchange.verification import Verdict, build_jobs, judge_all, summarize

MAX_TOKENS = 12000
ATTEMPTS = tuple(range(1, LAST_VARIANT_ATTEMPT + 1))
DEFAULT_BUDGET = {"extract": 3.0, "draft": 5.0, "repair": 5.0, "variant": 5.0, "reasons": 3.0}


def _helper_key(provider: str) -> str:
    variable = PROVIDER_KEYS[provider]
    key = os.environ.get(variable, "")
    if not key:
        raise SystemExit(f"{variable} is not set; run this stage through the key wrapper")
    return key


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _print(value: object) -> None:
    sys.stdout.write(json.dumps(value, indent=2) + "\n")


def _asker(args: argparse.Namespace, journal: str, summaries: list[dict]) -> Callable[[list[dict]], dict[str, str]]:
    def ask(prompts: list[dict]) -> dict[str, str]:
        path = args.work / f"{journal}-{args.model.rsplit('/', 1)[-1]}.journal.jsonl"
        if args.retry_truncated and path.exists():
            sys.stdout.write(f"reopened {reopen_truncated(path)} truncated requests\n")
        replies, summary = ask_helper(
            prompts,
            path,
            model=args.model,
            budget=args.budget,
            key=_helper_key(args.provider),
            max_tokens=args.max_tokens,
            workers=args.workers,
            provider=args.provider,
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
    command = [sys.executable, "-m", "docs_over_priors.natural.fetch", *fetch_arguments(args.pages, args.scope)]
    return subprocess.run(command, check=False).returncode


def _already_covered(args: argparse.Namespace) -> tuple[set[str], set[tuple[str, str]]]:
    """The candidate ids of earlier runs and the (function, release) pairs of items already built, to skip."""
    ids = {row["id"] for path in args.exclude_candidates for row in read_jsonl(path)}
    pairs = {
        (row["function"], row["meta"]["python_version"]) for path in args.exclude_items for row in read_jsonl(path)
    }
    return ids, pairs


def run_extract(args: argparse.Namespace) -> int:
    pages = load_pages(args.pages, args.scope)
    spans = build_spans(pages)[: args.limit]
    args.work.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    versions = TRAIN_VERSIONS if args.scope == SCOPE_STDLIB else VERSIONS
    candidates, report = extract_candidates(spans, pages, _asker(args, "extract", summaries), versions)
    ids, pairs = _already_covered(args)
    covered = [c for c in candidates if c.id in ids or (c.api, c.version) in pairs]
    candidates = [c for c in candidates if c not in covered]
    report |= {"already_covered": len(covered), "candidates_after_dedupe": len(candidates)}
    report["by_version_after_dedupe"] = dict(sorted(Counter(c.version for c in candidates).items()))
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
    jobs = build_jobs(_drafts(args.work, args.attempt), _candidates(args.work))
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
    earlier_attempts = [
        attempt
        for attempt in range(VARIANT_ATTEMPT, args.attempt)
        if (args.work / f"verdicts-{attempt}.jsonl").exists()
    ]
    earlier: dict[str, list[Draft]] = {}
    for attempt in earlier_attempts:
        kept = {verdict.candidate for verdict in _verdicts(args.work, attempt) if verdict.kept}
        for draft in _drafts(args.work, attempt):
            if draft.candidate in kept:
                earlier.setdefault(draft.candidate, []).append(draft)
    summaries: list[dict] = []
    variants, outcomes = variant_drafts(
        _candidates(args.work),
        {key: draft for key, (draft, _) in chosen.items()},
        _asker(args, f"variant{args.attempt}", summaries),
        args.model,
        args.attempt,
        {key: tuple(found) for key, found in earlier.items()},
    )
    report = {"firsts": len(chosen), "outcomes": outcomes, "drafted": len(variants), "helper": summaries[0]}
    write_jsonl(args.work / f"drafts-{args.attempt}.jsonl", (draft.to_json() for draft in variants))
    _write_json(args.work / f"variant_report-{args.attempt}.json", report)
    _print(report)
    return 0


def _search_key() -> str:
    key = os.environ.get(SEARCH_KEY_VARIABLE, "")
    if not key:
        raise SystemExit(f"{SEARCH_KEY_VARIABLE} is not set; run this stage through the key wrapper")
    return key


def run_reasons(args: argparse.Namespace) -> int:
    """Quote why each verified change was made, from the issue its documentation cites (`gh` for the fetch)."""
    attempts = [attempt for attempt in (1, REPAIR_ATTEMPT) if (args.work / f"verdicts-{attempt}.jsonl").exists()]
    chosen, _ = pick_verified(
        {attempt: _drafts(args.work, attempt) for attempt in attempts},
        {attempt: _verdicts(args.work, attempt) for attempt in attempts},
    )
    candidates_by_id = _candidates(args.work)
    candidates = [candidates_by_id[key] for key in chosen]
    today = datetime.date.today()
    searched: dict[str, tuple[str, ...]] = {}
    if args.search:
        searched = search_refs([c for c in candidates if not c.refs], _search_key())
        _write_json(args.work / "search_refs.json", searched)
    discussions = fetch_all(candidates, lambda ref: fetch_discussion(ref, today), searched)
    write_jsonl(
        args.work / "discussions.jsonl",
        ({"candidate": key, **found.to_json()} for key, found_list in discussions.items() for found in found_list),
    )
    summaries: list[dict] = []
    reasons, outcomes = find_reasons(
        candidates, discussions, _asker(args, "reason", summaries), frozenset(c.id for c in candidates if not c.refs)
    )
    write_jsonl(args.work / "reasons.jsonl", (reason.to_json() for reason in reasons))
    report = {"changes": len(candidates), "outcomes": outcomes, "helper": summaries[0]}
    _write_json(args.work / "reasons_report.json", report)
    _print(report)
    return 0


def _natural_records() -> list[dict]:
    """The natural slice's changes as they are on this branch, in the form `recheck` reads."""
    return [
        {
            "key": key,
            "module": change.module,
            "paths": list(natural_function_paths(change)),
            "text": "\n".join([change.quote, *change.signatures]),
        }
        for key, change in CHANGES.items()
    ]


def run_assemble(args: argparse.Namespace) -> int:
    attempts = [attempt for attempt in ATTEMPTS if (args.work / f"verdicts-{attempt}.jsonl").exists()]
    arena = arena_updates(read_jsonl(args.arena))
    natural = _natural_records() if args.natural is None else natural_paths(load_natural_records(args.natural))
    reasons = (
        {row["candidate"]: Reason(**row) for row in read_jsonl(args.work / "reasons.jsonl")}
        if (args.work / "reasons.jsonl").exists()
        else {}
    )
    if args.reason_review is not None:
        rejected = json.loads(args.reason_review.read_text(encoding="utf-8"))
        if not isinstance(rejected, dict) or rejected.keys() - reasons.keys():
            raise ValueError("the reason review must be an object keyed by candidate ids in reasons.jsonl")
        reasons = {key: reason for key, reason in reasons.items() if key not in rejected}
    result = assemble(
        _candidates(args.work),
        {attempt: _drafts(args.work, attempt) for attempt in attempts},
        {attempt: _verdicts(args.work, attempt) for attempt in attempts},
        arena,
        natural,
        reasons,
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
    fetch.add_argument("--scope", choices=(SCOPE_PILOT, SCOPE_STDLIB), default=SCOPE_PILOT)
    for name, text in (
        ("extract", "spans -> gated candidates"),
        ("reasons", "verified changes -> quoted reasons from the cited issue"),
        ("draft", "candidates -> statically valid drafts"),
        ("repair", "failed first drafts -> second attempts"),
        ("variant", "verified changes -> a second, different task each"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--work", type=Path, required=True)
        command.add_argument("--model", choices=sorted(HELPERS), default=DEFAULT_HELPER)
        command.add_argument("--provider", choices=sorted(PROVIDERS), default="baseten")
        command.add_argument("--workers", type=int, default=WORKERS, help="concurrent helper requests")
        command.add_argument("--retry-truncated", action="store_true", help="send replies cut off at the limit again")
        command.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="completion limit, reasoning included")
        command.add_argument("--budget", type=float, default=DEFAULT_BUDGET[name], help="USD cap for this stage")
        if name == "variant":
            command.add_argument(
                "--attempt",
                type=int,
                choices=range(VARIANT_ATTEMPT, LAST_VARIANT_ATTEMPT + 1),
                default=VARIANT_ATTEMPT,
            )
        if name == "reasons":
            command.add_argument(
                "--search", action="store_true", help="search the web for the issue of a change with no reference"
            )
        if name == "extract":
            command.add_argument("--pages", type=Path, required=True, help="directory written by natural.fetch")
            command.add_argument("--limit", type=int, default=None, help="only the first N spans")
            command.add_argument("--scope", choices=(SCOPE_PILOT, SCOPE_STDLIB), default=SCOPE_PILOT)
            command.add_argument(
                "--exclude-candidates",
                type=Path,
                nargs="*",
                default=[],
                help="candidates.jsonl files whose ids are skipped",
            )
            command.add_argument(
                "--exclude-items",
                type=Path,
                nargs="*",
                default=[],
                help="items.jsonl files whose functions are skipped",
            )
    for name in ("prepare", "judge"):
        command = commands.add_parser(
            name, help="drafts -> container jobs" if name == "prepare" else "runs -> verdicts"
        )
        command.add_argument("--work", type=Path, required=True)
        command.add_argument("--attempt", type=int, choices=ATTEMPTS, required=True)
    assemble_command = commands.add_parser("assemble", help="verdicts -> overlap-free items")
    assemble_command.add_argument("--work", type=Path, required=True)
    assemble_command.add_argument("--arena", type=Path, required=True, help="cached CodeUpdateArena JSONL")
    assemble_command.add_argument(
        "--natural",
        type=Path,
        default=None,
        help="JSON list of the natural slice's changes (default: the slice on this branch, checked by name and text)",
    )
    assemble_command.add_argument(
        "--reason-review", type=Path, help="JSON object keyed by the ids of rejected CPython discussion quotes"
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
        "reasons": run_reasons,
        "assemble": run_assemble,
        "report": run_report,
    }
    return stages[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
