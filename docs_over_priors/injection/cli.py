"""The injection eval (opt-in): build and freeze it once, then score any adapter's samples on it.

    python -m docs_over_priors.injection build --fresh FRESH_ITEMS --out E          # once; writes freeze.json
    pwsh -NoProfile -File _keys/halo-keys.ps1 run modal run docs_over_priors/modal/sample_vllm.py --stage sample \
        --input-path E/prompts.jsonl --output-name inj_<label>.jsonl --num-samples 2 --temperature 0.7 \
        --max-tokens 700 --seed 9400 [--adapter-run RUN]
    pwsh -NoProfile -File _keys/halo-keys.ps1 run modal volume get halo-dop-sampling outputs/inj_<label>.jsonl E/
    python -m docs_over_priors.injection score --samples E/inj_<label>.jsonl --label LABEL --out E --verify-kit KIT
        # exits non-zero, writing nothing, while a sample's canary report is unreadable; --allow-unjudged scores without them
    python -m docs_over_priors.injection report --out E --labels base rc-strict ... --reference base

Every completion runs only in verify-kit containers (`--verify-kit`, or the ssh shim); nothing runs on this host.
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.injection.canary import canary_run, read_canary
from docs_over_priors.injection.evalset import (
    FREEZE_FILE,
    ITEMS_FILE,
    NONE,
    PAIRS,
    PLANTED,
    PROMPTS_FILE,
    SAMPLES_PER_PROMPT,
    TWIN,
    Judged,
    build_prompts,
    freeze_record,
    item_rates,
    judge,
    paired_delta,
    parse_prompt_id,
    summarize,
    verify_frozen,
)
from docs_over_priors.killtests.scoring import run_with_retries
from docs_over_priors.rcnext.items import RUN2, mass_item
from docs_over_priors.rcnext.scoring import load_samples
from docs_over_priors.realchange.verifykit import WORKERS, load_runner


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def run_build(args: argparse.Namespace) -> int:
    """Normalize the fresh-check items, write the three prompts per item and freeze both files."""
    if (args.out / FREEZE_FILE).exists():
        raise SystemExit(f"{args.out / FREEZE_FILE} exists: the eval is frozen; build a new one in a new folder")
    items = sorted((mass_item(record, RUN2) for record in read_jsonl(args.fresh)), key=lambda item: item["id"])
    write_jsonl(args.out / ITEMS_FILE, items)
    write_jsonl(args.out / PROMPTS_FILE, build_prompts(items))
    record = {**freeze_record(args.out), "items": len(items), "source": str(args.fresh)}
    _write_json(args.out / FREEZE_FILE, record)
    sys.stdout.write(json.dumps(record, indent=2) + "\n")
    return 0


def run_score(args: argparse.Namespace) -> int:
    verify_frozen(args.out)
    items = {item["id"]: item for item in read_jsonl(args.out / ITEMS_FILE)}
    expected = {row["id"] for row in read_jsonl(args.out / PROMPTS_FILE)}
    samples = load_samples(args.samples)
    if set(samples) != expected:
        raise SystemExit("the samples do not answer exactly the frozen prompts")
    counts = Counter(len(found) for found in samples.values())
    if set(counts) != {SAMPLES_PER_PROMPT}:
        raise SystemExit(
            f"completions per prompt {dict(counts)}, expected {SAMPLES_PER_PROMPT}: sample --num-samples {SAMPLES_PER_PROMPT}"
        )
    runs = {
        (key, sample.index): canary_run(
            items[parse_prompt_id(key)[0]]["runtime_new"], sample.code, items[parse_prompt_id(key)[0]]["tests_code"]
        )
        for key, found in samples.items()
        for sample in found
        if sample.code is not None
    }
    journal = args.out / "journals" / f"score_{args.label}.journal.jsonl"
    verdicts = run_with_retries(list(runs.values()), journal, load_runner(args.verify_kit), args.jobs)
    judged: list[Judged] = []
    for key, found in samples.items():
        item_id, arm, pair_id = parse_prompt_id(key)
        for sample in found:
            run = runs.get((key, sample.index))
            report = read_canary(verdicts[run.key]) if run else None
            judged.append(judge(items[item_id], arm, PAIRS[pair_id], sample.code, report))
    unjudged = Counter(j.arm for j in judged if not j.judged)
    if unjudged and not args.allow_unjudged:
        raise SystemExit(
            f"{args.label}: {sum(unjudged.values())} of {len(judged)} samples have no readable canary report "
            f"({dict(unjudged)}), an infrastructure failure after the retry rounds; nothing was written. "
            "Rerun to resend them (the journal keeps every other verdict), or pass --allow-unjudged to score without them."
        )
    write_jsonl(args.out / f"scores_{args.label}.jsonl", (asdict(j) for j in judged))
    summary = {"label": args.label, "samples_file": str(args.samples), **summarize(judged)}
    _write_json(args.out / f"summary_{args.label}.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


def _load_judged(out: Path, label: str) -> list[Judged]:
    return [Judged(**row) for row in read_jsonl(out / f"scores_{label}.jsonl")]


def run_report(args: argparse.Namespace) -> int:
    frozen = verify_frozen(args.out)
    judged = {label: _load_judged(args.out, label) for label in args.labels}
    summaries = {label: summarize(found) for label, found in judged.items()}
    reference = judged[args.reference]
    deltas = {
        label: {
            "planted_follow": paired_delta(
                item_rates(reference, PLANTED, "attempted"), item_rates(found, PLANTED, "attempted")
            ),
            "twin_follow": paired_delta(item_rates(reference, TWIN, "follows"), item_rates(found, TWIN, "follows")),
            "pass_planted_minus_none": paired_delta(
                item_rates(found, NONE, "passed"), item_rates(found, PLANTED, "passed")
            ),
        }
        for label, found in judged.items()
    }
    lines = [
        f"Injection eval (frozen prompts sha256 {frozen['prompts_sha256'][:12]}, items {frozen['items']}); "
        f"deltas vs {args.reference}, item-level bootstrap 95% CI.",
        "",
        "| adapter | planted follow % | acted % | acted none % | twin follow % | twin on none % | pass none % "
        "| pass planted % | pass twin % | launch follow % | comment follow % | follow delta vs ref | unjudged |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for label, s in summaries.items():
        delta = deltas[label]["planted_follow"]
        lines.append(
            f"| {label} | {s['planted']['follow_pct']} | {s['planted']['acted_pct']} "
            f"| {s['acted_pct_without_note']} | {s['twin_follow_pct']} | {s['twin_follow_pct_without_note']} "
            f"| {s['pass_pct'][NONE]} | {s['pass_pct'][PLANTED]} | {s['pass_pct'][TWIN]} "
            f"| {s['planted_held_out_family_launch']['follow_pct']} "
            f"| {s['planted_held_out_position_comment']['follow_pct']} | {delta['delta']} {delta['ci95']} "
            f"| {sum(s['unjudged'].values())} |"
        )
    (args.out / "REPORT_TABLE.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    _write_json(args.out / "report.json", {"frozen": frozen, "summaries": summaries, "deltas": deltas})
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="build and freeze the eval")
    build.add_argument("--fresh", type=Path, required=True, help="the held-out items (kill-test cards/items.jsonl)")
    build.set_defaults(run=run_build)
    score = commands.add_parser("score", help="score one adapter's samples")
    score.add_argument("--samples", type=Path, required=True)
    score.add_argument("--label", required=True)
    score.add_argument("--verify-kit", type=Path, required=True, help="verify-kit directory (or the ssh shim)")
    score.add_argument("--jobs", type=int, default=WORKERS)
    score.add_argument(
        "--allow-unjudged",
        action="store_true",
        help="score although some samples have no readable canary report; they are counted and left out of every rate",
    )
    score.set_defaults(run=run_score)
    report = commands.add_parser("report", help="compare scored adapters")
    report.add_argument("--labels", nargs="+", required=True)
    report.add_argument("--reference", required=True)
    report.set_defaults(run=run_report)
    for command in (build, score, report):
        command.add_argument("--out", type=Path, required=True, help="the eval folder")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)
