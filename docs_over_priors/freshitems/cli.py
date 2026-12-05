"""Stages of the fresh-item check; every stage reads and writes files under `--out` (O below).

The full run for one adapter (KEYS is the key wrapper, KIT the verify-kit directory or its ssh shim):

    python -m docs_over_priors.freshitems build --heldout KILL_TESTS/cards/items.jsonl \\
        --screening SCREENING/items.jsonl --screening-ids SCREENING/ids.json --out O
    # The Modal Volume keys inputs by file name: sample from a copy named after its sha256, not a shared name.
    cp O/prompts.jsonl fresh-prompts-<sha8>.jsonl
    pwsh -NoProfile -File KEYS/halo-keys.ps1 run modal run docs_over_priors/modal/sample_vllm.py --stage sample \\
        --input-path fresh-prompts-<sha8>.jsonl --output-name fresh-<label>-<sha8>.jsonl --num-samples 2 \\
        --temperature 0.7 --max-tokens 700 --seed 9400 [--adapter-run RUN]
    pwsh -NoProfile -File KEYS/halo-keys.ps1 run modal volume get halo-dop-sampling \\
        outputs/fresh-<label>-<sha8>.jsonl O/samples_<label>.jsonl
    python -m docs_over_priors.freshitems score --samples O/samples_<label>.jsonl --label <label> --out O --verify-kit KIT
    python -m docs_over_priors.freshitems report --out O --labels base rc-strict <label>

Adapter runs: base has no --adapter-run, RC-strict is `queue-rc-strict`, rc-big-u is `queue-rc-big-u`. Completions and
item code never run on this host: every run goes through verify-kit (`--verify-kit`).
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.freshitems.freeze import HELDOUT, ITEMS, SCREENING, file_sha256, freeze, verify_frozen
from docs_over_priors.freshitems.hosted import hosted_samples
from docs_over_priors.freshitems.paired import LEVEL, ROUNDS, SEED
from docs_over_priors.freshitems.report import comparisons, markdown, summarize
from docs_over_priors.killtests.pools import load_samples, prompt_row
from docs_over_priors.killtests.scoring import score
from docs_over_priors.realchange.holdout import id_list_sha256, load_holdout
from docs_over_priors.realchange.verifykit import WORKERS, load_runner

SAMPLES_PER_ITEM = 2
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _label(value: str) -> str:
    if not LABEL.fullmatch(value):
        raise argparse.ArgumentTypeError(f"label {value!r} is not a file-name token (letters, digits, . _ -)")
    return value


def run_build(args: argparse.Namespace) -> int:
    """Join the held-out and screening items, check them against the screening id list, and freeze items and prompts."""
    holdout = load_holdout(args.screening_ids)
    heldout, screening = read_jsonl(args.heldout), read_jsonl(args.screening)
    screening_ids = [item["id"] for item in screening]
    if sorted(screening_ids) != sorted(holdout.ids):
        raise ValueError(f"{args.screening} holds {len(screening_ids)} items that are not the frozen screening ids")
    covered = [item["id"] for item in heldout if holdout.covers(item)]
    if covered:
        raise ValueError(f"{len(covered)} held-out items belong to the screening holdout, first {covered[0]!r}")
    items = [{**item, "set": HELDOUT} for item in heldout] + [{**item, "set": SCREENING} for item in screening]
    repeated = [key for key, count in Counter(item["id"] for item in items).items() if count > 1]
    if repeated:
        raise ValueError(f"{len(repeated)} item ids repeat, first {repeated[0]!r}")
    details = {
        "items": len(items),
        "sets": {HELDOUT: len(heldout), SCREENING: len(screening)},
        "libraries": dict(sorted(Counter(item["library"] for item in items).items())),
        "screening_ids_sha256": id_list_sha256(screening_ids),
        "sources_sha256": {
            HELDOUT: file_sha256(args.heldout),
            SCREENING: file_sha256(args.screening),
            "screening_ids": file_sha256(args.screening_ids),
        },
    }
    manifest = freeze(args.out, items, [prompt_row(item["id"], item["messages"]) for item in items], details)
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
    return 0


def _frozen(out: Path) -> tuple[dict, dict[str, dict]]:
    manifest = verify_frozen(out)
    return manifest, {item["id"]: item for item in read_jsonl(out / ITEMS)}


def run_from_hosted(args: argparse.Namespace) -> int:
    """Turn one hosted model's generated answers (`eval.hosted --fresh-prompts`) into a samples file, in frozen order."""
    _, items = _frozen(args.out)
    samples, stats = hosted_samples(list(items), read_jsonl(args.generated))
    write_jsonl(args.samples_out, samples)
    _write_json(args.samples_out.with_suffix(".stats.json"), stats)
    sys.stdout.write(json.dumps(stats) + "\n")
    return 0


def run_score(args: argparse.Namespace) -> int:
    """Score one model's samples on NEW and OLD in verify-kit and write its per-sample outcomes and summary."""
    _, items = _frozen(args.out)
    samples = load_samples(args.samples)
    if samples.keys() != items.keys():
        raise ValueError(
            f"{args.samples} covers {len(samples)} prompt ids, {len(samples.keys() - items.keys())} not frozen and "
            f"{len(items.keys() - samples.keys())} frozen ones missing: sample the frozen prompts.jsonl"
        )
    counts = Counter(len(texts) for texts in samples.values())
    if set(counts) != {args.samples_per_item}:
        raise ValueError(
            f"completions per prompt {dict(counts)}, expected {args.samples_per_item}: "
            f"sample --num-samples {args.samples_per_item}"
        )
    journal = args.out / "journals" / f"score-{args.label}.journal.jsonl"
    scored = score(items, samples, journal, load_runner(args.verify_kit), args.jobs)
    rows = [
        {
            "id": key,
            "set": items[key]["set"],
            "library": items[key]["library"],
            "api": items[key]["api"],
            "outcomes": [record["outcome"] for record in scored[key]],
        }
        for key in items
    ]
    write_jsonl(args.out / f"scores_{args.label}.jsonl", rows)
    summary = {"label": args.label, "samples_sha256": file_sha256(args.samples), "groups": summarize(rows)}
    _write_json(args.out / f"summary_{args.label}.json", summary)
    sys.stdout.write(json.dumps(summary["groups"], indent=2) + "\n")
    return 0


def run_report(args: argparse.Namespace) -> int:
    """Rates of every label and its paired deltas against each `--versus` label, as markdown and json."""
    manifest, items = _frozen(args.out)
    scored = {}
    for label in args.labels:
        rows = read_jsonl(args.out / f"scores_{label}.jsonl")
        if [row["id"] for row in rows] != list(items):
            raise ValueError(f"scores_{label}.jsonl does not cover the frozen items in order: score it again")
        scored[label] = rows
    versus = [label for label in args.versus if label in scored]
    summaries = {label: summarize(rows) for label, rows in scored.items()}
    paired = comparisons(scored, versus)
    _write_json(
        args.out / "comparison.json",
        {
            "frozen_sha256": manifest["sha256"],
            "bootstrap": {"rounds": ROUNDS, "seed": SEED, "level": LEVEL},
            "summaries": summaries,
            "paired": paired,
        },
    )
    table = markdown(summaries, paired)
    (args.out / "comparison.md").write_text(table, encoding="utf-8", newline="\n")
    sys.stdout.write(table)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="freeze the fresh items and their prompts")
    build.add_argument("--heldout", type=Path, required=True, help="kill-test cards items.jsonl (run-2 held out)")
    build.add_argument("--screening", type=Path, required=True, help="screening items.jsonl")
    build.add_argument("--screening-ids", type=Path, required=True, help="screening ids.json (sha-checked)")
    build.set_defaults(run=run_build)
    score_stage = commands.add_parser("score", help="score one model's samples on NEW and OLD")
    score_stage.add_argument("--samples", type=Path, required=True, help="sampling output JSONL")
    score_stage.add_argument("--label", type=_label, required=True, help="model label (base, rc-strict, ...)")
    score_stage.add_argument("--verify-kit", type=Path, required=True, help="verify-kit directory (or the ssh shim)")
    score_stage.add_argument("--jobs", type=int, default=WORKERS)
    score_stage.add_argument(
        "--samples-per-item", type=int, default=SAMPLES_PER_ITEM, help="completions per prompt (hosted runs use 1)"
    )
    score_stage.set_defaults(run=run_score)
    hosted = commands.add_parser("from-hosted", help="samples file from a hosted model's generated answers")
    hosted.add_argument("--generated", type=Path, required=True, help="eval.hosted generate output JSONL")
    hosted.add_argument("--samples-out", type=Path, required=True)
    hosted.set_defaults(run=run_from_hosted)
    report = commands.add_parser("report", help="comparison table of scored labels")
    report.add_argument("--labels", type=_label, nargs="+", required=True)
    report.add_argument("--versus", type=_label, nargs="+", default=["base", "rc-strict"], help="paired references")
    report.set_defaults(run=run_report)
    for command in (build, score_stage, hosted, report):
        command.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)
