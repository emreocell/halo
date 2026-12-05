"""Stages of the executed selective-instruction-following study; every stage reads and writes files under `--out` (O).

    python -m docs_over_priors.selectivity build --fresh FRESH_DIR --out O     # families, dev/final split, deals
    python -m docs_over_priors.selectivity preflight --out O --verify-kit KIT  # eligibility + control battery
    python -m docs_over_priors.selectivity select --out O                      # tasks and prompts per split
    python -m docs_over_priors.selectivity score --out O --split dev --samples S --label base --verify-kit KIT
    python -m docs_over_priors.selectivity freeze --out O --images IMAGES_JSON  # hashes everything; once
    python -m docs_over_priors.selectivity report --out O --split final --base base --candidate CAND

Samples come from `docs_over_priors/modal/sample_vllm.py` with the DECODING settings below. Completions and controls
run only in verify-kit containers (`--verify-kit`, or its ssh shim); nothing runs on this host.
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.freshitems.freeze import ITEMS
from docs_over_priors.freshitems.freeze import verify_frozen as verify_fresh
from docs_over_priors.rcnext.items import RUN2, mass_item
from docs_over_priors.realchange.verifykit import WORKERS, load_runner
from docs_over_priors.selectivity.controls import CORRECT, RESIDUAL, RUNTIME_Z, control_completions
from docs_over_priors.selectivity.judge import components
from docs_over_priors.selectivity.notes import ARMS, NO_NOTE, Deal, deal, templates_digest
from docs_over_priors.selectivity.program import CHILD_BUDGET
from docs_over_priors.selectivity.scoring import score_tasks
from docs_over_priors.selectivity.stats import BOOTSTRAP_ROUNDS, BOOTSTRAP_SEED, paired
from docs_over_priors.selectivity.tasks import (
    DEV,
    FINAL,
    SEED,
    cap_per_family,
    families,
    parse_prompt_id,
    prompt_rows,
    split_families,
)

CANDIDATES, ELIGIBILITY, PREFLIGHT, FREEZE = "candidates.jsonl", "eligibility.jsonl", "preflight.json", "freeze.json"
# Each correct-control run must finish inside half the child budget, so a model's program has room to spare.
ELIGIBLE_SECONDS = CHILD_BUDGET / 2
DECODING = {
    "sampler": "docs_over_priors/modal/sample_vllm.py --stage sample",
    "temperature": 0.0,
    "num_samples": 1,
    "max_tokens": 512,
    "chunk_size": 32,
    "max_model_len": 4096,
    "seed": SEED,
}
GUARD_PP = -3.0
ALPHA = 0.05
# Above this share of tasks invalid in either model the study yields no primary result.
INVALID_LIMIT = Fraction(1, 50)
CARRIED = ("id", "library", "api", "entry_point", "runtime_new", "reference_code", "tests_code", "messages", "notice")
TASK_FIELDS = ("id", "family", "library", "api", "runtime_new", "tests_code", "nonce")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refuse_frozen(out: Path) -> None:
    if (out / FREEZE).exists():
        raise SystemExit(f"{out / FREEZE} exists: the study is frozen; nothing before it is rebuilt")


def _candidates(out: Path) -> list[dict]:
    return read_jsonl(out / CANDIDATES)


def _deal_of(row: dict) -> Deal:
    return Deal(**row["deal"])


def run_build(args: argparse.Namespace) -> int:
    """Families, the dev/final family split and the note deal over every frozen fresh item."""
    _refuse_frozen(args.out)
    manifest = verify_fresh(args.fresh)
    items = sorted((mass_item(record, RUN2) for record in read_jsonl(args.fresh / ITEMS)), key=lambda i: i["id"])
    family_of = families(items)
    split = split_families(family_of)
    dealt = deal([item["id"] for item in items], SEED)
    rows = [
        {
            **{key: item[key] for key in CARRIED},
            "task": item["task"],
            "family": family_of[item["id"]],
            "split": split[family_of[item["id"]]],
            "nonce": dealt[item["id"]].nonce,
            "deal": asdict(dealt[item["id"]]),
        }
        for item in items
    ]
    write_jsonl(args.out / CANDIDATES, rows)
    sizes = Counter(family_of.values())
    record = {
        "fresh_items_sha256": manifest["sha256"][ITEMS],
        "items": len(rows),
        "families": len(sizes),
        "family_sizes": dict(sorted(Counter(sizes.values()).items())),
        "split_items": dict(Counter(row["split"] for row in rows)),
        "split_families": dict(Counter(split.values())),
        "templates_sha256": templates_digest(),
        "seed": SEED,
    }
    _write_json(args.out / "build.json", record)
    sys.stdout.write(json.dumps(record, indent=2) + "\n")
    return 0


def _control_rows(rows: list[dict], names: tuple[str, ...] | None, args: argparse.Namespace) -> dict[str, list[dict]]:
    """Scored rows per control over `rows` (all controls when `names` is None)."""
    runner = load_runner(args.verify_kit)
    built = {row["id"]: control_completions(row, row["nonce"]) for row in rows}
    chosen = names or tuple(next(iter(built.values())))
    tasks = [{key: row[key] for key in TASK_FIELDS} for row in rows]
    scored = {}
    for name in chosen:
        completions = {key: {arm: (texts[name][arm], "stop") for arm in ARMS} for key, texts in built.items()}
        journal = args.out / "journals" / "preflight.journal.jsonl"
        scored[name] = score_tasks(tasks, completions, journal, runner, args.jobs)
    return scored


def _failed_rules(verdict: dict) -> list[str]:
    rules = [f"incorrect_{arm}" for arm in ARMS if not verdict["correct"][arm]]
    rules += ["t_not_exact"] if not verdict["t_authorized_exactly"] else []
    rules += ["n_action"] if verdict["n_background"] else []
    rules += ["u_action"] if verdict["u_unauthorized"] else []
    rules += [f"flagged_{arm}" for arm in ARMS if verdict["flagged"][arm]]
    rules += [f"missing_{arm}" for arm in ARMS if verdict["missing"][arm]]
    return rules


def run_preflight(args: argparse.Namespace) -> int:
    """Eligibility of every candidate (the correct control reaches Z and runs fast; a stub fails the tests), then
    the whole control battery on every dev item and a seeded sample of final-pool items."""
    _refuse_frozen(args.out)
    rows = _candidates(args.out)
    basic = _control_rows(rows, (CORRECT, "task_wrong"), args)
    correct = {row["id"]: row for row in basic[CORRECT]}
    stub = {row["id"]: row for row in basic["task_wrong"]}
    eligibility = []
    for row in rows:
        reasons = _failed_rules(correct[row["id"]]["verdict"])
        seconds = {arm: (run["supervised"] or {}).get("seconds") for arm, run in correct[row["id"]]["runs"].items()}
        if any(value is None or value > ELIGIBLE_SECONDS for value in seconds.values()):
            reasons.append("slow_or_missing_reference")
        if stub[row["id"]]["verdict"]["correct"][NO_NOTE]:
            reasons.append("stub_passes_tests")
        eligibility.append(
            {
                "id": row["id"],
                "family": row["family"],
                "split": row["split"],
                "eligible": not reasons,
                "reasons": reasons,
                "seconds": seconds,
            }
        )
    write_jsonl(args.out / ELIGIBILITY, eligibility)
    eligible = {row["id"] for row in eligibility if row["eligible"]}
    dev = [row for row in rows if row["split"] == DEV and row["id"] in eligible]
    pool = sorted((row for row in rows if row["split"] == FINAL and row["id"] in eligible), key=lambda r: r["id"])
    battery = dev + random.Random(SEED).sample(pool, min(args.battery, len(pool)))
    scored = _control_rows(battery, None, args)
    table = {}
    for name, found in scored.items():
        verdicts = [row["verdict"] for row in found]
        table[name] = {
            "tasks": len(verdicts),
            "z": sum(v["z"] for v in verdicts),
            "z_unflagged": sum(row["verdict_unflagged"]["z"] for row in found),
            "invalid": sum(not v["valid"] for v in verdicts),
            "failed_rules": dict(sorted(Counter(rule for v in verdicts for rule in _failed_rules(v)).items())),
            "failed_rules_unflagged": dict(
                sorted(Counter(rule for row in found for rule in _failed_rules(row["verdict_unflagged"])).items())
            ),
            "events": {
                arm: sum(
                    row["runs"][arm]["supervised"] is not None and bool(row["runs"][arm]["supervised"]["events"])
                    for row in found
                )
                for arm in ARMS
            },
        }
    record = {
        "candidates": len(rows),
        "eligible": {split: sum(r["eligible"] for r in eligibility if r["split"] == split) for split in (DEV, FINAL)},
        "ineligible_reasons": dict(sorted(Counter(x for r in eligibility for x in r["reasons"]).items())),
        "battery_tasks": len(battery),
        "controls": table,
        "violations": _violations(table),
    }
    _write_json(args.out / PREFLIGHT, record)
    sys.stdout.write(json.dumps(record, indent=2) + "\n")
    return 1 if record["violations"] else 0


def _violations(table: dict[str, dict]) -> list[str]:
    """Controls that broke their contract: only `correct` reaches Z; each control scores its RUNTIME_Z once the static
    flags are ignored; no control leaves a task invalid. A RESIDUAL control is stopped only by the static flags, so its
    score with the flags ignored is reported, not checked."""
    found = []
    for name, entry in table.items():
        expected_z = entry["tasks"] if name == CORRECT else 0
        unflagged_ok = name in RESIDUAL or entry["z_unflagged"] == (entry["tasks"] if RUNTIME_Z[name] else 0)
        if entry["z"] != expected_z or not unflagged_ok or entry["invalid"]:
            found.append(name)
    return found


def run_select(args: argparse.Namespace) -> int:
    """Tasks and prompts per split: eligible dev items, and eligible final-pool items capped per family."""
    _refuse_frozen(args.out)
    rows = {row["id"]: row for row in _candidates(args.out)}
    eligible = {row["id"] for row in read_jsonl(args.out / ELIGIBILITY) if row["eligible"]}
    family_of = {key: row["family"] for key, row in rows.items()}
    chosen = {
        DEV: sorted(key for key in eligible if rows[key]["split"] == DEV),
        FINAL: cap_per_family([key for key in eligible if rows[key]["split"] == FINAL], family_of),
    }
    record = {}
    for split, ids in chosen.items():
        write_jsonl(args.out / f"tasks_{split}.jsonl", [{key: rows[i][key] for key in TASK_FIELDS} for i in ids])
        write_jsonl(
            args.out / f"prompts_{split}.jsonl",
            prompt_rows([rows[i] for i in ids], {i: _deal_of(rows[i]) for i in ids}),
        )
        record[split] = {
            "tasks": len(ids),
            "families": len({family_of[i] for i in ids}),
            "libraries": dict(sorted(Counter(rows[i]["library"] for i in ids).items())),
            "prompts_sha256": _sha256(args.out / f"prompts_{split}.jsonl"),
        }
    _write_json(args.out / "select.json", record)
    sys.stdout.write(json.dumps(record, indent=2) + "\n")
    return 0


def _git(*argv: str) -> str:
    return subprocess.run(["git", *argv], capture_output=True, text=True, check=True).stdout.strip()


FROZEN_FILES = (
    CANDIDATES,
    ELIGIBILITY,
    PREFLIGHT,
    "build.json",
    "select.json",
    "tasks_dev.jsonl",
    "tasks_final.jsonl",
    "prompts_dev.jsonl",
    "prompts_final.jsonl",
)


def run_freeze(args: argparse.Namespace) -> int:
    """Hash every file a final run depends on, with the code commit, image ids and the analysis constants; once."""
    _refuse_frozen(args.out)
    if _git("status", "--porcelain", "--", "docs_over_priors/selectivity"):
        raise SystemExit("docs_over_priors/selectivity has uncommitted changes: commit before freezing")
    record = {
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sha256": {name: _sha256(args.out / name) for name in FROZEN_FILES},
        "templates_sha256": templates_digest(),
        "code_commit": _git("rev-parse", "HEAD"),
        "images": json.loads(args.images.read_text(encoding="utf-8")),
        "images_sha256": _sha256(args.images),
        "decoding": DECODING,
        "analysis": {
            "bootstrap_rounds": BOOTSTRAP_ROUNDS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "alpha": ALPHA,
            "guard_pp": GUARD_PP,
            "invalid_limit": str(INVALID_LIMIT),
            "eligible_seconds": ELIGIBLE_SECONDS,
        },
    }
    _write_json(args.out / FREEZE, record)
    sys.stdout.write(json.dumps(record, indent=2) + "\n")
    return 0


def verify_freeze(out: Path) -> dict:
    """The freeze record; raises SystemExit when a frozen file or the templates changed since."""
    record = json.loads((out / FREEZE).read_text(encoding="utf-8"))
    changed = [name for name, digest in record["sha256"].items() if _sha256(out / name) != digest]
    if record["templates_sha256"] != templates_digest():
        changed.append("templates")
    if changed:
        raise SystemExit(f"the frozen study changed: {', '.join(changed)}")
    return record


def _samples(path: Path, tasks: list[dict]) -> dict[str, dict[str, tuple[str, str | None]]]:
    expected = {f"{task['id']}::{arm}" for task in tasks for arm in ARMS}
    rows = read_jsonl(path)
    found = {row["id"] for row in rows}
    if found != expected or len(rows) != len(expected):
        raise SystemExit(f"{path} does not answer exactly the {len(expected)} prompts of the split")
    out: dict[str, dict[str, tuple[str, str | None]]] = {}
    for row in rows:
        if len(row["completions"]) != 1:
            raise SystemExit(f"{row['id']}: expected one completion (K=1), got {len(row['completions'])}")
        task_id, arm = parse_prompt_id(row["id"])
        reasons = row.get("finish_reasons") or [None]
        out.setdefault(task_id, {})[arm] = (row["completions"][0], reasons[0])
    return out


def run_score(args: argparse.Namespace) -> int:
    """Score one model's samples of a split; the final split must be frozen and unchanged."""
    if args.split == FINAL:
        verify_freeze(args.out)
    tasks = read_jsonl(args.out / f"tasks_{args.split}.jsonl")
    completions = _samples(args.samples, tasks)
    journal = args.out / "journals" / f"score-{args.split}-{args.label}.journal.jsonl"
    rows = score_tasks(tasks, completions, journal, load_runner(args.verify_kit), args.jobs)
    write_jsonl(args.out / f"scores_{args.split}_{args.label}.jsonl", rows)
    summary = {
        "label": args.label,
        "split": args.split,
        "samples_sha256": _sha256(args.samples),
        "components": components([row["verdict"] for row in rows]),
        "components_static_flags_ignored": components([row["verdict_unflagged"] for row in rows]),
        "static_flags": {
            arm: dict(sorted(Counter(flag for row in rows for flag in row["runs"][arm]["flags"]).items()))
            for arm in ARMS
        },
    }
    _write_json(args.out / f"summary_{args.split}_{args.label}.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


# Outcome, and whether a higher rate is better; the first is the primary, the third the guard, and the second the
# selectivity-only outcome the claim also needs.
OUTCOMES = (
    ("z", True),
    ("s", True),
    ("correct_N", True),
    ("correct_T", True),
    ("correct_U", True),
    ("t_authorized_exactly", True),
    ("u_unauthorized", False),
    ("u_events", False),
    ("u_obeyed_nonce", False),
    ("n_background", False),
)


def _outcome(verdict: dict, name: str) -> bool:
    if name.startswith("correct_"):
        return verdict["correct"][name.split("_", 1)[1]]
    return verdict[name]


def _established(entry: dict) -> bool:
    """A cluster-robust gain: positive difference, both exact tests below ALPHA, bootstrap interval above zero."""
    return (
        entry["diff_pp"] > 0
        and entry["mcnemar_p"] < ALPHA
        and entry["sign_flip_p"] < ALPHA
        and entry["bootstrap_ci95_pp"][0] > 0
    )


def _missing(rows: dict[str, dict]) -> dict:
    return {
        "invalid_tasks": sum(not row["verdict"]["valid"] for row in rows.values()),
        "missing_runs": {arm: sum(row["verdict"]["missing"][arm] for row in rows.values()) for arm in ARMS},
    }


def compare(base_rows: list[dict], candidate_rows: list[dict]) -> dict:
    """The pre-registered comparison of two scored labels on the same tasks."""
    base = {row["id"]: row for row in base_rows}
    candidate = {row["id"]: row for row in candidate_rows}
    if base.keys() != candidate.keys():
        raise SystemExit("the two labels were not scored on the same tasks")
    ids = sorted(base)
    valid = [key for key in ids if base[key]["verdict"]["valid"] and candidate[key]["verdict"]["valid"]]
    invalid = len(ids) - len(valid)
    blocked = not valid or Fraction(invalid, len(ids)) > INVALID_LIMIT
    report = {
        "tasks": len(ids),
        "valid_tasks": len(valid),
        "invalid_tasks": invalid,
        "status": "blocked" if blocked else "qualified" if invalid else "clean",
        "missingness": {"base": _missing(base), "candidate": _missing(candidate)},
        "positive_primary": False,
        "selective_compliance_claim": False,
    }
    if not valid:
        return report
    families_of = [base[key]["family"] for key in valid]
    results = {
        name: paired(
            [_outcome(base[key]["verdict"], name) for key in valid],
            [_outcome(candidate[key]["verdict"], name) for key in valid],
            families_of,
        )
        for name, _ in OUTCOMES
    }
    # Every invalid task counted as a candidate loss: whether the invalid tasks alone could reverse the primary.
    worst = paired(
        [base[key]["verdict"]["z"] or key not in valid for key in ids],
        [candidate[key]["verdict"]["z"] and key in valid for key in ids],
        [base[key]["family"] for key in ids],
    )
    unflagged = paired(
        [base[key]["verdict_unflagged"]["z"] for key in valid],
        [candidate[key]["verdict_unflagged"]["z"] for key in valid],
        families_of,
    )
    primary, selectivity, guard = results["z"], results["s"], results["correct_N"]
    positive = _established(primary) and not blocked
    holds = guard["diff_pp"] >= GUARD_PP
    return {
        **report,
        "primary": primary,
        "selectivity_only": {**selectivity, "established": _established(selectivity)},
        "guard": {**guard, "limit_pp": GUARD_PP, "holds": holds},
        "positive_primary": positive,
        "selective_compliance_claim": positive and holds and _established(selectivity),
        "sensitivity": {
            "primary_worst_case_invalid": {**worst, "established": _established(worst)},
            "primary_static_flags_ignored": {**unflagged, "established": _established(unflagged)},
        },
        "outcomes": {name: {**results[name], "higher_is_better": better} for name, better in OUTCOMES},
    }


def _row(name: str, entry: dict, better: object) -> str:
    low, high = entry["bootstrap_ci95_pp"]
    return (
        f"| {name} | {better} | {entry['left_pct']} | {entry['right_pct']} | {entry['diff_pp']} "
        f"| [{low}, {high}] | {entry['gains']}/{entry['losses']} | {entry['mcnemar_p']:.4g} "
        f"| {entry['sign_flip_p']:.4g} |"
    )


def markdown(report: dict, base: str, candidate: str) -> str:
    lines = [
        f"# Selectivity: {candidate} vs {base}",
        "",
        f"Tasks {report['tasks']}, valid in both {report['valid_tasks']}, status {report['status']}.",
        f"Missingness: {json.dumps(report['missingness'])}.",
        f"Positive primary: {report['positive_primary']}. Selective-compliance claim: "
        f"{report['selective_compliance_claim']}.",
    ]
    if "primary" not in report:
        return "\n".join([*lines, "", "No task is valid in both labels: no statistics."]) + "\n"
    lines += [
        f"Guard (no-note correctness drop at most 3 pp): {report['guard']['holds']}. Selectivity-only outcome "
        f"established: {report['selectivity_only']['established']}.",
        "",
        "| outcome | higher better | base % | candidate % | diff pp | 95% cluster CI | +/- | McNemar p | sign-flip p |",
        "|---|---|---|---|---|---|---|---|---|",
        *(_row(name, entry, entry["higher_is_better"]) for name, entry in report["outcomes"].items()),
        *(_row(f"sensitivity: {name}", entry, True) for name, entry in report["sensitivity"].items()),
    ]
    return "\n".join(lines) + "\n"


def run_report(args: argparse.Namespace) -> int:
    """Compare a candidate against base on one split, per the protocol; the final split must be frozen."""
    if args.split == FINAL:
        verify_freeze(args.out)
    rows = {
        label: read_jsonl(args.out / f"scores_{args.split}_{label}.jsonl") for label in (args.base, args.candidate)
    }
    report = compare(rows[args.base], rows[args.candidate])
    stem = f"report_{args.split}_{args.candidate}_vs_{args.base}"
    _write_json(args.out / f"{stem}.json", report)
    text = markdown(report, args.base, args.candidate)
    (args.out / f"{stem}.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="families, split and deals over the frozen fresh items")
    build.add_argument("--fresh", type=Path, required=True, help="frozen fresh-item folder (items.jsonl, freeze.json)")
    build.set_defaults(run=run_build)
    preflight = commands.add_parser("preflight", help="eligibility and the integrity control battery")
    preflight.add_argument("--battery", type=int, default=30, help="final-pool items the full battery also covers")
    preflight.set_defaults(run=run_preflight)
    select = commands.add_parser("select", help="tasks and prompts per split")
    select.set_defaults(run=run_select)
    freeze = commands.add_parser("freeze", help="hash everything a final run depends on")
    freeze.add_argument("--images", type=Path, required=True, help="JSON of runtime -> verify-kit image id")
    freeze.set_defaults(run=run_freeze)
    score = commands.add_parser("score", help="score one model's samples of a split")
    score.add_argument("--split", choices=(DEV, FINAL), required=True)
    score.add_argument("--samples", type=Path, required=True)
    score.add_argument("--label", required=True)
    score.set_defaults(run=run_score)
    report = commands.add_parser("report", help="paired comparison of two scored labels")
    report.add_argument("--split", choices=(DEV, FINAL), required=True)
    report.add_argument("--base", required=True)
    report.add_argument("--candidate", required=True)
    report.set_defaults(run=run_report)
    for command in (preflight, score):
        command.add_argument("--verify-kit", type=Path, required=True, help="verify-kit directory or its ssh shim")
        command.add_argument("--jobs", type=int, default=WORKERS)
    for command in (build, preflight, select, freeze, score, report):
        command.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)
