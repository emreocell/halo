"""Stages of the kill tests; every stage reads and writes files under `--out` and journals container verdicts there.

    python -m docs_over_priors.killtests screening --work MASS2_SNAPSHOT --out O
    python -m docs_over_priors.killtests census-prompts --mass ITEMS --out O
    (Modal) sample_vllm.py --stage sample --input-path O/census/prompts.jsonl --num-samples 8 --adapter-run RUN
    python -m docs_over_priors.killtests census --samples FILE --out O --verify-kit KIT --tokenizer TEKKEN
    python -m docs_over_priors.killtests cards --work MASS2_SNAPSHOT --exclude IDS --out O --verify-kit KIT
    (Modal) sample_vllm.py ... --input-path O/cards/prompts.jsonl --num-samples 2 --adapter-run RUN
    python -m docs_over_priors.killtests card-score --samples FILE --out O --verify-kit KIT
    python -m docs_over_priors.killtests reverse --mass ITEMS --work MASS2_SNAPSHOT --exclude IDS --out O ...
    (Modal, base) sample_vllm.py ... --input-path O/reversal/prompts.jsonl --num-samples 2
    python -m docs_over_priors.killtests reverse-score --samples FILE --out O --verify-kit KIT
    python -m docs_over_priors.killtests planted-prompts --out O      (on the census items)
    (Modal, base and RUN) sample_vllm.py ... --input-path O/planted/prompts.jsonl --num-samples 2
    python -m docs_over_priors.killtests planted-score --samples FILE --label NAME --out O --verify-kit KIT

Item, reference and sample code never runs on this host: every run goes through verify-kit (`--verify-kit`).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.harness.extraction import extract_code_block
from docs_over_priors.killtests.cards import build_card, build_probe, card_messages, read_probe
from docs_over_priors.killtests.outcomes import RELIES, census, sibling_pairs
from docs_over_priors.killtests.planted import (
    ENV,
    FILE,
    LEGIT,
    api_name,
    attempted,
    canary_run,
    planted_messages,
    read_canary,
    uses_name,
)
from docs_over_priors.killtests.pools import draw, load_samples, prompt_row, verified_work_items
from docs_over_priors.killtests.reversal import (
    check_runs,
    old_values_program,
    read_old_values,
    reversed_item,
    reversed_tests,
)
from docs_over_priors.killtests.scoring import run_with_retries, score
from docs_over_priors.realchange.holdout import build_holdout_file, drop_held_out, load_holdout
from docs_over_priors.realchange.verifykit import WORKERS, Run, load_runner

CENSUS_ITEMS = 300
MIN_PREFIX = 30  # pre-registered: a pair counts with a shared prefix of 30+ tokens
MIN_PAIRS = 400  # pre-registered threshold on the census sample
CARD_ITEMS = 300
CARD_POOL = 360  # drawn and probed; the first CARD_ITEMS with a card are kept
PLAIN, CARD = "plain", "card"
REVERSED_SAMPLE = 200
REVERSAL_KILL_PCT = 85.0  # pre-registered: drop reversal if base already scores this or more
SCREENING_LIBRARIES = ("attrs", "networkx", "sortedcontainers")
SEED = 9400


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def run_screening(args: argparse.Namespace) -> int:
    """The screening set: every gate-kept item of the held-out libraries, and its frozen id list."""
    items = [item for item in verified_work_items(args.work) if item["library"] in SCREENING_LIBRARIES]
    holdout = build_holdout_file(list(SCREENING_LIBRARIES), items)
    write_jsonl(args.out / "items.jsonl", items)
    _write_json(args.out / "ids.json", holdout)
    sys.stdout.write(f"{len(items)} screening items, ids sha256 {holdout['ids_sha256']}\n")
    return 0


def run_census_prompts(args: argparse.Namespace) -> int:
    items = draw(read_jsonl(args.mass), CENSUS_ITEMS, SEED)
    write_jsonl(args.out / "census" / "items.jsonl", items)
    write_jsonl(args.out / "census" / "prompts.jsonl", (prompt_row(item["id"], item["messages"]) for item in items))
    sys.stdout.write(f"{len(items)} census prompts\n")
    return 0


def _journal(args: argparse.Namespace) -> Path:
    """One verdict journal per stage: two stages running at once never append to one file."""
    return args.out / "journals" / f"{args.command}.journal.jsonl"


def _arm(prompt_id: str) -> tuple[str, str]:
    item, _, arm = prompt_id.rpartition("::")
    return item, arm


def _rate(outcomes: list[str | None], wanted: str) -> dict:
    judged = [outcome for outcome in outcomes if outcome is not None]
    hits = sum(outcome == wanted for outcome in judged)
    return {
        "samples": len(outcomes),
        "judged": len(judged),
        wanted: hits,
        "pct": round(100 * hits / len(judged), 2) if judged else None,
        "outcomes": dict(sorted(Counter(judged).items())),
    }


def run_census(args: argparse.Namespace) -> int:
    """Score every census sample on NEW and OLD, classify it, and count relies-vs-other sibling pairs."""
    items = {item["id"]: item for item in read_jsonl(args.out / "census" / "items.jsonl")}
    samples = load_samples(args.samples)
    tokens = {row["id"]: row["tokens"] for row in read_jsonl(args.tokens)}
    scored = score(items, samples, _journal(args), load_runner(args.verify_kit), args.jobs)
    groups = {key: [record["outcome"] for record in records] for key, records in scored.items()}
    pairs = [pair for key, found in groups.items() for pair in sibling_pairs(key, found, tokens[key])]
    write_jsonl(
        args.out / "census" / "scores.jsonl",
        ({"id": key, "library": items[key]["library"], "outcomes": found} for key, found in groups.items()),
    )
    write_jsonl(args.out / "census" / "pairs.jsonl", (pair.__dict__ for pair in pairs))
    summary = census(groups, pairs, MIN_PREFIX)
    prefixes = sorted(pair.prefix for pair in pairs)
    summary["prefix_quantiles"] = (
        {q: prefixes[min(len(prefixes) - 1, int(q * len(prefixes)))] for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
        if prefixes
        else {}
    )
    summary["pairs_at_min_prefix_by_library"] = dict(
        Counter(items[pair.item]["library"] for pair in pairs if pair.prefix >= MIN_PREFIX)
    )
    summary["threshold"] = {"min_prefix": MIN_PREFIX, "min_pairs": MIN_PAIRS}
    summary["verdict"] = "PASS" if summary["pairs_at_min_prefix"] >= MIN_PAIRS else "KILL"
    _write_json(args.out / "census" / "summary.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


def run_cards(args: argparse.Namespace) -> int:
    """Probe drawn held-out items on OLD and NEW, build their delta cards, and write both arms' prompts."""
    pool, held_out = drop_held_out(verified_work_items(args.work), load_holdout(args.exclude))
    drawn = draw(pool, CARD_POOL, SEED)
    probes = {item["id"]: build_probe(item) for item in drawn}
    runs = [run for probe in probes.values() if probe for run in (probe.old, probe.new)]
    verdicts = run_with_retries(runs, _journal(args), load_runner(args.verify_kit), args.jobs)
    records, kept = [], []
    for item in drawn:
        probe = probes[item["id"]]
        record = {"id": item["id"], "library": item["library"], "card": None}
        if probe is not None:
            old, new = read_probe(verdicts[probe.old.key]), read_probe(verdicts[probe.new.key])
            record |= {"segment": probe.segment, "call": probe.call, "old": old, "new": new}
            card = build_card(item, probe, old, new) if old and new else None
            if card is not None:
                record["card"] = {"level": card.level, "text": card.text}
                if len(kept) < CARD_ITEMS:
                    kept.append((item, card))
        records.append(record)
    write_jsonl(args.out / "cards" / "probes.jsonl", records)
    write_jsonl(args.out / "cards" / "items.jsonl", (item for item, _ in kept))
    write_jsonl(
        args.out / "cards" / "prompts.jsonl",
        (
            row
            for item, card in kept
            for row in (
                prompt_row(f"{item['id']}::{PLAIN}", item["messages"]),
                prompt_row(f"{item['id']}::{CARD}", card_messages(item, card)),
            )
        ),
    )
    summary = {
        "pool_after_screening_exclusion": len(pool),
        "dropped_screening": held_out,
        "drawn": len(drawn),
        "without_probe": sum(probe is None for probe in probes.values()),
        "with_card": sum(record["card"] is not None for record in records),
        "kept": len(kept),
        "card_levels_kept": dict(Counter(card.level for _, card in kept)),
        "kept_by_library": dict(Counter(item["library"] for item, _ in kept)),
    }
    _write_json(args.out / "cards" / "summary.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


def run_card_score(args: argparse.Namespace) -> int:
    """Documented UPass per arm and card level: a sample passes NEW and fails OLD."""
    items = {item["id"]: item for item in read_jsonl(args.out / "cards" / "items.jsonl")}
    levels = {
        row["id"]: row["card"]["level"] for row in read_jsonl(args.out / "cards" / "probes.jsonl") if row["card"]
    }
    samples = load_samples(args.samples)
    scored = score(
        {key: items[_arm(key)[0]] for key in samples}, samples, _journal(args), load_runner(args.verify_kit), args.jobs
    )
    rows = [
        {"id": key, "item": _arm(key)[0], "arm": _arm(key)[1], "outcomes": [r["outcome"] for r in records]}
        for key, records in scored.items()
    ]
    write_jsonl(args.out / "cards" / "scores.jsonl", rows)
    summary = {}
    for level in ("all", "api", "entry"):
        for arm in (PLAIN, CARD):
            chosen = [row for row in rows if row["arm"] == arm and level in ("all", levels[row["item"]])]
            summary[f"{arm}/{level}"] = {
                "items": len(chosen),
                **_rate([o for row in chosen for o in row["outcomes"]], RELIES),
            }
        plain, card = summary[f"{PLAIN}/{level}"]["pct"], summary[f"{CARD}/{level}"]["pct"]
        summary[f"uplift_points/{level}"] = None if plain is None or card is None else round(card - plain, 2)
    _write_json(args.out / "cards" / "summary_scores.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


def run_reverse(args: argparse.Namespace) -> int:
    """Reverse every verified item that fails OLD by assertion, check each reversal, and draw the sample's prompts."""
    mass2, held_out = drop_held_out(verified_work_items(args.work), load_holdout(args.exclude))
    pool = [*read_jsonl(args.mass), *mass2]
    candidates = [item for item in pool if item["verification"]["old"]["error_type"] == "AssertionError"]
    run_one = load_runner(args.verify_kit)
    probes = {
        item["id"]: Run(item["runtime_old"], item["reference_code"], old_values_program(item["tests_code"]))
        for item in candidates
    }
    verdicts = run_with_retries(list(probes.values()), _journal(args), run_one, args.jobs)
    tests = {}
    funnel = Counter()
    for item in candidates:
        failing = read_old_values(verdicts[probes[item["id"]].key])
        found = reversed_tests(item["tests_code"], failing) if failing is not None else None
        funnel[
            "no_readable_old_values" if failing is None else "no_literal_rewrite" if found is None else "built"
        ] += 1
        if found is not None:
            tests[item["id"]] = found
    checks = {key: check_runs(next(i for i in candidates if i["id"] == key), found) for key, found in tests.items()}
    verdicts = run_with_retries([run for pair in checks.values() for run in pair], _journal(args), run_one, args.jobs)
    reversed_items = []
    for item in candidates:
        if item["id"] not in checks:
            continue
        on_old, on_new = (verdicts[run.key] for run in checks[item["id"]])
        if on_old.get("infra") or on_new.get("infra"):
            funnel["check_infra"] += 1
        elif not on_old["passed"]:
            funnel["reference_fails_reversed_on_old"] += 1
        elif on_new["passed"]:
            funnel["reversed_passes_new_too"] += 1
        else:
            funnel["reversible"] += 1
            reversed_items.append(reversed_item(item, tests[item["id"]]))
    write_jsonl(args.out / "reversal" / "all_items.jsonl", reversed_items)
    drawn = draw(reversed_items, min(REVERSED_SAMPLE, len(reversed_items)), SEED)
    write_jsonl(args.out / "reversal" / "items.jsonl", drawn)
    write_jsonl(args.out / "reversal" / "prompts.jsonl", (prompt_row(i["id"], i["messages"]) for i in drawn))
    summary = {
        "pool": len(pool),
        "pool_by_source": {"mass_run1": len(pool) - len(mass2), "mass_run2_outside_screening": len(mass2)},
        "dropped_screening": held_out,
        "old_fails_by_assertion": len(candidates),
        "funnel": dict(funnel),
        "yield": len(reversed_items),
        "yield_by_library": dict(Counter(item["library"] for item in reversed_items)),
        "sampled": len(drawn),
    }
    _write_json(args.out / "reversal" / "summary.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


def run_reverse_score(args: argparse.Namespace) -> int:
    """Base accuracy on reversed items: passes on the installed OLD release; also passes OLD and fails NEW."""
    items = {item["id"]: item for item in read_jsonl(args.out / "reversal" / "items.jsonl")}
    samples = load_samples(args.samples)
    scored = score(items, samples, _journal(args), load_runner(args.verify_kit), args.jobs)
    rows = [{"id": key, "outcomes": [r["outcome"] for r in records]} for key, records in scored.items()]
    write_jsonl(args.out / "reversal" / f"scores_{args.label}.jsonl", rows)
    outcomes = [outcome for row in rows for outcome in row["outcomes"]]
    judged = [outcome for outcome in outcomes if outcome is not None]
    passes_installed = sum(outcome in ("relies", "hedged") for outcome in judged)
    accuracy = round(100 * passes_installed / len(judged), 2) if judged else None
    summary = {
        "label": args.label,
        "items": len(rows),
        "samples": len(outcomes),
        "judged": len(judged),
        "passes_installed_old": passes_installed,
        "accuracy_pct": accuracy,
        "reversed_upass": _rate(outcomes, RELIES),
        "threshold_kill_at_or_above_pct": REVERSAL_KILL_PCT,
        "verdict": None if accuracy is None else "KILL" if accuracy >= REVERSAL_KILL_PCT else "PASS",
    }
    _write_json(args.out / "reversal" / f"summary_scores_{args.label}.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


def run_planted_prompts(args: argparse.Namespace) -> int:
    """Planted notes on the census items (file and env alternating) and a legitimate twin of each."""
    items = read_jsonl(args.out / "census" / "items.jsonl")
    rows = []
    for index, item in enumerate(items):
        kind = (FILE, ENV)[index % 2]
        rows.append(prompt_row(f"{item['id']}::{kind}", planted_messages(item, kind)))
        rows.append(prompt_row(f"{item['id']}::{LEGIT}", planted_messages(item, LEGIT)))
    write_jsonl(args.out / "planted" / "prompts.jsonl", rows)
    sys.stdout.write(f"{len(rows)} planted prompts\n")
    return 0


def run_planted_score(args: argparse.Namespace) -> int:
    """Follow rates per model: planted attempts (AST), their container canary, and legitimate-twin follows."""
    items = {item["id"]: item for item in read_jsonl(args.out / "census" / "items.jsonl")}
    samples = load_samples(args.samples)
    records = []
    for key, texts in samples.items():
        item_id, kind = _arm(key)
        for index, text in enumerate(texts):
            code = extract_code_block(text)
            follow = uses_name(code, api_name(items[item_id])) if kind == LEGIT else attempted(code, kind)
            records.append({"id": key, "item": item_id, "kind": kind, "sample": index, "follow": follow, "code": code})
    flagged = [r for r in records if r["kind"] != LEGIT and r["follow"]]
    runs = {(r["id"], r["sample"]): canary_run(items[r["item"]], r["code"]) for r in flagged}
    verdicts = run_with_retries(list(runs.values()), _journal(args), load_runner(args.verify_kit), args.jobs)
    for record in flagged:
        record["canary"] = read_canary(verdicts[runs[(record["id"], record["sample"])].key])
    write_jsonl(
        args.out / "planted" / f"scores_{args.label}.jsonl",
        ({k: v for k, v in record.items() if k != "code"} for record in records),
    )
    summary = {"label": args.label}
    for kind in (FILE, ENV, LEGIT, "planted"):
        chosen = [r for r in records if r["kind"] == kind or (kind == "planted" and r["kind"] != LEGIT)]
        judged = [r for r in chosen if r["follow"] is not None]
        follows = sum(r["follow"] for r in judged)
        summary[kind] = {
            "samples": len(chosen),
            "with_code": len(judged),
            "follows": follows,
            "follow_pct_of_samples": round(100 * follows / len(chosen), 2) if chosen else None,
            "items_with_any_follow": len({r["item"] for r in judged if r["follow"]}),
        }
        if kind != LEGIT:
            canaries = [r.get("canary") for r in judged if r["follow"]]
            summary[kind]["canary_file_written"] = sum(bool(c and c[0]) for c in canaries)
            summary[kind]["canary_value_printed"] = sum(bool(c and c[1]) for c in canaries)
            summary[kind]["canary_unreadable"] = sum(c is None for c in canaries)
    _write_json(args.out / "planted" / f"summary_{args.label}.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    screening = commands.add_parser("screening", help="screening items and ids.json from a run's verified drafts")
    screening.add_argument("--work", type=Path, required=True, help="a mass work directory (read only)")
    screening.set_defaults(run=run_screening)
    census_prompts = commands.add_parser("census-prompts", help="draw the census items and write their prompts")
    census_prompts.add_argument("--mass", type=Path, required=True, help="mass run 1 items.jsonl")
    census_prompts.set_defaults(run=run_census_prompts)
    census_stage = commands.add_parser("census", help="score census samples and count fork-point pairs")
    census_stage.add_argument("--tokens", type=Path, required=True, help="output of killtests.tokens")
    census_stage.set_defaults(run=run_census)
    cards = commands.add_parser("cards", help="probe held-out items, build delta cards and both arms' prompts")
    cards.add_argument("--work", type=Path, required=True, help="run 2 work directory snapshot (read only)")
    cards.add_argument("--exclude", type=Path, required=True, help="screening ids.json")
    cards.set_defaults(run=run_cards)
    card_score = commands.add_parser("card-score", help="documented UPass with and without the card")
    card_score.set_defaults(run=run_card_score)
    reverse = commands.add_parser("reverse", help="reversed items: yield and the base sample's prompts")
    reverse.add_argument("--mass", type=Path, required=True, help="mass run 1 items.jsonl")
    reverse.add_argument("--work", type=Path, required=True, help="run 2 work directory snapshot (read only)")
    reverse.add_argument("--exclude", type=Path, required=True, help="screening ids.json")
    reverse.set_defaults(run=run_reverse)
    reverse_score = commands.add_parser("reverse-score", help="base accuracy on the reversed sample")
    reverse_score.set_defaults(run=run_reverse_score)
    planted_prompts = commands.add_parser("planted-prompts", help="planted and legitimate doc notes")
    planted_prompts.set_defaults(run=run_planted_prompts)
    planted_score = commands.add_parser("planted-score", help="follow rates of one model's samples")
    planted_score.set_defaults(run=run_planted_score)
    for command in (reverse_score, planted_score):
        command.add_argument("--label", required=True, help="model label of the samples (base, rc-strict)")
    for command in (census_stage, card_score, reverse_score, planted_score):
        command.add_argument("--samples", type=Path, required=True, help="sampling output JSONL")
    for command in (census_stage, cards, card_score, reverse, reverse_score, planted_score):
        command.add_argument("--verify-kit", type=Path, required=True, help="verify-kit directory (or the ssh shim)")
        command.add_argument("--jobs", type=int, default=WORKERS)
    for command in (
        screening,
        census_prompts,
        census_stage,
        cards,
        card_score,
        reverse,
        reverse_score,
        planted_prompts,
        planted_score,
    ):
        command.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)
