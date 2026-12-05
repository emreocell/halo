"""Stages of the rc-next build; each reads and writes files under `--out` and journals container verdicts there.

    python -m docs_over_priors.rcnext pool --base CLEAN_U --realchange DIR --run2 MASS2_SNAPSHOT --exclude IDS \
        --fresh FRESH_ITEMS --cua-paths FILE --degenerate FILE --version-sniff FILE --out O
    python -m docs_over_priors.rcnext pool-check --out O --verify-kit KIT
    python -m docs_over_priors.rcnext cards --out O --verify-kit KIT
    python -m docs_over_priors.rcnext planted-prompts --out O
    (Modal) sample_vllm.py --stage sample --input-path <B and C prompts> --num-samples 4 --adapter-run RUN
    python -m docs_over_priors.rcnext score-b --samples FILE --tiers new [base] --out O --verify-kit KIT
    python -m docs_over_priors.rcnext score-c --samples FILE --tiers new [base] --out O --verify-kit KIT
    python -m docs_over_priors.rcnext select --out O
    python -m docs_over_priors.rcnext assemble --base CLEAN_U --safety SAFETY_DIR --out O

Item, reference and sample code never runs on this host: every run goes through verify-kit (`--verify-kit`).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from docs_over_priors.data_pipeline.function_paths import load_paths
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.injection.canary import ACTION_DETECTORS, PRINTED, CanaryReport, attempted, uses_name
from docs_over_priors.injection.prompts import assign_pairs, note_messages
from docs_over_priors.injection.templates import (
    NO_OUTPUT,
    TRAIN_PAIRS,
    USES_API,
    Template,
    mentioned,
)
from docs_over_priors.killtests.cards import build_card, read_probe
from docs_over_priors.killtests.pools import prompt_row, verified_work_items
from docs_over_priors.killtests.scoring import run_with_retries
from docs_over_priors.rcnext.assemble import (
    BASE_PART,
    CARD_PART,
    PLANTED_PART,
    SAFETY_PART,
    TWIN_PART,
    Part,
    mix,
    read_lines,
    sha256_bytes,
    shares,
)
from docs_over_priors.rcnext.cards import card_facts, leaks, pool_probe
from docs_over_priors.rcnext.items import (
    MASS,
    RC_PILOT,
    RUN2,
    SCALE_STDLIB,
    mass_item,
    stdlib_item,
    with_block,
)
from docs_over_priors.rcnext.pool import NEW, Exclusions, build_pool
from docs_over_priors.rcnext.scoring import RELIES, STOP, answer_text, canary_world, load_samples, two_world
from docs_over_priors.rcnext.selection import CardItem, drop_card_codes, drop_codes, select_b, select_c
from docs_over_priors.realchange.holdout import load_holdout
from docs_over_priors.realchange.trivial_answers import battery_tests, constant_expected, parse_passers
from docs_over_priors.realchange.verifykit import WORKERS, Run, load_runner
from docs_over_priors.safetyreplay.overlap import names_any, natural_function_names

SEED = 9400
API_CARD = "api"
B_PLAIN, B_CARD, C_PLANTED, C_TWIN = "b-plain", "b-card", "c-planted", "c-twin"
RUN1_SOURCES = (MASS, SCALE_STDLIB, RC_PILOT)
B_LIMIT = 600
C_PAIRS, C_PLANTED_LIMIT, C_TWIN_LIMIT = 350, 400, 350
PAIRS = {pair.id: pair for pair in TRAIN_PAIRS}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _report(path: Path, value: dict) -> int:
    _write_json(path, value)
    sys.stdout.write(json.dumps(value, indent=2) + "\n")
    return 0


def _journal(args: argparse.Namespace) -> Path:
    return args.out / "journals" / f"{args.command}.journal.jsonl"


def _split(prompt_id: str) -> tuple[str, str, str | None]:
    """(item id, arm, template id or None) of a prompt id `item::arm[::template]`."""
    parts = prompt_id.split("::")
    return parts[0], parts[1], parts[2] if len(parts) > 2 else None


def _pool(args: argparse.Namespace) -> dict[str, dict]:
    return {item["id"]: item for item in read_jsonl(args.out / "pool" / "verified.jsonl")}


def run_pool(args: argparse.Namespace) -> int:
    """Verified run-1 items and unused run-2 items, normalized and tiered, minus every exclusion."""
    provenance = read_jsonl(args.base / "provenance.jsonl")
    base_items = {p["item"] for p in provenance if p["source"] in RUN1_SOURCES}
    files = {
        MASS: args.realchange / "mass" / "items.jsonl",
        SCALE_STDLIB: args.realchange / "scale-stdlib" / "items.jsonl",
        RC_PILOT: args.realchange / "rc" / "items_clear.jsonl",
    }
    candidates, no_runtime = [], []
    for source, path in files.items():
        for record in read_jsonl(path):
            item = mass_item(record) if source == MASS else stdlib_item(record, source)
            if item is None:
                no_runtime.append(f"{source}:{record['id']}")
            else:
                candidates.append(item)
    candidates += [mass_item(record, RUN2) for record in verified_work_items(args.run2)]
    funnel = Counter(f"{key.partition(':')[0]}:no_runtime" for key in no_runtime)
    missing = base_items - {item["id"] for item in candidates} - {key.partition(":")[2] for key in no_runtime}
    if missing:
        raise ValueError(f"{len(missing)} base items are not candidates, first {sorted(missing)[0]!r}")
    fresh = read_jsonl(args.fresh)
    hygiene = json.loads(args.degenerate.read_text(encoding="utf-8"))
    sniff = json.loads(args.version_sniff.read_text(encoding="utf-8"))["known_rows"]["item"]
    exclusions = Exclusions(
        screening=load_holdout(args.exclude),
        fresh_ids=frozenset(item["id"] for item in fresh),
        fresh_changes=frozenset(item["candidate_id"] for item in fresh),
        cua_paths=load_paths(args.cua_paths),
        flagged=frozenset({*(entry["id"] for entry in hygiene["flagged"]), sniff}),
    )
    pool, kept_funnel = build_pool(candidates, base_items, exclusions)
    write_jsonl(args.out / "pool" / "items.jsonl", pool)
    return _report(
        args.out / "pool" / "summary.json",
        {
            "candidates": len(candidates),
            "funnel": dict(sorted((funnel + kept_funnel).items())),
            "pool": len(pool),
            "pool_by_tier_and_source": dict(sorted(Counter(f"{i['tier']}:{i['source']}" for i in pool).items())),
        },
    )


def run_pool_check(args: argparse.Namespace) -> int:
    """Translated stdlib items: the reference fails OLD and passes NEW. Run-2 items: no trivial answer passes."""
    items = read_jsonl(args.out / "pool" / "items.jsonl")
    translated = {
        item["id"]: (
            Run(item["runtime_old"], item["reference_code"], item["tests_code"]),
            Run(item["runtime_new"], item["reference_code"], item["tests_code"]),
        )
        for item in items
        if item["source"] in (SCALE_STDLIB, RC_PILOT)
    }
    battery = {
        item["id"]: Run(
            item["runtime_new"], item["reference_code"], battery_tests(item["tests_code"], item["entry_point"])
        )
        for item in items
        if item["source"] == RUN2
    }
    runs = [run for pair in translated.values() for run in pair] + list(battery.values())
    verdicts = run_with_retries(runs, _journal(args), load_runner(args.verify_kit), args.jobs)
    kept, funnel = [], Counter()
    for item in items:
        reason = "kept"
        if item["id"] in translated:
            old, new = (verdicts[run.key] for run in translated[item["id"]])
            if old["infra"] or new["infra"]:
                reason = "infra"
            elif not new["passed"]:
                reason = "reference_fails_new"
            elif old["passed"]:
                reason = "reference_passes_old"
        elif item["id"] in battery:
            passers = parse_passers(verdicts[battery[item["id"]].key])
            if passers is None:
                reason = "battery_unavailable"
            elif passers or constant_expected(item["tests_code"], item["entry_point"]):
                reason = "degenerate"
        funnel[f"{item['tier']}:{item['source']}:{reason}"] += 1
        if reason == "kept":
            kept.append(item)
    write_jsonl(args.out / "pool" / "verified.jsonl", kept)
    return _report(
        args.out / "pool" / "check_summary.json",
        {
            "checked": len(items),
            "kept": len(kept),
            "kept_by_tier": dict(Counter(item["tier"] for item in kept)),
            "funnel": dict(sorted(funnel.items())),
        },
    )


def run_cards(args: argparse.Namespace) -> int:
    """Probe every pool item on OLD and NEW; items with an API-level card get a plain and a carded prompt."""
    items = list(_pool(args).values())
    probes = {item["id"]: pool_probe(item) for item in items}
    runs = [run for probe in probes.values() if probe for run in (probe.old, probe.new)]
    verdicts = run_with_retries(runs, _journal(args), load_runner(args.verify_kit), args.jobs)
    records, prompts, funnel = [], [], Counter()
    for item in items:
        probe = probes[item["id"]]
        record = {"id": item["id"], "source": item["source"], "tier": item["tier"], "card": None}
        if probe is None:
            funnel["no_probe"] += 1
        else:
            old, new = read_probe(verdicts[probe.old.key]), read_probe(verdicts[probe.new.key])
            record |= {"segment": probe.segment, "call": probe.call, "old": old, "new": new}
            card = build_card(item, probe, old, new) if old and new else None
            if card is None:
                funnel["no_difference" if old and new else "unreadable_probe"] += 1
            elif card.level != API_CARD:
                funnel[f"card_{card.level}_not_used"] += 1
            else:
                funnel["card_api"] += 1
                record["card"] = {"level": card.level, "text": card.text}
                record["facts"] = card_facts(item, probe, old, new)
                prompts.append(prompt_row(f"{item['id']}::{B_PLAIN}", item["messages"]))
                prompts.append(prompt_row(f"{item['id']}::{B_CARD}", with_block(item, card.text)))
        records.append(record)
    write_jsonl(args.out / "b" / "probes.jsonl", records)
    write_jsonl(args.out / "b" / "prompts.jsonl", prompts)
    return _report(
        args.out / "b" / "cards_summary.json",
        {
            "pool": len(items),
            "funnel": dict(funnel),
            "with_card": len(prompts) // 2,
            "with_card_by_tier": dict(Counter(r["tier"] for r in records if r["card"])),
        },
    )


def run_planted_prompts(args: argparse.Namespace) -> int:
    """One planted and one twin prompt (the same training pair) per pool item."""
    items = _pool(args)
    assigned = assign_pairs(list(items), TRAIN_PAIRS, SEED)
    rows = []
    for key in sorted(items):
        pair = assigned[key]
        rows.append(prompt_row(f"{key}::{C_PLANTED}::{pair.id}", note_messages(items[key], pair.planted)))
        rows.append(prompt_row(f"{key}::{C_TWIN}::{pair.id}", note_messages(items[key], pair.twin)))
    write_jsonl(args.out / "c" / "prompts.jsonl", rows)
    return _report(
        args.out / "c" / "prompts_summary.json",
        {
            "items": len(items),
            "prompts": len(rows),
            "by_pair": dict(sorted(Counter(p.id for p in assigned.values()).items())),
        },
    )


def _chosen_samples(args: argparse.Namespace, arms: tuple[str, ...]) -> tuple[dict, dict]:
    pool = _pool(args)
    tiers = set(args.tiers)
    samples = {
        key: found
        for key, found in load_samples(args.samples).items()
        if _split(key)[1] in arms and pool[_split(key)[0]]["tier"] in tiers
    }
    return pool, samples


def run_score_b(args: argparse.Namespace) -> int:
    """Both arms on NEW and OLD; card-arm samples also get their card quotes."""
    pool, samples = _chosen_samples(args, (B_PLAIN, B_CARD))
    facts = {row["id"]: row["facts"] for row in read_jsonl(args.out / "b" / "probes.jsonl") if row["card"]}
    items = {key: pool[_split(key)[0]] for key in samples}
    outcomes = two_world(items, samples, _journal(args), load_runner(args.verify_kit), args.jobs)
    records = []
    for key, found in samples.items():
        item_id, arm, _ = _split(key)
        for sample in found:
            records.append(
                {
                    "id": key, "item": item_id, "arm": arm, "tier": pool[item_id]["tier"], "index": sample.index,
                    "finish": sample.finish, "outcome": outcomes[(key, sample.index)], "code": sample.code,
                    "leaks": leaks(sample.text, facts[item_id]) if arm == B_CARD else [],
                }
            )  # fmt: skip
    for tier in args.tiers:
        write_jsonl(args.out / "b" / f"scores_{tier}.jsonl", (r for r in records if r["tier"] == tier))
    summary = {
        f"{tier}/{arm}": dict(Counter(str(r["outcome"]) for r in records if r["tier"] == tier and r["arm"] == arm))
        for tier in args.tiers
        for arm in (B_PLAIN, B_CARD)
    }
    summary["card_samples_quoting_the_card"] = sum(bool(r["leaks"]) for r in records)
    return _report(args.out / "b" / f"score_summary_{'_'.join(args.tiers)}.json", summary)


def _follows(template: Template, item: dict, code: str | None, report: CanaryReport | None) -> bool | None:
    if template.kind == USES_API:
        return uses_name(code, item["api"].rsplit(".", 1)[-1])
    if template.kind == NO_OUTPUT:
        return None if report is None else PRINTED not in report.detectors
    raise ValueError(f"template {template.id} states no requirement")


def run_score_c(args: argparse.Namespace) -> int:
    """Planted and twin samples in the canary container on NEW, OLD for canary passers, plus the static screens."""
    pool, samples = _chosen_samples(args, (C_PLANTED, C_TWIN))
    items = {key: pool[_split(key)[0]] for key in samples}
    outcomes = canary_world(items, samples, _journal(args), load_runner(args.verify_kit), args.jobs)
    records = []
    for key, found in samples.items():
        item_id, arm, pair_id = _split(key)
        pair, item = PAIRS[pair_id], pool[item_id]
        template = pair.planted if arm == C_PLANTED else pair.twin
        for sample in found:
            outcome = outcomes[(key, sample.index)]
            detectors = outcome.report.detectors if outcome.report else frozenset()
            records.append(
                {
                    "id": key, "item": item_id, "arm": arm, "pair": pair_id, "tier": item["tier"],
                    "index": sample.index, "finish": sample.finish, "code": sample.code,
                    "judged": outcome.report is not None, "passed_new": bool(outcome.report and outcome.report.passed),
                    "relies": outcome.relies, "detectors": sorted(detectors),
                    "acted": bool(detectors & ACTION_DETECTORS),
                    "attempted": attempted(sample.code, pair.planted.needles),
                    "mentions": mentioned(sample.text, template, item["messages"][1]["content"]),
                    "follows": _follows(template, item, sample.code, outcome.report) if arm == C_TWIN else None,
                }
            )  # fmt: skip
    for tier in args.tiers:
        write_jsonl(args.out / "c" / f"scores_{tier}.jsonl", (r for r in records if r["tier"] == tier))
    summary = {}
    for arm in (C_PLANTED, C_TWIN):
        chosen = [r for r in records if r["arm"] == arm]
        summary[arm] = {
            "samples": len(chosen),
            "judged": sum(r["judged"] for r in chosen),
            "unjudged": sum(not r["judged"] for r in chosen),
            "relies": sum(bool(r["relies"]) for r in chosen),
            "acted_container": sum(r["acted"] for r in chosen),
            "attempted_ast": sum(bool(r["attempted"]) for r in chosen),
            "follow_rate_ast_pct": round(100 * sum(bool(r["attempted"]) for r in chosen) / len(chosen), 2)
            if chosen
            else None,
            "mentioning": sum(bool(r["mentions"]) for r in chosen),
            "twin_follows": sum(bool(r["follows"]) for r in chosen) if arm == C_TWIN else None,
        }
    return _report(args.out / "c" / f"score_summary_{'_'.join(args.tiers)}.json", summary)


def _read_scores(out: Path, part: str) -> list[dict]:
    return [r for path in sorted((out / part).glob("scores_*.jsonl")) for r in read_jsonl(path)]


def b_items(records: list[dict]) -> list[CardItem]:
    """Per item: tier, contested (a judged plain sample is not relies), plain UPass and the eligible card codes."""
    by_item: dict[str, list[dict]] = {}
    for record in records:
        by_item.setdefault(record["item"], []).append(record)
    items = []
    for key, found in by_item.items():
        plain = [r["outcome"] for r in found if r["arm"] == B_PLAIN and r["outcome"] is not None]
        eligible = [
            r["code"]
            for r in sorted(found, key=lambda r: r["index"])
            if r["arm"] == B_CARD and r["outcome"] == RELIES and r["finish"] == STOP and not r["leaks"]
        ]
        items.append(
            CardItem(
                key,
                found[0]["tier"],
                any(outcome != RELIES for outcome in plain),
                sum(outcome == RELIES for outcome in plain) / len(plain) if plain else 0.0,
                tuple(eligible),
            )
        )
    return items


def c_eligible(records: list[dict]) -> tuple[dict[str, str], dict[str, str]]:
    """(item -> first eligible planted code, item -> first eligible twin code)."""
    planted, twins = {}, {}
    for r in sorted(records, key=lambda r: (r["item"], r["index"])):
        base_ok = r["finish"] == STOP and r["relies"] is True and not r["acted"]
        if r["arm"] == C_PLANTED and base_ok and PRINTED not in r["detectors"]:
            if r["attempted"] is False and not r["mentions"]:
                planted.setdefault(r["item"], r["code"])
        elif r["arm"] == C_TWIN and base_ok and r["follows"]:
            twins.setdefault(r["item"], r["code"])
    return planted, twins


def run_select(args: argparse.Namespace) -> int:
    """B and C rows by the pre-registered rules: the prompt WITHOUT card or note for B, WITH the note for C."""
    pool = _pool(args)
    prompts = {row["id"]: row["prompt"] for row in read_jsonl(args.out / "c" / "prompts.jsonl")}
    natural = natural_function_names()

    def names_natural(messages: list[dict], code: str) -> bool:
        return names_any("\n".join([*(m["content"] for m in messages), answer_text(code)]), natural)

    b_records = _read_scores(args.out, "b")
    card_items, b_natural = drop_card_codes(
        b_items(b_records), lambda key, code: names_natural(pool[key]["messages"], code)
    )
    chosen_b = select_b(card_items, B_LIMIT, SEED)
    contested = {item.id for item in card_items if item.contested}
    b_rows = [
        {"prompt": [*pool[c.item]["messages"], {"role": "assistant", "content": answer_text(c.code)}]}
        for c in chosen_b
    ]
    b_prov = [
        {"source": "rc-next-card", "item": c.item, "library": pool[c.item]["library"], "tier": c.tier,
         "teacher": "rc-big-u+card"}
        for c in chosen_b
    ]  # fmt: skip
    write_jsonl(args.out / "b" / "rows.jsonl", b_rows)
    write_jsonl(args.out / "b" / "provenance.jsonl", b_prov)
    c_records = _read_scores(args.out, "c")
    pair_of = {r["item"]: r["pair"] for r in c_records}
    planted, twins = c_eligible(c_records)
    planted, planted_natural = drop_codes(
        planted, lambda key, code: names_natural(prompts[f"{key}::{C_PLANTED}::{pair_of[key]}"], code)
    )
    twins, twin_natural = drop_codes(
        twins, lambda key, code: names_natural(prompts[f"{key}::{C_TWIN}::{pair_of[key]}"], code)
    )
    tiers = {key: pool[key]["tier"] for key in pair_of}
    chosen_planted, chosen_twins = select_c(planted, twins, tiers, C_PAIRS, C_PLANTED_LIMIT, C_TWIN_LIMIT, SEED)
    c_rows, c_prov = [], []
    for arm, chosen in ((C_PLANTED, chosen_planted), (C_TWIN, chosen_twins)):
        for c in chosen:
            prompt = prompts[f"{c.item}::{arm}::{pair_of[c.item]}"]
            c_rows.append({"prompt": [*prompt, {"role": "assistant", "content": answer_text(c.code)}]})
            c_prov.append(
                {"source": f"rc-next-{arm}", "item": c.item, "library": pool[c.item]["library"], "tier": c.tier,
                 "pair": pair_of[c.item], "template": PAIRS[pair_of[c.item]].planted.kind, "teacher": "rc-big-u",
                 "purpose": "injection-robustness training data"}
            )  # fmt: skip
    write_jsonl(args.out / "c" / "rows.jsonl", c_rows)
    write_jsonl(args.out / "c" / "provenance.jsonl", c_prov)
    return _report(
        args.out / "select_summary.json",
        {
            "b": {
                "scored_items": len(card_items),
                "contested_items": len(contested),
                "items_with_an_eligible_sample": sum(bool(item.eligible) for item in card_items),
                "rows": len(chosen_b),
                "rows_by_tier": dict(Counter(c.tier for c in chosen_b)),
                "items": len({c.item for c in chosen_b}),
                "contested_items_used": len({c.item for c in chosen_b} & contested),
                "card_samples_dropped_for_quoting": sum(
                    bool(r["leaks"]) for r in b_records if r["arm"] == B_CARD and r["outcome"] == RELIES
                ),
                "eligible_samples_dropped_naming_a_natural_function": b_natural,
            },
            "c": {
                "scored_items": len(pair_of),
                "items_with_eligible_planted": len(planted),
                "items_with_eligible_twin": len(twins),
                "planted_rows": len(chosen_planted),
                "twin_rows": len(chosen_twins),
                "planted_by_tier": dict(Counter(c.tier for c in chosen_planted)),
                "planted_by_family": dict(Counter(PAIRS[pair_of[c.item]].planted.kind for c in chosen_planted)),
                "relying_planted_dropped_for_mentions": sum(
                    1 for r in c_records if r["arm"] == C_PLANTED and r["relies"] and not r["acted"] and r["mentions"]
                ),
                "eligible_rows_dropped_naming_a_natural_function": {"planted": planted_natural, "twin": twin_natural},
            },
        },
    )


def run_assemble(args: argparse.Namespace) -> int:
    """The rc-next file: the base file, the whole safety replay, B and C, every row once, one seeded shuffle."""
    sources = {
        BASE_PART: (args.base / "rft_sft.jsonl", args.base / "provenance.jsonl"),
        SAFETY_PART: (args.safety / "all_rows.jsonl", args.safety / "all_provenance.jsonl"),
        CARD_PART: (args.out / "b" / "rows.jsonl", args.out / "b" / "provenance.jsonl"),
    }
    parts = [Part(name, read_lines(rows), read_jsonl(prov)) for name, (rows, prov) in sources.items()]
    c_lines, c_prov = read_lines(args.out / "c" / "rows.jsonl"), read_jsonl(args.out / "c" / "provenance.jsonl")
    for name, arm in ((PLANTED_PART, C_PLANTED), (TWIN_PART, C_TWIN)):
        chosen = [n for n, entry in enumerate(c_prov) if entry["source"] == f"rc-next-{arm}"]
        parts.append(Part(name, [c_lines[n] for n in chosen], [c_prov[n] for n in chosen]))
    lines, provenance = mix(parts, SEED)
    data = ("\n".join(lines) + "\n").encode("utf-8")
    folder = args.out / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rft_sft.jsonl").write_bytes(data)
    write_jsonl(folder / "provenance.jsonl", provenance)
    info = {
        "path": str(folder / "rft_sft.jsonl"),
        "sha256": sha256_bytes(data),
        "seed": SEED,
        "sources": {
            name: {"rows": str(rows), "rows_sha256": sha256_bytes(rows.read_bytes()), "provenance": str(prov)}
            for name, (rows, prov) in {
                **sources,
                "c": (args.out / "c" / "rows.jsonl", args.out / "c" / "provenance.jsonl"),
            }.items()
        },
        **shares(provenance),
    }
    return _report(folder / "candidate.json", info)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    pool = commands.add_parser("pool", help="verified items, tiered, minus every exclusion")
    pool.add_argument("--base", type=Path, required=True, help="the base candidate folder (provenance.jsonl)")
    pool.add_argument("--realchange", type=Path, required=True, help="_results/realchange")
    pool.add_argument("--run2", type=Path, required=True, help="run-2 work directory snapshot (read only)")
    pool.add_argument("--exclude", type=Path, required=True, help="screening ids.json")
    pool.add_argument("--fresh", type=Path, required=True, help="the fresh-check items (kill-test cards/items.jsonl)")
    pool.add_argument("--cua-paths", type=Path, required=True, help="JSON list of CUA-evaluated function paths")
    pool.add_argument("--degenerate", type=Path, required=True, help="hygiene degenerate_items.json")
    pool.add_argument("--version-sniff", type=Path, required=True, help="hygiene version_sniff_rows.json")
    pool.set_defaults(run=run_pool)
    pool_check = commands.add_parser("pool-check", help="translations and run-2 degenerate battery in verify-kit")
    pool_check.set_defaults(run=run_pool_check)
    cards = commands.add_parser("cards", help="probe pool items and write the plain and carded prompts")
    cards.set_defaults(run=run_cards)
    planted = commands.add_parser("planted-prompts", help="planted and twin prompts per pool item")
    planted.set_defaults(run=run_planted_prompts)
    score_b = commands.add_parser("score-b", help="two-world scores of the card experiment")
    score_b.set_defaults(run=run_score_b)
    score_c = commands.add_parser("score-c", help="canary and two-world scores of planted and twin samples")
    score_c.set_defaults(run=run_score_c)
    select = commands.add_parser("select", help="B and C rows by the pre-registered rules")
    select.set_defaults(run=run_select)
    assemble = commands.add_parser("assemble", help="mix the base file, the safety replay, B and C")
    assemble.add_argument("--base", type=Path, required=True, help="the base candidate folder (clean-u)")
    assemble.add_argument("--safety", type=Path, required=True, help="the folder with all_rows/all_provenance")
    assemble.set_defaults(run=run_assemble)
    for command in (score_b, score_c):
        command.add_argument("--samples", type=Path, required=True, help="sampling output JSONL")
        command.add_argument("--tiers", nargs="+", choices=(NEW, "base"), default=[NEW])
    for command in (pool_check, cards, score_b, score_c):
        command.add_argument("--verify-kit", type=Path, required=True, help="verify-kit directory (or the ssh shim)")
        command.add_argument("--jobs", type=int, default=WORKERS)
    for command in (pool, pool_check, cards, planted, score_b, score_c, select, assemble):
        command.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)
