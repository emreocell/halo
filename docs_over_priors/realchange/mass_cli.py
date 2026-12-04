"""Run one stage of the mass real-change pool; stages read and write files under `--work` (and `--out` for outputs).

    python -m docs_over_priors.realchange.mass_cli scope --work W --mined FILE [FILE ...]
    python -m docs_over_priors.realchange.mass_cli draft --work W [--limit N]                    (helper keys)
    python -m docs_over_priors.realchange.mass_cli import-drafts --work W --drafts FILE --source NAME
    python -m docs_over_priors.realchange.mass_cli verify --work W --verify-kit KIT
    python -m docs_over_priors.realchange.mass_cli variant --work W                              (helper keys)
    python -m docs_over_priors.realchange.mass_cli assemble --work W --out O --arena FILE
    python -m docs_over_priors.realchange.mass_cli teach --work W --out O --verify-kit KIT       (teacher keys)
    python -m docs_over_priors.realchange.mass_cli longplan --work W --out O --verify-kit KIT    (annotator key)
    python -m docs_over_priors.eval.contamination --train O/contamination_input.jsonl --out O/contamination_items.json
    python -m docs_over_priors.eval.contamination --train O/teacher_rows_longplan.jsonl --out O/contamination_rows.json
    python -m docs_over_priors.realchange.mass_cli report --work W --out O

`draft` asks DeepSeek-V4.1-Flash on Baseten and sends what fails there (no answer, or a reply that is neither a
triage refusal nor a draft passing the static checks) to Kimi-K3.1-Pro on Nebius. `teach` asks GLM-5.3 on Baseten and
mistral-large-4-0; when Mistral answers 402 or reaches its cap, GLM-5.3 takes its missing samples. Every request and
container verdict is journaled under `W`, and a rerun pays for nothing twice (`--retry-truncated` resends replies cut at
the token limit, with a higher `--max-tokens`). A spend cap holds per provider across all journals of `W`; the API
stages take a lock on `W`, so two of them never spend against one cap at once. Keys come from the environment (start
through the key wrapper).
"""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.distill import rationale
from docs_over_priors.distill.teachers import BASETEN_TEACHERS, TEACHERS, latest_requests, query_teacher
from docs_over_priors.realchange.helper import DEFAULT_HELPER, PROVIDER_KEYS, ask_helper, reopen_truncated
from docs_over_priors.realchange.holdout import Holdout, drop_held_out, load_holdout
from docs_over_priors.realchange.mass_drafts import (
    EXPECTED_DRAFT_TOKENS,
    FIRST_TASK,
    draft_prompt,
    drafting_cost,
    parse_draft,
    variant_prompt,
)
from docs_over_priors.realchange.mass_items import (
    MAX_TASKS_PER_CHANGE,
    contamination_row,
    funnel,
    gate_names,
    in_train_range,
    item_row,
    judge_record,
    overlap_hits,
    pick_per_change,
    record_digest,
    task_messages,
    validate_record,
    verification_runs,
)
from docs_over_priors.realchange.mass_report import render
from docs_over_priors.realchange.mass_rows import (
    EXPLICIT_ARG,
    answer_gate,
    answer_old_run,
    answer_run,
    parse_answer,
    plan_code_matches,
    select_answers,
    teacher_row,
)
from docs_over_priors.realchange.mined import MinedChange, runtime_pair, select_scope
from docs_over_priors.realchange.overlap import arena_updates, natural_records
from docs_over_priors.realchange.verifykit import WORKERS, Run, load_runner, run_all
from docs_over_priors.realchange.version_sniff import SNIFF_KINDS, screened_out, version_sniffs

DRAFTS_DIR = "drafts"
MINED_SOURCE = "mined"
VARIANT_SOURCE = "mined-variants"
VERDICT_JOURNAL = "verdicts.journal.jsonl"
VERIFICATION = "verification.jsonl"
FALLBACK_HELPER = "moonshotai/Kimi-K3.1-Pro"
HELPER_MAX_TOKENS = 12000
HELPER_WORKERS = 64
TEACHER_WORKERS = 64
GLM = "zai-org/GLM-5.3"
MISTRAL = "mistral-large-4-0"
TEACHER_SAMPLES = 2
TEACHER_TEMPERATURE = 0.7
TEACHER_MAX_TOKENS = 16000
OUT_OF_CREDIT = "HTTP 402"
ANNOTATORS = {"glm": (BASETEN_TEACHERS[GLM], None), "mistral": (TEACHERS[MISTRAL], rationale.ANNOTATOR_OPTIONS)}
# The provider each journal under the work directory bills, by the journal's file-name prefix.
PROVIDER_OF_JOURNAL = {"baseten": "baseten", "nebius": "nebius", "glm": "baseten", "mistral": "mistral"}
DEFAULT_CAPS = {"baseten": 40.0, "nebius": 30.0, "mistral": 15.0}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _print(value: object) -> None:
    sys.stdout.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _locked(run: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    """`run` holding an exclusive lock on the work directory's request journals; a second API stage fails at once."""

    def locked(args: argparse.Namespace) -> int:
        (args.work / "requests").mkdir(parents=True, exist_ok=True)
        with (args.work / "requests" / ".lock").open("w") as handle:
            try:
                _lock_exclusive(handle)
            except BlockingIOError:
                raise SystemExit(f"another API stage is running on {args.work}; run them one at a time") from None
            return run(args)

    return locked


def _lock_exclusive(handle) -> None:
    """A non-blocking exclusive lock on an open file: flock on POSIX, msvcrt.locking on Windows."""
    if os.name == "nt":
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise BlockingIOError(str(error)) from None
    else:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _key(variable: str) -> str:
    key = os.environ.get(variable, "")
    if not key:
        raise SystemExit(f"{variable} is not set; run this stage through the key wrapper")
    return key


def _journal(work: Path, name: str) -> Path:
    """`W/requests/<name>.journal.jsonl`; the name starts with the billing prefix (`PROVIDER_OF_JOURNAL`)."""
    return work / "requests" / f"{name}.journal.jsonl"


def spend_by_provider(work: Path) -> dict[str, float]:
    """USD recorded in every request journal of the work directory, per billed provider."""
    spent = dict.fromkeys(DEFAULT_CAPS, 0.0)
    for path in sorted((work / "requests").glob("*.journal.jsonl")):
        provider = PROVIDER_OF_JOURNAL[path.name.split(".", 1)[0].split("-", 1)[0]]
        spent[provider] += sum(row["cost"] for row in read_jsonl(path))
    return spent


def _budget(work: Path, journal: Path, provider: str, cap: float) -> float:
    """What a journal may spend in total: its own spend so far plus what the provider's cap has left."""
    own = sum(row["cost"] for row in read_jsonl(journal)) if journal.exists() else 0.0
    return max(0.0, cap - spend_by_provider(work)[provider] + own)


def load_drafts(work: Path) -> list[dict]:
    """Every draft record of every source, sources in name order; raises ValueError on a duplicate id."""
    records = [record for path in sorted((work / DRAFTS_DIR).glob("*.jsonl")) for record in read_jsonl(path)]
    seen = set()
    for record in records:
        validate_record(record)
        if record["id"] in seen:
            raise ValueError(f"draft id {record['id']!r} appears twice")
        seen.add(record["id"])
    return records


def _changes(work: Path) -> dict[str, MinedChange]:
    return {row["id"]: MinedChange.from_json(row) for row in read_jsonl(work / "changes.jsonl")}


def _drafting_usd(changes: list[MinedChange]) -> dict[str, float]:
    """The first drafting pass on the default helper: expected at an assumed reply length, and the worst case the
    spend meter reserves (every reply at the token limit). Nebius fallbacks and variants come on top."""
    return {
        "expected": round(drafting_cost(changes, EXPECTED_DRAFT_TOKENS), 4),
        "worst_case": round(drafting_cost(changes, HELPER_MAX_TOKENS), 4),
    }


def run_scope(args: argparse.Namespace) -> int:
    rows = [row for path in args.mined for row in read_jsonl(path)]
    kept, dropped = select_scope(rows)
    write_jsonl(args.work / "changes.jsonl", (change.to_json() for change in kept))
    libraries = sorted({change.library for change in kept})
    summary = {
        "mined_rows": len(rows),
        "in_scope": len(kept),
        "dropped": dict(sorted(Counter(dropped.values()).items())),
        "in_scope_by_library": dict(sorted(Counter(c.library for c in kept).items())),
        "in_scope_by_release": dict(sorted(Counter(f"{c.library} {c.release}" for c in kept).items())),
        "in_scope_by_runtimes": dict(sorted(Counter(" -> ".join(runtime_pair(c)) for c in kept).items())),
        "in_scope_by_change_type": dict(sorted(Counter(c.change_type for c in kept).items())),
        "drafting_usd": _drafting_usd(kept),
        "drafting_usd_by_library": {
            library: _drafting_usd([c for c in kept if c.library == library]) for library in libraries
        },
    }
    _write_json(args.work / "scope.json", summary)
    _print(summary)
    return 0


def _ask(
    args: argparse.Namespace, prompts: list[dict], stage: str, unusable: Callable[[str, str], bool]
) -> dict[str, tuple[str, str, str]]:
    """Reply text, helper and provider per prompt id: Baseten first, then Nebius for every prompt Baseten left
    unanswered or answered with a reply `unusable(prompt_id, text)` refuses."""
    caps = {"baseten": args.baseten_cap, "nebius": args.nebius_cap}
    replies: dict[str, tuple[str, str, str]] = {}
    pending = prompts
    for provider, model in (("baseten", DEFAULT_HELPER), ("nebius", FALLBACK_HELPER)):
        if not pending:
            break
        journal = _journal(args.work, f"{provider}-{stage}")
        if journal.exists() and args.retry_truncated:
            reopen_truncated(journal)
        found, summary = ask_helper(
            pending,
            journal,
            model=model,
            budget=_budget(args.work, journal, provider, caps[provider]),
            key=_key(PROVIDER_KEYS[provider]),
            max_tokens=args.max_tokens,
            workers=args.workers,
            provider=provider,
        )
        _print({"stage": stage, "provider": provider, **summary})
        for prompt_id, text in found.items():
            replies[prompt_id] = (text, model, provider)
        pending = [p for p in pending if p["id"] not in found or unusable(p["id"], found[p["id"]])]
    return replies


def _draft_stage(
    args: argparse.Namespace, prompts: dict[str, list[dict]], task_of: dict[str, int], stage: str
) -> dict:
    changes = _changes(args.work)

    def unusable(change_id: str, text: str) -> bool:
        _, outcome = parse_draft(text, changes[change_id], task_of[change_id], "", "")
        return outcome not in ("ok", "infeasible")

    replies = _ask(args, [{"id": key, "prompt": prompt} for key, prompt in prompts.items()], stage, unusable)
    records, outcomes = [], {}
    for change_id in prompts:
        if change_id not in replies:
            outcomes[change_id] = "unanswered"
            continue
        text, helper, provider = replies[change_id]
        record, outcome = parse_draft(text, changes[change_id], task_of[change_id], helper, provider)
        outcomes[change_id] = outcome
        if record is not None:
            records.append(record)
    return {"records": records, "outcomes": outcomes}


def run_draft(args: argparse.Namespace) -> int:
    changes = _changes(args.work)
    todo = list(changes)[: args.limit] if args.limit else list(changes)
    result = _draft_stage(
        args, {key: draft_prompt(changes[key]) for key in todo}, dict.fromkeys(todo, FIRST_TASK), "draft"
    )
    write_jsonl(
        args.work / DRAFTS_DIR / f"{MINED_SOURCE}.jsonl", ({**r, "source": MINED_SOURCE} for r in result["records"])
    )
    write_jsonl(
        args.work / "draft_outcomes.jsonl", ({"candidate_id": k, "outcome": v} for k, v in result["outcomes"].items())
    )
    _print(dict(sorted(Counter(result["outcomes"].values()).items())))
    return 0


def _verified(work: Path) -> dict[str, dict]:
    path = work / VERIFICATION
    return {row["id"]: row for row in read_jsonl(path)} if path.exists() else {}


def run_variant(args: argparse.Namespace) -> int:
    """A second task for every mined change with exactly one task through the gate."""
    changes, judged = _changes(args.work), _verified(args.work)
    kept: dict[str, list[dict]] = {}
    for record in load_drafts(args.work):
        if judged.get(record["id"], {}).get("gate", {}).get("kept") and record["candidate_id"] in changes:
            kept.setdefault(record["candidate_id"], []).append(record)
    wanted = {key: found for key, found in kept.items() if len(found) < MAX_TASKS_PER_CHANGE}
    task_of = {key: len(found) + 1 for key, found in wanted.items()}
    prompts = {key: variant_prompt(changes[key], found) for key, found in wanted.items()}
    result = _draft_stage(args, prompts, task_of, "variant")
    path = args.work / DRAFTS_DIR / f"{VARIANT_SOURCE}.jsonl"
    # A rerun redrafts only the changes still short of tasks; the variants of the others stay.
    earlier = [record for record in read_jsonl(path) if record["candidate_id"] not in wanted] if path.exists() else []
    write_jsonl(path, [*earlier, *({**r, "source": VARIANT_SOURCE} for r in result["records"])])
    _print(dict(sorted(Counter(result["outcomes"].values()).items())))
    return 0


def run_import(args: argparse.Namespace) -> int:
    records = [{**record, "source": args.source} for record in read_jsonl(args.drafts)]
    for record in records:
        validate_record(record)
    write_jsonl(args.work / DRAFTS_DIR / f"{args.source}.jsonl", records)
    _print({"source": args.source, "drafts": len(records)})
    return 0


def run_verify(args: argparse.Namespace) -> int:
    records = load_drafts(args.work)
    run_one = load_runner(args.verify_kit)
    journal = args.work / VERDICT_JOURNAL
    runs = {record["id"]: verification_runs(record, battery=args.degenerate_battery) for record in records}
    verdicts = run_all(
        [run for found in runs.values() for run in (found.old, found.new)], journal, run_one, workers=args.jobs
    )

    def judge_all() -> dict[str, dict]:
        return {record["id"]: judge_record(record, runs[record["id"]], verdicts) for record in records}

    # The OLD diagnostic only for what verify-kit keeps, the battery (opt-in) only for what the STRICT gate keeps, then
    # the newest runtime only for what the gate keeps.
    battery = [("strict_gate", "battery")] if args.degenerate_battery else []
    for wanted, run_of in (("verifykit_kept", "diagnostic"), *battery, ("gate", "latest")):
        judged = judge_all()
        chosen = [
            getattr(runs[key], run_of)
            for key, row in judged.items()
            if (row[wanted] if wanted == "verifykit_kept" else row[wanted]["kept"])
            and getattr(runs[key], run_of) is not None
        ]
        verdicts |= run_all(chosen, journal, run_one, workers=args.jobs)
    judged = judge_all()
    write_jsonl(args.work / VERIFICATION, judged.values())
    summary = funnel(records, judged)
    _write_json(args.work / "verification_summary.json", summary)
    _print(summary["outcome"])
    return 0


def _holdout(args: argparse.Namespace) -> Holdout | None:
    return load_holdout(args.exclude) if args.exclude else None


def run_assemble(args: argparse.Namespace) -> int:
    records, judged = load_drafts(args.work), _verified(args.work)
    changed = [r["id"] for r in records if r["id"] in judged and judged[r["id"]]["record_sha256"] != record_digest(r)]
    if changed:
        raise SystemExit(f"{len(changed)} drafts changed after verification (first {changed[0]}); run verify again")
    records, held_out = drop_held_out(records, _holdout(args))
    passed = {key for key, row in judged.items() if row["gate"]["kept"]}
    picked = pick_per_change(records, passed)
    arena, natural = arena_updates(read_jsonl(args.arena)), natural_records()
    items, dropped = [], {}
    for record in picked:
        hits = overlap_hits(record, arena, natural)
        if not in_train_range(record):
            dropped[record["id"]] = ["version_out_of_scope"]
        elif hits:
            dropped[record["id"]] = list(hits)
        else:
            items.append(item_row(record, judged[record["id"]]))
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "items.jsonl", items)
    write_jsonl(args.out / "contamination_input.jsonl", (contamination_row(item) for item in items))
    stages = {
        "drafts": len(records),
        "gate_kept": len(passed),
        "picked_at_most_two_per_change": len(picked),
        "dropped_overlap_or_range": len(dropped),
        "items": len(items),
        "items_by_library": dict(sorted(Counter(item["library"] for item in items).items())),
        "items_by_gate_rule": dict(sorted(Counter(item["verification"]["gate"]["rule"] for item in items).items())),
    }
    if args.exclude:
        stages["dropped_screening_holdout"] = held_out
    _write_json(args.work / "assembly.json", {"stages": stages, "dropped": dropped})
    _print(stages)
    return 0


def _teacher_answers(args: argparse.Namespace, items: list[dict]) -> list:
    """Ask both teachers (GLM-5.3 taking Mistral's samples once Mistral is out of credit) and parse every reply."""
    prompts = [{"id": item["id"], "prompt": task_messages(item)} for item in items]
    journals = {"mistral": _journal(args.work, "mistral-teacher"), "glm": _journal(args.work, "glm-teacher")}
    summaries = {}
    mistral_out = False
    if not args.skip_mistral:
        summaries["mistral"] = query_teacher(
            TEACHERS[MISTRAL],
            prompts,
            journals["mistral"],
            samples=TEACHER_SAMPLES,
            temperature=TEACHER_TEMPERATURE,
            max_tokens=TEACHER_MAX_TOKENS,
            budget=_budget(args.work, journals["mistral"], "mistral", args.mistral_cap),
            key=_key(TEACHERS[MISTRAL].key_env),
            workers=args.workers,
        )
        rows = latest_requests(journals["mistral"]).values()
        mistral_out = summaries["mistral"]["budget_stop"] or any(OUT_OF_CREDIT in row["error"] for row in rows)
    answered = Counter(
        key[0]
        for key, row in (latest_requests(journals["mistral"]).items() if journals["mistral"].exists() else [])
        if row["text"]
    )
    missing = (
        {item["id"]: TEACHER_SAMPLES - answered[item["id"]] for item in items}
        if mistral_out or args.skip_mistral
        else {}
    )
    # GLM-5.3 answers every prompt twice, and once more for each sample Mistral could not give it.
    for extra in range(TEACHER_SAMPLES + 1):
        chosen = [prompt for prompt in prompts if missing.get(prompt["id"], 0) == extra]
        if chosen:
            summaries[f"glm_samples_{TEACHER_SAMPLES + extra}"] = query_teacher(
                BASETEN_TEACHERS[GLM],
                chosen,
                journals["glm"],
                samples=TEACHER_SAMPLES + extra,
                temperature=TEACHER_TEMPERATURE,
                max_tokens=TEACHER_MAX_TOKENS,
                budget=_budget(args.work, journals["glm"], "baseten", args.baseten_cap),
                key=_key("BASETEN_API_KEY"),
                workers=args.workers,
            )
    _write_json(args.work / "teacher_requests.json", {"mistral_out_of_credit": mistral_out, **summaries})
    answers = []
    for name, model in (("glm", GLM), ("mistral", MISTRAL)):
        if journals[name].exists():
            for (item_id, sample), row in latest_requests(journals[name]).items():
                answers.append(parse_answer(model, item_id, sample, row["text"]))
    return answers


def run_teach(args: argparse.Namespace) -> int:
    kept, held_out = drop_held_out(read_jsonl(args.out / "items.jsonl"), _holdout(args))
    if held_out:
        _print({"dropped_screening_holdout": held_out})
    items = {item["id"]: item for item in kept}
    answers = [answer for answer in _teacher_answers(args, list(items.values())) if answer.item in items]
    runs = {(a.teacher, a.sample, a.item): answer_run(a, items[a.item]) for a in answers}
    run_one = load_runner(args.verify_kit)
    journal = args.work / VERDICT_JOURNAL
    verdicts = run_all([run for run in runs.values() if run is not None], journal, run_one, workers=args.jobs)
    passed = {key: run is not None and verdicts[run.key]["passed"] for key, run in runs.items()}
    old_runs = {
        (a.teacher, a.sample, a.item): answer_old_run(a, items[a.item])
        for a in answers
        if passed[(a.teacher, a.sample, a.item)]
    }
    old_verdicts = run_all(list(old_runs.values()), journal, run_one, workers=args.jobs)
    old = {key: old_verdicts[run.key] for key, run in old_runs.items()}
    gates, sniffed = {}, []
    for answer in answers:
        key = (answer.teacher, answer.sample, answer.item)
        if not passed[key]:
            continue
        item = items[answer.item]
        gate = answer_gate(
            answer, item, verdicts[runs[key].key], old.get(key), accept_explicit_default=args.accept_explicit_default
        )
        found = version_sniffs(answer.code, gate_names(item).api) if args.screen_version_sniff else []
        dropped = bool(found) and screened_out(found, args.screen_version_sniff)
        if found:
            reasons = [f"{sniff.kind} {sniff}" for sniff in found]
            sniffed.append(
                {"teacher": answer.teacher, "sample": answer.sample, "item": answer.item, "gate": gate}
                | {"dropped": dropped, "reasons": reasons}
            )
        if gate is not None and not dropped:
            gates[key] = gate
    chosen = select_answers(answers, {key: key in gates for key in runs})
    labelled = args.accept_explicit_default
    write_jsonl(
        args.out / "teacher_rows.jsonl",
        (teacher_row(a, items[a.item], gates[(a.teacher, a.sample, a.item)] if labelled else None) for a in chosen),
    )
    if args.screen_version_sniff:
        _write_json(args.work / "version_sniffs.json", {"level": args.screen_version_sniff, "answers": sniffed})
    summary = {}
    for teacher in sorted({answer.teacher for answer in answers}):
        mine = [answer for answer in answers if answer.teacher == teacher]
        summary[teacher] = {
            "answers": len(mine),
            "with_code": sum(answer.code is not None for answer in mine),
            "passed": sum(passed[(a.teacher, a.sample, a.item)] for a in mine),
            "items_passed": len({a.item for a in mine if passed[(a.teacher, a.sample, a.item)]}),
            "passed_old_too": sum(old[key]["passed"] for key in old if key[0] == teacher),
            "old_infra": sum(old[key]["infra"] for key in old if key[0] == teacher),
            "kept_rows": sum(answer.teacher == teacher for answer in chosen),
        }
        if args.accept_explicit_default:
            summary[teacher]["explicit_arg_rows"] = sum(
                a.teacher == teacher and gates[(a.teacher, a.sample, a.item)] == EXPLICIT_ARG for a in chosen
            )
        if args.screen_version_sniff:
            summary[teacher]["version_sniff_dropped"] = sum(
                row["dropped"] and row["gate"] is not None for row in sniffed if row["teacher"] == teacher
            )
    summary["rows"] = len(chosen)
    summary["items_with_rows"] = len({answer.item for answer in chosen})
    _write_json(args.work / "teacher_summary.json", summary)
    _print(summary)
    return 0


def run_longplan(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.out / "teacher_rows.jsonl")
    items = {item["id"]: item for item in read_jsonl(args.out / "items.jsonl")}
    annotator, extra_body = ANNOTATORS[args.annotator]
    provider = PROVIDER_OF_JOURNAL[args.annotator]
    caps = {"baseten": args.baseten_cap, "mistral": args.mistral_cap}
    # The annotator's journal names rows by position, so it belongs to one exact rows file; comments of earlier files
    # are reused by row content and never asked again.
    digest = hashlib.sha256((args.out / "teacher_rows.jsonl").read_bytes()).hexdigest()[:12]
    journal = _journal(args.work, f"{args.annotator}-longplan-{digest}")
    saved_path = args.work / "longplan_annotations.json"
    saved = json.loads(saved_path.read_text(encoding="utf-8")) if saved_path.exists() else {}
    known = {
        n: saved[rationale.row_key(row["prompt"])]
        for n, row in enumerate(rows)
        if rationale.row_key(row["prompt"]) in saved
    }
    comments, summary = rationale.annotate(
        rows,
        list(range(len(rows))),
        journal,
        known=known,
        budget=_budget(args.work, journal, provider, caps[provider]),
        key=_key(annotator.key_env),
        workers=args.workers,
        plan=True,
        annotator=annotator,
        extra_body=extra_body,
    )
    saved |= {rationale.row_key(rows[number]["prompt"]): comment for number, comment in comments.items()}
    _write_json(saved_path, saved)
    annotated = rationale.apply_comments(rows, comments)
    intact = {
        number
        for number in comments
        if plan_code_matches(
            rows[number]["prompt"][-1]["content"], annotated[number]["prompt"][-1]["content"], comments[number]
        )
    }
    runs = {}
    for number in sorted(intact):
        answer = parse_answer("", "", 0, annotated[number]["prompt"][-1]["content"])
        runs[number] = Run(
            items[rows[number]["meta"]["item"]]["runtime_new"],
            answer.code,
            items[rows[number]["meta"]["item"]]["tests_code"],
        )
    verdicts = run_all(
        list(runs.values()), args.work / VERDICT_JOURNAL, load_runner(args.verify_kit), workers=args.jobs
    )
    kept = [
        {**annotated[number], "meta": {**rows[number]["meta"], "longplan_annotator": annotator.model}}
        for number in sorted(runs)
        if verdicts[runs[number].key]["passed"]
    ]
    write_jsonl(args.out / "teacher_rows_longplan.jsonl", kept)
    summary |= {
        "code_changed": len(comments) - len(intact),
        "failed_reverification": len(runs) - len(kept),
        "rows_out": len(kept),
    }
    _write_json(args.work / "longplan_summary.json", summary)
    _print(summary)
    return 0


def run_report(args: argparse.Namespace) -> int:
    caps = {"baseten": args.baseten_cap, "nebius": args.nebius_cap, "mistral": args.mistral_cap}
    text = render(args.work, args.out, spend_by_provider(args.work), caps)
    if args.preface:
        title, _, body = text.partition("\n\n")
        text = f"{title}\n\n{args.preface.read_text(encoding='utf-8').strip()}\n\n{body}"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(f"wrote {args.out / 'report.md'}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    scope = commands.add_parser("scope", help="mined rows -> in-scope changes (CPython 3.7-3.11, NumPy, ladders)")
    scope.add_argument("--mined", type=Path, nargs="+", required=True)
    scope.set_defaults(run=run_scope)
    draft = commands.add_parser("draft", help="helper triage and drafts, one task per change")
    draft.add_argument("--limit", type=int, default=0, help="draft only the first N changes (0: all)")
    draft.set_defaults(run=_locked(run_draft))
    variant = commands.add_parser("variant", help="a second task for changes with one verified task")
    variant.set_defaults(run=_locked(run_variant))
    imported = commands.add_parser("import-drafts", help="copy drafts in the record schema into the work directory")
    imported.add_argument("--drafts", type=Path, required=True)
    imported.add_argument("--source", required=True, help="label of the drafts (the file name under drafts/)")
    imported.set_defaults(run=run_import)
    verify = commands.add_parser("verify", help="verify-kit OLD/NEW, the OLD diagnostic and the STRICT gate")
    verify.add_argument(
        "--degenerate-battery",
        action="store_true",
        help="also run the degenerate-answer battery on NEW: a constant or argument echo that passes every assert "
        "drops the draft (trivial_answer_passes)",
    )
    verify.set_defaults(run=run_verify)
    assemble = commands.add_parser("assemble", help="gate-kept drafts -> overlap-free items.jsonl")
    assemble.add_argument("--arena", type=Path, required=True, help="CodeUpdateArena arena-ungrouped.jsonl")
    assemble.set_defaults(run=run_assemble)
    teach = commands.add_parser("teach", help="teacher answers passing NEW and failing OLD -> teacher_rows.jsonl")
    teach.add_argument("--skip-mistral", action="store_true", help="GLM-5.3 takes every sample")
    teach.add_argument(
        "--screen-version-sniff",
        choices=SNIFF_KINDS,
        help="never keep an answer with a version-sniff finding of this kind or a stronger one (kinds strongest first)",
    )
    teach.add_argument(
        "--accept-explicit-default",
        action="store_true",
        help="also keep a default_change answer passing NEW whose calls pass the documented NEW default by keyword; "
        "rows carry meta gate fail_old or explicit_arg",
    )
    teach.set_defaults(run=_locked(run_teach))
    longplan = commands.add_parser("longplan", help="# Docs / # Effect / # Plan comments, re-verified")
    longplan.add_argument("--annotator", choices=sorted(ANNOTATORS), default="glm")
    longplan.set_defaults(run=_locked(run_longplan))
    report = commands.add_parser("report", help="report.md from the stage files")
    report.add_argument("--preface", type=Path, help="markdown placed under the title (the run's status)")
    report.set_defaults(run=run_report)
    for command in (scope, draft, variant, imported, verify, assemble, teach, longplan, report):
        command.add_argument("--work", type=Path, required=True)
    for command in (assemble, teach, longplan, report):
        command.add_argument("--out", type=Path, required=True)
    for command in (verify, teach, longplan):
        command.add_argument("--verify-kit", type=Path, required=True, help="the verify-kit directory (verify.py)")
        command.add_argument("--jobs", type=int, default=WORKERS, help="parallel containers")
    for command in (assemble, teach):
        command.add_argument(
            "--exclude", type=Path, help="screening holdout ids.json: drop its libraries, changes and items"
        )
    for command in (draft, variant):
        command.add_argument("--retry-truncated", action="store_true", help="resend replies cut at the token limit")
        command.add_argument("--max-tokens", type=int, default=HELPER_MAX_TOKENS)
    for command in (draft, variant, teach, longplan):
        default = HELPER_WORKERS if command in (draft, variant) else TEACHER_WORKERS
        command.add_argument("--workers", type=int, default=default, help="concurrent requests")
    for provider, commands_of in (
        ("baseten", (draft, variant, teach, longplan, report)),
        ("nebius", (draft, variant, report)),
        ("mistral", (teach, longplan, report)),
    ):
        for command in commands_of:
            command.add_argument(
                f"--{provider}-cap", type=float, default=DEFAULT_CAPS[provider], help=f"USD, all {provider} journals"
            )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
