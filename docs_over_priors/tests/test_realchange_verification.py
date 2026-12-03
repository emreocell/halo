"""Drafts, the verification decision, overlap, item rows and assembly of the real-change pool, with no network.

Code that runs here is the hand-written one-liners of these tests, never a drafted solution.
"""

import json

import pytest

from docs_over_priors.catalog.shim import UNPATCHED_SHIM
from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.harness.scoring import score_code
from docs_over_priors.harness.screening import ALLOWED_IMPORTS
from docs_over_priors.realchange import container_driver
from docs_over_priors.realchange.assemble import assemble, contamination_rows, pick_verified, write_outputs
from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.drafts import Draft, draft_candidates, parse_draft, repair_prompt
from docs_over_priors.realchange.items import build_row, render_doc
from docs_over_priors.realchange.overlap import arena_updates, find_hits, function_paths, natural_paths, split_overlaps
from docs_over_priors.realchange.repair import repair_drafts
from docs_over_priors.realchange.report import funnel, helper_spend, pick_examples
from docs_over_priors.realchange.variants import variant_drafts
from docs_over_priors.realchange.verification import (
    INTERPRETERS,
    KEPT,
    Verdict,
    build_jobs,
    decide,
    failure_message,
    judge_all,
    summarize,
)


def candidate(api="itertools.pairwise", module="itertools", version="3.10", **changes) -> Candidate:
    fields = {
        "id": f"rc-{api.replace('.', '_')}-{version.replace('.', '')}-00000000",
        "module": module,
        "api": api,
        "version": version,
        "kind": "new function",
        "quote": "Add itertools.pairwise().",
        "reference": "",
        "signatures": (f"{api}(iterable)",),
        "old_behavior": "It does not exist.",
        "new_behavior": "It yields overlapping pairs.",
        "context": "Add itertools.pairwise().",
        "span_id": "s-1",
        "source_kind": "whatsnew",
        "url": "https://docs.python.org/3.12/whatsnew/3.10.html#itertools",
        "page_url": "https://docs.python.org/3.12/whatsnew/3.10.html",
        "page_sha256": "ab" * 32,
        "fetched_on": "2026-12-02",
    }
    return Candidate(**{**fields, **changes})


REFERENCE = "import itertools\n\n\ndef pairs(xs):\n    return list(itertools.pairwise(xs))\n"
NAIVE = "def pairs(xs):\n    return list(zip(xs, xs[1:]))\n"


def reply(**changes) -> str:
    body = {
        "feasible": True,
        "entry_point": "pairs",
        "params": ["xs"],
        "scenario": "A sensor log is compared step by step.",
        "problem": "Return the list of consecutive overlapping pairs of xs, each pair a tuple.",
        "reference": REFERENCE,
        "naive": NAIVE,
        "naive_habit": "zip with a shifted copy",
        "cases": [
            {"args": "[[1, 2, 3]]", "expected": "[(1, 2), (2, 3)]"},
            {"args": "[[5]]", "expected": "[]"},
            {"args": "[['a', 'b']]", "expected": "[('a', 'b')]"},
        ],
    }
    return json.dumps(body | changes)


def draft(attempt=1, cand=None, **changes) -> Draft:
    made, reason = parse_draft(reply(**changes), cand or candidate(), attempt, "helper-model")
    assert reason == "ok", reason
    return made


def test_parse_draft_builds_a_draft_that_survives_a_json_round_trip():
    made = draft()
    assert made.entry_point == "pairs" and made.cases[0] == (([1, 2, 3],), [(1, 2), (2, 3)])
    assert Draft.from_json(json.loads(json.dumps(made.to_json()))) == made


def test_parse_draft_strips_a_markdown_fence_around_code():
    fenced = f"```python\n{REFERENCE}```"
    assert draft(reference=fenced).reference == REFERENCE


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"feasible": False, "reason": "needs files"}, "infeasible"),
        ({"entry_point": "not valid"}, "bad_entry_point"),
        ({"params": "xs"}, "bad_params"),
        ({"problem": " "}, "no_wording"),
        ({"reference": "def other(xs):\n    return xs\n"}, "entry_point_not_defined"),
        ({"reference": "def pairs(xs:\n"}, "code_does_not_parse"),
        ({"reference": "import os\n\n\ndef pairs(xs):\n    return os.getcwd()\n"}, "code_screened_out"),
        ({"naive": "def pairs(xs):\n    return getattr(xs, 'x')\n"}, "code_screened_out"),
        ({"cases": [{"args": "[[1]]", "expected": "{1, 2}"}] * 3}, "bad_cases"),
        ({"cases": [{"args": "[[1]]", "expected": "list(range(3))"}] * 3}, "bad_cases"),
        ({"cases": [{"args": "[[1]]", "expected": "[]"}]}, "case_count"),
        ({"cases": [{"args": "[[1]]", "expected": "[]"}] * 3}, "case_count"),
    ],
)
def test_parse_draft_refuses_what_cannot_become_an_item(changes, reason):
    assert parse_draft(reply(**changes), candidate(), 1, "h") == (None, reason)


def test_parse_draft_refuses_unparsable_replies():
    assert parse_draft("not json", candidate(), 1, "h") == (None, "unparsable")
    assert parse_draft("[1, 2]", candidate(), 1, "h") == (None, "unparsable")


def test_draft_candidates_counts_every_outcome():
    first, second = candidate(), candidate(api="itertools.batched", version="3.12")
    drafts, outcomes = draft_candidates([first, second], lambda prompts: {first.id: reply()}, "h")
    assert [made.candidate for made in drafts] == [first.id]
    assert outcomes == {"ok": 1, "unanswered": 1}


def run_result(status="ran", detail="", outcomes=None, job="x"):
    return {"job": job, "status": status, "detail": detail, "outcomes": outcomes or []}


def matrix(made: Draft, reference: dict[str, dict], naive: dict[str, dict] | None = None) -> dict[str, dict]:
    """Container results for one draft: `reference` and `naive` map an interpreter to a run (see `outcome_of`)."""
    results = {version: {"python": f"{version}.0", "runs": []} for version in INTERPRETERS}
    for role, runs in (("reference", reference), ("naive", naive or {})):
        for version, run in runs.items():
            results[version]["runs"].append({**run, "job": f"{made.candidate}#{made.attempt}:{role}"})
    return results


GOOD = run_result(
    outcomes=[["ok", [{"tuple": [1, 2]}, {"tuple": [2, 3]}]], ["ok", []], ["ok", [{"tuple": ["a", "b"]}]]]
)
MISSING = run_result(outcomes=[["error", "AttributeError: module 'itertools' has no attribute 'pairwise'"]] * 3)
WRONG = run_result(outcomes=[["ok", []]] * 3)


def verdict_for(reference: dict[str, dict], naive=None, cand=None) -> Verdict:
    cand = cand or candidate()
    made = draft(cand=cand)
    return judge_all([made], {cand.id: cand}, matrix(made, reference, naive))[0]


def test_a_reference_that_passes_new_and_3_12_and_fails_old_is_kept():
    verdict = verdict_for({"3.9": MISSING, "3.10": GOOD, "3.11": GOOD, "3.12": GOOD})
    assert verdict.kept and verdict.statuses["reference"]["3.9"]["status"] == "error"
    assert verdict.pythons["3.12"] == "3.12.0"


@pytest.mark.parametrize(
    ("reference", "reason"),
    [
        ({"3.9": MISSING, "3.10": WRONG, "3.11": GOOD, "3.12": GOOD}, "reference_fails_new"),
        ({"3.9": MISSING, "3.10": GOOD, "3.11": GOOD, "3.12": WRONG}, "reference_fails_scoring_runtime"),
        ({"3.9": GOOD, "3.10": GOOD, "3.11": GOOD, "3.12": GOOD}, "reference_passes_old"),
        (
            {"3.9": run_result("load_error", "SyntaxError: invalid syntax"), "3.10": GOOD, "3.11": GOOD, "3.12": GOOD},
            "old_failure_is_syntax",
        ),
        ({"3.9": run_result("timeout"), "3.10": GOOD, "3.11": GOOD, "3.12": GOOD}, "old_failure_not_evidence"),
        ({"3.10": GOOD, "3.11": GOOD, "3.12": GOOD}, "old_failure_not_evidence"),
    ],
)
def test_each_broken_rule_is_named(reference, reason):
    assert verdict_for(reference).reason == reason


def test_decide_names_old_as_the_release_before_the_change():
    statuses = {
        "reference": {version: {"status": "passed", "detail": ""} for version in INTERPRETERS},
        "naive": {},
    }
    statuses["reference"]["3.10"] = {"status": "failed", "detail": "case 0"}
    assert decide(statuses, "3.11") == KEPT
    assert decide(statuses, "3.10") == "reference_fails_new"


def test_failure_messages_say_what_the_run_showed():
    failed = verdict_for({"3.9": MISSING, "3.10": WRONG, "3.11": GOOD, "3.12": GOOD})
    assert "failed on Python 3.10" in failure_message(failed, "3.10")
    passes_old = verdict_for({version: GOOD for version in INTERPRETERS})
    assert "also passed on Python 3.9" in failure_message(passes_old, "3.10")
    assert failure_message(verdict_for({"3.9": MISSING, "3.10": GOOD, "3.12": GOOD}), "3.10") == ""


def test_jobs_carry_the_sandbox_call_shape_and_limits():
    jobs = build_jobs([draft()])
    assert [job["job"].rsplit(":", 1)[1] for job in jobs] == ["reference", "naive"]
    assert jobs[0]["entry_point"] == "pairs" and len(jobs[0]["calls"]) == 3
    assert jobs[0]["timeout_seconds"] == 10.0 and jobs[0]["memory_bytes"] == 512 * 1024 * 1024
    assert "lib_api" in jobs[0]["allowed_imports"] and "os" not in jobs[0]["allowed_imports"]


def test_summary_counts_reasons_and_failing_habit_solutions():
    cand = candidate()
    kept = verdict_for({"3.9": MISSING, "3.10": GOOD, "3.11": GOOD, "3.12": GOOD}, naive={"3.10": WRONG})
    dropped = verdict_for({version: GOOD for version in INTERPRETERS})
    summary = summarize([kept, dropped], {cand.id: cand})
    assert summary["reasons"] == {"kept": 1, "reference_passes_old": 1}
    assert summary["kept_by_version"] == {"3.10": 1} and summary["naive_fails_new"] == 1


def test_container_driver_runs_a_job_and_reports_a_crash_without_the_result_line():
    def job(name, source):
        return {
            "job": name,
            "candidate": source,
            "shim": UNPATCHED_SHIM,
            "entry_point": "solve",
            "calls": [[1], [2]],
            "allowed_imports": sorted(ALLOWED_IMPORTS),
            "timeout_seconds": 20.0,
            "memory_bytes": 512 * 1024 * 1024,
        }

    runs = container_driver.run_jobs([job("ok", "def solve(x):\n    return x + 1\n"), job("syntax", "def solve(:\n")])
    assert runs[0]["status"] == "ran" and runs[0]["outcomes"] == [["ok", 2], ["ok", 3]]
    assert runs[1]["status"] == "load_error" and "SyntaxError" in runs[1]["detail"]


def test_function_paths_name_a_builtin_and_a_method_under_their_module():
    assert function_paths(candidate()) == ("itertools.pairwise",)
    builtin = candidate(api="zip", module="builtins", signatures=("zip(*iterables, strict=False)",))
    assert function_paths(builtin) == ("builtins.zip",)
    method = candidate(
        api="collections.Counter.total", module="collections", signatures=("collections.Counter.total()",)
    )
    assert function_paths(method) == ("collections.Counter.total",)


def test_overlap_drops_a_function_the_arena_or_the_natural_slice_holds():
    arena = arena_updates(
        [
            {"update": {"api_path": "itertools.pairwise", "description": "Changed pairwise."}},
            {"update": {"api_path": "collections.Counter", "description": "Changed Counter."}},
        ]
    )
    natural = natural_paths([{"key": "math.fma", "paths": ["math.fma"]}])
    method = candidate(
        api="collections.Counter.total", module="collections", signatures=("collections.Counter.total()",)
    )
    clear = candidate(api="bisect.bisect_left", module="bisect", signatures=("bisect.bisect_left(a, x)",))
    fma = candidate(api="math.fma", module="math", signatures=("math.fma(x, y, z)",))
    kept, dropped = split_overlaps([candidate(), method, clear, fma], arena, natural)
    assert kept == [clear]
    assert {key: [hit.against for hit in hits] for key, hits in dropped.items()} == {
        candidate().id: ["code_update_arena"],
        method.id: ["code_update_arena"],
        fma.id: ["natural_slice"],
    }
    assert find_hits(clear, arena, natural) == []


def test_render_doc_quotes_the_page_and_points_at_it():
    text = render_doc(candidate(reference="Return successive pairs."))
    assert "Released in: Python 3.10" in text and "    Add itertools.pairwise()." in text
    assert "(What's New In Python 3.10, https://docs.python.org/3.12/whatsnew/3.10.html#itertools)" in text
    assert "    Return successive pairs." in text and "itertools.pairwise(iterable)" in text
    library = render_doc(
        candidate(
            source_kind="library", quote="Added in version 3.10.", context="Batch data.\n\nAdded in version 3.10."
        )
    )
    assert "Library reference" in library and "    Batch data." in library


def test_row_has_the_item_fields_provenance_and_tests_the_scorer_accepts():
    cand, made = candidate(), draft()
    verdict = verdict_for({"3.9": MISSING, "3.10": GOOD, "3.11": GOOD, "3.12": GOOD})
    row = build_row(7, cand, made, verdict)
    assert row["split"] == "train" and row["family"] == "real_change" and row["control"] is False and row["seed"] == 7
    assert row["prompt"][1]["content"].count("def pairs(xs):") == 1 and "Add itertools.pairwise()." in row["doc"]
    meta = row["meta"]
    assert (meta["python_version"], meta["old_version"], meta["page_sha256"], meta["fetched_on"]) == (
        "3.10",
        "3.9",
        "ab" * 32,
        "2026-12-02",
    )
    assert (
        meta["verified"]["reference"]["3.9"]["status"] == "error"
        and meta["steps"][0]["function"] == "itertools.pairwise"
    )
    assert score_code(row["reference_solution"], row["shim_source"], row["tests"]).passed


def test_pick_verified_prefers_the_first_attempt_and_names_why_the_rest_failed():
    cand = candidate()
    first = draft(1, cand)
    second = draft(2, cand)
    failed = verdict_for({version: GOOD for version in INTERPRETERS})
    repaired = Verdict(cand.id, 2, KEPT, failed.statuses, failed.pythons)
    chosen, reasons = pick_verified({1: [first], 2: [second]}, {1: [failed], 2: [repaired]})
    assert chosen[cand.id][0].attempt == 2 and reasons == {}
    chosen, reasons = pick_verified({1: [first]}, {1: [failed]})
    assert chosen == {} and reasons == {cand.id: "reference_passes_old"}


def test_assemble_keeps_only_clear_verified_non_degenerate_items_and_writes_them(tmp_path):
    keep, overlapping, unverified = (
        candidate(),
        candidate(api="math.fma", module="math", signatures=("math.fma(x, y, z)",)),
        candidate(api="bisect.bisect_left", module="bisect", signatures=("bisect.bisect_left(a, x)",)),
    )
    drafts = {1: [draft(cand=c) for c in (keep, overlapping, unverified)]}
    good = {"3.9": MISSING, "3.10": GOOD, "3.11": GOOD, "3.12": GOOD}
    verdicts = [
        judge_all(
            [d], {c.id: c}, matrix(d, good if c is not unverified else {version: GOOD for version in INTERPRETERS})
        )[0]
        for c, d in zip((keep, overlapping, unverified), drafts[1], strict=True)
    ]
    result = assemble(
        {c.id: c for c in (keep, overlapping, unverified)}, drafts, {1: verdicts}, {}, {"math.fma": "math.fma"}
    )
    assert [row["function"] for row in result.rows] == ["itertools.pairwise"]
    assert result.stages["candidates"] == 3 and result.stages["verified"] == 2
    assert result.stages["dropped_overlap"] == 1 and result.stages["kept"] == 1
    assert result.unkept == {unverified.id: "reference_passes_old"}
    write_outputs(result, tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["id"].startswith("realchange-")
    chats = contamination_rows(rows)
    assert chats[0]["messages"][-1]["role"] == "assistant" and "```python" in chats[0]["messages"][-1]["content"]
    detail = json.loads((tmp_path / "assembly.json").read_text(encoding="utf-8"))
    assert detail["overlap"][overlapping.id][0]["against"] == "natural_slice"


def test_repair_asks_only_for_failures_a_second_look_can_fix_and_numbers_the_attempt():
    cand = candidate()
    first = draft(1, cand)
    fixable = verdict_for({"3.9": MISSING, "3.10": WRONG, "3.11": GOOD, "3.12": GOOD})
    asked = []

    def ask(prompts):
        asked.extend(prompt["id"] for prompt in prompts)
        return {cand.id: reply()}

    repaired, outcomes = repair_drafts({cand.id: cand}, [first], [fixable], ask, "h")
    assert asked == [cand.id] and repaired[0].attempt == 2 and outcomes == {"ok": 1}
    kept = verdict_for({"3.9": MISSING, "3.10": GOOD, "3.11": GOOD, "3.12": GOOD})
    assert repair_drafts({cand.id: cand}, [first], [kept], ask, "h") == ([], {})
    messages = repair_prompt(cand, first, "your reference failed")
    assert messages[-1]["role"] == "user" and "your reference failed" in messages[-1]["content"]


def test_report_funnel_counts_each_step_per_version_and_kind(tmp_path):
    kept, dropped = candidate(), candidate(api="itertools.batched", version="3.12", kind="new parameter")
    write_jsonl(tmp_path / "candidates.jsonl", [kept.to_json(), dropped.to_json()])
    write_jsonl(tmp_path / "drafts-1.jsonl", [draft(cand=kept).to_json()])
    good = verdict_for({"3.9": MISSING, "3.10": GOOD, "3.11": GOOD, "3.12": GOOD})
    write_jsonl(tmp_path / "verdicts-1.jsonl", [good.to_json()])
    write_jsonl(tmp_path / "extract-model.journal.jsonl", [{"cost": 0.25}, {"cost": 0.5}])
    row = build_row(0, kept, draft(cand=kept), good)
    table = funnel(tmp_path, [row])
    assert dict(table["version"]["3.10"]) == {"candidates": 1, "drafted": 1, "verified": 1, "kept": 1, "items": 1}
    assert dict(table["kind"]["new parameter"]) == {
        "candidates": 1,
        "drafted": 0,
        "verified": 0,
        "kept": 0,
        "items": 0,
    }
    assert helper_spend(tmp_path) == {"extract": 0.75}
    assert pick_examples([row]) == [row]


def test_a_verified_variant_becomes_a_second_item_and_is_asked_for_from_the_verified_draft():
    cand = candidate()
    first = draft(1, cand)
    variant = draft(
        3,
        cand,
        entry_point="pair_up",
        reference=REFERENCE.replace("pairs", "pair_up"),
        naive=NAIVE.replace("pairs", "pair_up"),
    )
    good = verdict_for({"3.9": MISSING, "3.10": GOOD, "3.11": GOOD, "3.12": GOOD})
    asked = {}
    drafts_made, outcomes = variant_drafts(
        {cand.id: cand},
        {cand.id: first},
        lambda prompts: asked.update({p["id"]: p["prompt"] for p in prompts}) or {cand.id: reply()},
        "h",
    )
    assert drafts_made[0].attempt == 3 and outcomes == {"ok": 1}
    assert "already exists: function pairs(xs)" in asked[cand.id][-1]["content"]
    result = assemble(
        {cand.id: cand},
        {1: [first], 3: [variant]},
        {1: [good], 3: [Verdict(cand.id, 3, KEPT, good.statuses, good.pythons)]},
        {},
        {},
    )
    assert [row["id"] for row in result.rows] == [
        f"realchange-{cand.id.removeprefix('rc-')}",
        f"realchange-{cand.id.removeprefix('rc-')}-v2",
    ]
    assert result.stages["kept"] == 2 and result.stages["kept_changes"] == 1 and result.stages["kept_variants"] == 1
    assert [row["meta"]["task_variant"] for row in result.rows] == [1, 2]
