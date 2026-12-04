"""The mass real-change pool: STRICT gate, verify-kit journal, mined drafts, items, teacher rows and long plans.

No container, network or drafted code runs: verify-kit's runner, the helper and the teachers are fakes. The only code
executed is the diagnostic wrapper around this file's own literal asserts.
"""

import json

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.distill import rationale
from docs_over_priors.distill.teachers import BASETEN_TEACHERS
from docs_over_priors.realchange import mass_cli
from docs_over_priors.realchange.mass_drafts import draft_prompt, parse_draft
from docs_over_priors.realchange.mass_items import (
    MAX_TASKS_PER_CHANGE,
    in_train_range,
    judge_record,
    overlap_hits,
    pick_per_change,
    task_messages,
    verification_runs,
)
from docs_over_priors.realchange.mass_rows import parse_answer, plan_code_matches, relies_on_change, select_answers
from docs_over_priors.realchange.mined import mined_change
from docs_over_priors.realchange.strict_gate import (
    ASSERTION_WITH_CHANGED_CALL,
    EXCEPTION_NAMES_CHANGE,
    MARKER,
    change_names,
    decide,
    diagnostic_tests,
    parse_failures,
)
from docs_over_priors.realchange.verifykit import Run, read_verdicts, run_all
from docs_over_priors.tests.test_rationale import KEY, PLAN, reply

ENTRY = "Added :func:`math.lcm`, computing the least common multiple; ``math.lcm`` takes any number of integers."
MINED = {
    "library": "python-stdlib",
    "module": "math",
    "function": "math.lcm",
    "change_type": "semantics",
    "version_new": "3.9",
    "version_old": "3.8",
    "text": ENTRY,
    "source_file": "Misc/NEWS.d/3.9.0a1.rst",
    "commit": "abc",
    "url": "https://bugs.python.org/issue39479",
    "issue_or_pr": 39479,
}
REFERENCE = "import math\n\ndef period_of(cycles):\n    return math.lcm(*cycles)\n"
TESTS = ["assert period_of([4, 6]) == 12", "assert period_of([3]) == 3", "assert period_of([2, 5]) == 10",
         "assert period_of([]) == 1"]  # fmt: skip


def verdict(passed, error_type=None, message=None, infra=False):
    return {"passed": passed, "error_type": error_type, "error_message": message, "infra": infra}


def run_diagnostic(tests: str, namespace: dict | None = None) -> dict:
    """The verdict the container harness would report for the wrapped tests, run on this file's own asserts."""
    scope = {"__name__": "__main__", **(namespace or {})}
    try:
        exec(compile(diagnostic_tests(tests), "<tests>", "exec"), scope)
    except AssertionError as error:
        return verdict(False, "AssertionError", str(error)[:300])
    return verdict(True)


def draft_reply(**changes) -> str:
    data = {
        "feasible": True,
        "doc": "Since Python 3.9, `math.lcm(*integers)` returns the least common multiple of its arguments.",
        "reason": {"quote": "computing the least common multiple;", "url": MINED["url"]},
        "entry_point": "period_of",
        "params": ["cycles"],
        "problem": "Return the length after which all cycles line up again.",
        "reference_code": REFERENCE,
        "tests": TESTS,
        "runtime_old": "py38",
        "runtime_new": "py39",
    }
    data.update(changes)
    return f"```json\n{json.dumps(data)}\n```"


def record(identifier="rm-1-1", candidate="rm-1", **changes):
    change = mined_change(MINED)
    draft, outcome = parse_draft(draft_reply(), change, 1, "helper", "baseten")
    assert outcome == "ok"
    return {**draft, "id": identifier, "candidate_id": candidate, **changes}


NAMES = change_names("math.lcm", ENTRY, module="math", api="math.lcm", entry_point="period_of")


def test_the_diagnostic_runs_each_assert_alone_and_groups_equal_failures():
    tests = "base = 10\nassert base + 1 == 11\nassert base == 0\nassert missing_name\nassert base == 1\n"
    result = run_diagnostic(tests)
    assert result["error_message"].startswith(MARKER)
    failures = parse_failures(result)
    assert [(f.tests, f.error_type) for f in failures] == [((2, 4), "AssertionError"), ((3,), "NameError")]
    assert "missing_name" in failures[1].message
    assert run_diagnostic("x = 1\nassert x == 1\n")["passed"]


def test_a_failure_outside_the_tests_and_a_cut_report_parse_conservatively():
    loading = parse_failures(verdict(False, "ImportError", "cannot import name 'lcm' from 'math'"))
    assert [(f.tests, f.error_type) for f in loading] == [((-1,), "ImportError")]
    cut = parse_failures(verdict(False, "AssertionError", f"{MARKER}0 AssertionError:  | 1 Ty"))
    assert cut[-1].error_type == ""
    result = decide(
        verdict(False, "AssertionError", ""),
        verdict(True),
        verdict(False, "AssertionError", f"{MARKER}0 AssertionError:  | 1 Ty"),
        REFERENCE,
        NAMES,
    )
    assert (result.kept, result.rule) == (False, "diagnostic_truncated")


def test_change_names_leave_out_modules_exception_classes_and_the_entry_point():
    names = change_names(
        "pandas.DataFrame.to_dict",
        "``orient='tight'`` raises :class:`ValueError` in :mod:`pandas` for ``to_frame``",
        module="pandas",
        api="pandas.DataFrame.to_dict",
        entry_point="to_frame",
    )
    assert names.api == ("to_dict",)
    assert "orient" in names.spans and "tight" in names.spans
    assert "pandas" not in names.all and "ValueError" not in names.all and "to_frame" not in names.all


@pytest.mark.parametrize(
    ("old", "diagnostic", "rule", "kept"),
    [
        (
            verdict(False, "AttributeError", "module 'math' has no attribute 'lcm'"),
            verdict(False, "AssertionError", f"{MARKER}0,1,2,3 AttributeError: module 'math' has no attribute 'lcm'"),
            EXCEPTION_NAMES_CHANGE,
            True,
        ),
        (
            verdict(False, "AttributeError", "module 'math' has no attribute 'prod'"),
            verdict(False, "AssertionError", f"{MARKER}0,1,2,3 AttributeError: module 'math' has no attribute 'prod'"),
            "old_failure_unrelated",
            False,
        ),
        (
            verdict(False, "AssertionError", ""),
            verdict(False, "AssertionError", f"{MARKER}0,2 AssertionError: "),
            ASSERTION_WITH_CHANGED_CALL,
            True,
        ),
        (verdict(False, "SyntaxError", "invalid syntax"), None, "old_syntax_error", False),
        (verdict(True), None, "passes_old", False),
        (verdict(False, "Timeout", "exceeded 20 s", infra=True), None, "old_infra", False),
        (verdict(False, "AssertionError", ""), None, "diagnostic_unavailable", False),
    ],
)
def test_the_gate_ties_the_old_failure_to_the_change(old, diagnostic, rule, kept):
    result = decide(old, verdict(True), diagnostic, REFERENCE, NAMES)
    assert (result.rule, result.kept) == (rule, kept)


def test_an_assertion_ties_only_through_the_changed_api_itself():
    unrelated_reference = "def period_of(cycles):\n    takes = len(cycles)\n    return takes\n"
    names = change_names("math.lcm", "``takes`` any number of integers", module="math", api="math.lcm")
    assert "takes" in names.spans
    diagnostic = verdict(False, "AssertionError", f"{MARKER}0 AssertionError: ")
    result = decide(verdict(False, "AssertionError", ""), verdict(True), diagnostic, unrelated_reference, names)
    assert (result.kept, result.rule) == (False, "old_failure_not_tied")
    assert (
        decide(
            verdict(False, "AssertionError", ""), verdict(False, "AssertionError", ""), diagnostic, REFERENCE, names
        ).rule
        == "fails_new"
    )


def test_run_all_journals_verdicts_and_resends_only_missing_or_infrastructure_failures(tmp_path):
    calls = []

    def run_one(runtime, reference, tests):
        calls.append(runtime)
        return verdict(False, "Timeout", "slow", infra=True) if runtime == "py36" else verdict(True)

    runs = [Run("py39", "code", "tests"), Run("py36", "code", "tests"), Run("py39", "code", "tests")]
    journal = tmp_path / "verdicts.jsonl"
    first = run_all(runs, journal, run_one, workers=2)
    assert sorted(calls) == ["py36", "py39"] and first[runs[0].key]["passed"]
    run_all(runs, journal, run_one, workers=2)
    assert sorted(calls) == ["py36", "py36", "py39"]
    assert set(read_verdicts(journal)) == {runs[0].key, runs[1].key}


def test_a_mined_draft_becomes_a_record_with_the_table_runtimes_and_a_verified_reason():
    change = mined_change(MINED)
    prompt = draft_prompt(change)[1]["content"]
    assert "`py38`" in prompt and "`py39`" in prompt and MINED["url"] in prompt
    draft, outcome = parse_draft(draft_reply(), change, 1, "helper", "baseten")
    assert outcome == "ok"
    assert (draft["runtime_old"], draft["runtime_new"], draft["candidate_id"]) == ("py38", "py39", change.id)
    assert draft["reason"] == f'"computing the least common multiple;" ({MINED["url"]})'
    assert draft["tests_code"].count("assert ") == len(TESTS) and draft["prompt"].startswith(
        "Implement `period_of(cycles)`"
    )
    invented, _ = parse_draft(
        draft_reply(reason={"quote": "Users asked for it a lot.", "url": "x"}), change, 1, "h", "b"
    )
    assert invented["reason"] == ""


@pytest.mark.parametrize(
    ("changes", "outcome"),
    [
        ({"feasible": False}, "infeasible"),
        ({"runtime_old": "py37"}, "wrong_runtimes"),
        ({"entry_point": "lcm"}, "bad_entry_point"),
        ({"reference_code": "import socket\n\ndef period_of(cycles):\n    return 1\n"}, "code_imports_outside_scope"),
        ({"reference_code": "def period_of(cycles):\n    return eval('1')\n"}, "code_screened_out"),
        ({"tests": TESTS[:3]}, "test_count"),
        ({"tests": [*TESTS[:3], "assert len([1]) == 1"]}, "test_without_entry_point"),
        ({"tests": [*TESTS[:3], "x = period_of([1])"]}, "bad_tests"),
        ({"tests": [*TESTS[:3], TESTS[0]]}, "duplicate_tests"),
        ({"reference_code": "def other(cycles):\n    return 1\n"}, "entry_point_not_defined"),
    ],
)
def test_static_checks_refuse_malformed_drafts(changes, outcome):
    draft, found = parse_draft(draft_reply(**changes), mined_change(MINED), 1, "helper", "baseten")
    assert (draft, found) == (None, outcome)


def test_items_keep_at_most_two_tasks_per_change_in_order():
    records = [record(f"r{n}", "same") for n in range(3)] + [record("other-1", "other")]
    picked = pick_per_change(records, {"r0", "r1", "r2", "other-1"})
    assert [r["id"] for r in picked] == ["r0", "r1", "other-1"] and MAX_TASKS_PER_CHANGE == 2
    assert [r["id"] for r in pick_per_change(records, {"r2"})] == ["r2"]


def test_the_train_range_keeps_stdlib_changes_of_3_11_and_earlier_only():
    assert in_train_range(record(version_new="3.11"))
    assert not in_train_range(record(version_new="3.12"))
    assert in_train_range(record(library="numpy", version_new="2.2.0"))


def test_the_task_prompt_carries_the_notice_reason_and_task():
    item = record()
    user = task_messages(item)[1]["content"]
    assert user.startswith("Standard library update notice") and "=== math.lcm ===" in user
    assert "Released in: Python 3.9" in user and item["doc"] in user and "Reason:" in user
    assert "Implement `period_of(cycles)`" in user and user.endswith("imports included.")


def test_overlap_hits_on_a_function_codeupdatearena_or_the_natural_slice_holds():
    item = record()
    assert overlap_hits(item, {"math.lcm": ["lcm now ..."]}, []) == ("code_update_arena: math.lcm (lcm now ...)",)
    natural = [{"key": "math.fma", "module": "math", "paths": ["math.lcm"], "text": "unrelated"}]
    assert overlap_hits(item, {}, natural)
    assert overlap_hits(item, {"math.fma": ["fused multiply add"]}, []) == ()


def test_judge_record_runs_the_diagnostic_on_old_and_the_latest_runtime():
    item = record()
    runs = verification_runs(item)
    assert (runs.old.runtime, runs.new.runtime, runs.diagnostic.runtime, runs.latest.runtime) == (
        "py38",
        "py39",
        "py38",
        "py312",
    )
    message = f"{MARKER}0,1,2,3 AttributeError: module 'math' has no attribute 'lcm'"
    verdicts = {
        runs.old.key: verdict(False, "AttributeError", "module 'math' has no attribute 'lcm'"),
        runs.new.key: verdict(True),
        runs.diagnostic.key: verdict(False, "AssertionError", message),
    }
    judged = judge_record(item, runs, verdicts)
    assert judged["gate"]["kept"] and judged["gate"]["rule"] == EXCEPTION_NAMES_CHANGE and judged["latest"] is None


def answer(teacher, item, sample, code):
    return parse_answer(teacher, item, sample, f"```python\n{code}\n```")


def test_selection_prefers_a_second_teacher_and_distinct_code():
    answers = [
        answer("glm", "a", 0, "def f():\n    return 1"),
        answer("glm", "a", 1, "def f():\n    return 2"),
        answer("mistral", "a", 0, "def f():\n    return 1"),
        answer("mistral", "a", 1, "def f():\n    return 3"),
        answer("glm", "b", 0, "def f():\n    return 4"),
        answer("glm", "b", 1, "def f():\n    return 4  "),
    ]
    passed = {(a.teacher, a.sample, a.item): True for a in answers}
    passed[("mistral", 1, "a")] = True
    chosen = select_answers(answers, passed)
    assert [(a.teacher, a.item, a.sample) for a in chosen] == [("glm", "a", 0), ("mistral", "a", 1), ("glm", "b", 0)]
    assert parse_answer("glm", "a", 0, "text before\n```python\nx\n```").code is None


def test_the_plan_must_leave_the_code_byte_identical():
    original = "```python\ndef f():\n    return 1\n```"
    comment = "# Docs: a.\n# Effect: b.\n# Plan: c."
    assert plan_code_matches(original, f"```python\n{comment}\ndef f():\n    return 1\n```", comment)
    assert not plan_code_matches(original, f"```python\n{comment}\ndef f():\n    return 2\n```", comment)


def test_annotate_uses_the_given_annotator_without_mistral_options(tmp_path):
    rows = [
        {"prompt": [{"role": "user", "content": "task"}, {"role": "assistant", "content": "```python\nx = 1\n```"}]}
    ]
    glm = BASETEN_TEACHERS["zai-org/GLM-5.3"]
    seen = []

    def send(request, timeout):
        body = json.loads(request.data)
        seen.append((body["model"], "reasoning_effort" in body, request.get_header("Authorization")))
        return reply(PLAN)

    comments, summary = rationale.annotate(
        rows, [0], tmp_path / "j.jsonl", budget=5, key=KEY, workers=1, plan=True, annotator=glm, send=send
    )
    assert comments == {0: PLAN} and seen == [("zai-org/GLM-5.3", False, f"Api-Key {KEY}")]


def write_journal(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, rows)


def test_spend_counts_every_journal_against_its_provider(tmp_path):
    write_journal(mass_cli._journal(tmp_path, "baseten-draft"), [{"cost": 1.5}, {"cost": 0.5}])
    write_journal(mass_cli._journal(tmp_path, "glm-teacher"), [{"cost": 3.0}])
    write_journal(mass_cli._journal(tmp_path, "mistral-longplan"), [{"cost": 0.25}])
    assert mass_cli.spend_by_provider(tmp_path) == {"baseten": 5.0, "nebius": 0.0, "mistral": 0.25}
    journal = mass_cli._journal(tmp_path, "glm-teacher")
    assert mass_cli._budget(tmp_path, journal, "baseten", 40.0) == 38.0


def test_draft_falls_back_to_nebius_for_what_baseten_could_not_answer(tmp_path, monkeypatch):
    change = mined_change(MINED)
    other = mined_change({**MINED, "function": "math.isqrt", "text": "Added ``math.isqrt``."})
    write_jsonl(tmp_path / "changes.jsonl", [change.to_json(), other.to_json()])
    monkeypatch.setenv("BASETEN_API_KEY", KEY)
    monkeypatch.setenv("NEBIUS_API_KEY", KEY)
    asked = []

    def fake_ask(prompts, journal, *, model, provider, **options):
        asked.append((provider, sorted(prompt["id"] for prompt in prompts)))
        if provider == "baseten":
            return {change.id: "not json", other.id: json.dumps({"feasible": False, "why": "time"})}, {}
        return {change.id: draft_reply()}, {}

    monkeypatch.setattr(mass_cli, "ask_helper", fake_ask)
    mass_cli.main(["draft", "--work", str(tmp_path)])
    assert asked == [("baseten", sorted([change.id, other.id])), ("nebius", [change.id])]
    drafts = read_jsonl(tmp_path / "drafts" / "mined.jsonl")
    assert [(d["candidate_id"], d["helper_provider"], d["source"]) for d in drafts] == [(change.id, "nebius", "mined")]
    outcomes = {row["candidate_id"]: row["outcome"] for row in read_jsonl(tmp_path / "draft_outcomes.jsonl")}
    assert outcomes == {change.id: "ok", other.id: "infeasible"}


def test_teach_moves_mistral_samples_to_glm_after_a_402_and_keeps_verified_rows(tmp_path, monkeypatch):
    out = tmp_path / "out"
    items = [record("i1", "c1"), record("i2", "c2")]
    write_jsonl(out / "items.jsonl", items)
    monkeypatch.setenv("BASETEN_API_KEY", KEY)
    monkeypatch.setenv("MISTRAL_API_KEY", KEY)
    good = "```python\nimport math\n\ndef period_of(cycles):\n    return math.lcm(*cycles)\n```"
    calls = []

    def fake_query(teacher, prompts, journal, *, samples, **options):
        calls.append((teacher.model, sorted(p["id"] for p in prompts), samples))
        done = {(r["id"], r["sample"]) for r in read_jsonl(journal)} if journal.exists() else set()
        rows = []
        for sample in range(samples):
            for prompt in prompts:
                if (prompt["id"], sample) in done:
                    continue
                if teacher.model == "mistral-large-4-0" and prompt["id"] == "i2":
                    rows.append(
                        {"id": "i2", "sample": sample, "text": "", "error": "RuntimeError: HTTP 402", "cost": 0}
                    )
                else:
                    text = good.replace("return", f"value = {sample}  # {teacher.model}\n    return")
                    rows.append({"id": prompt["id"], "sample": sample, "text": text, "error": "", "cost": 0.01})
        with journal.open("a", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in rows)
        return {"budget_stop": False}

    monkeypatch.setattr(mass_cli, "query_teacher", fake_query)
    monkeypatch.setattr(
        mass_cli,
        "load_runner",
        lambda kit: lambda runtime, code, tests: verdict(runtime == "py39" and "value = 1" not in code),
    )
    (tmp_path / "requests").mkdir()
    mass_cli.main(["teach", "--work", str(tmp_path), "--out", str(out), "--verify-kit", str(tmp_path)])
    assert calls == [
        ("mistral-large-4-0", ["i1", "i2"], 2),
        ("zai-org/GLM-5.3", ["i1"], 2),
        ("zai-org/GLM-5.3", ["i2"], 4),
    ]
    rows = read_jsonl(out / "teacher_rows.jsonl")
    kept = [(row["meta"]["item"], row["meta"]["teacher"], row["meta"]["sample"]) for row in rows]
    assert kept == [
        ("i1", "zai-org/GLM-5.3", 0),
        ("i1", "mistral-large-4-0", 0),
        ("i2", "zai-org/GLM-5.3", 0),
        ("i2", "zai-org/GLM-5.3", 2),
    ]
    summary = json.loads((tmp_path / "teacher_summary.json").read_text(encoding="utf-8"))
    assert summary["rows"] == 4 and summary["zai-org/GLM-5.3"]["answers"] == 6
    assert KEY not in "".join(path.read_text(encoding="utf-8") for path in tmp_path.rglob("*.jsonl"))


@pytest.mark.parametrize(
    ("new", "old", "relies"),
    [
        (verdict(True), verdict(False, "AttributeError", "no attribute"), True),
        (verdict(True), verdict(True), False),
        (verdict(True), verdict(False, "Timeout", "exceeded 20 s", infra=True), False),
        (verdict(False, "AssertionError"), verdict(False, "AttributeError"), False),
    ],
)
def test_an_answer_relies_on_the_change_only_when_it_passes_new_and_really_fails_old(new, old, relies):
    assert relies_on_change(new, old) is relies


def test_teach_keeps_answers_failing_old_and_retries_old_infrastructure_failures(tmp_path, monkeypatch):
    out = tmp_path / "out"
    gate = {"rule": EXCEPTION_NAMES_CHANGE, "evidence": "names 'lcm'"}
    write_jsonl(out / "items.jsonl", [record("i1", "c1", verification={"gate": gate})])
    monkeypatch.setenv("BASETEN_API_KEY", KEY)
    monkeypatch.setenv("MISTRAL_API_KEY", KEY)
    # GLM: 1 passes NEW only, 3 fails NEW. Mistral: 0 passes both (hedged), 2 times out on OLD, then fails there.
    bodies = {"zai-org/GLM-5.3": ("return 1", "return 3"), "mistral-large-4-0": ("return 0", "return 2")}

    def fake_query(teacher, prompts, journal, *, samples, **options):
        done = {(r["id"], r["sample"]) for r in read_jsonl(journal)} if journal.exists() else set()
        rows = [
            {"id": "i1", "sample": sample, "error": "", "cost": 0.01,
             "text": f"```python\ndef period_of(cycles):\n    {bodies[teacher.model][sample]}\n```"}
            for sample in range(samples) if ("i1", sample) not in done
        ]  # fmt: skip
        with journal.open("a", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in rows)
        return {"budget_stop": False}

    sent, old_timeouts = [], {"return 2"}

    def fake_run(runtime, code, tests):
        body = code.strip().split("\n")[-1].strip()
        sent.append((runtime, body))
        if runtime == "py39":
            return verdict(body != "return 3")
        if body in old_timeouts:
            return verdict(False, "Timeout", "exceeded 20 s", infra=True)
        return verdict(body == "return 0", None if body == "return 0" else "AttributeError")

    monkeypatch.setattr(mass_cli, "query_teacher", fake_query)
    monkeypatch.setattr(mass_cli, "load_runner", lambda kit: fake_run)
    (tmp_path / "requests").mkdir()
    teach = ["teach", "--work", str(tmp_path), "--out", str(out), "--verify-kit", str(tmp_path)]

    def kept_and_counts():
        rows = read_jsonl(out / "teacher_rows.jsonl")
        summary = json.loads((tmp_path / "teacher_summary.json").read_text(encoding="utf-8"))
        counts = {
            name: (s["passed"], s["passed_old_too"], s["old_infra"], s["kept_rows"])
            for name, s in summary.items()
            if isinstance(s, dict)
        }
        return [(r["meta"]["teacher"], r["meta"]["sample"]) for r in rows], counts

    mass_cli.main(teach)
    assert sorted(body for runtime, body in sent if runtime == "py38") == ["return 0", "return 1", "return 2"]
    assert kept_and_counts() == (
        [("zai-org/GLM-5.3", 0)],
        {"zai-org/GLM-5.3": (1, 0, 0, 1), "mistral-large-4-0": (2, 1, 1, 0)},
    )
    sent.clear()
    old_timeouts.clear()
    mass_cli.main(teach)
    assert sent == [("py38", "return 2")]
    assert kept_and_counts() == (
        [("zai-org/GLM-5.3", 0), ("mistral-large-4-0", 1)],
        {"zai-org/GLM-5.3": (1, 0, 0, 1), "mistral-large-4-0": (2, 1, 0, 1)},
    )
    mass_cli.main(["report", "--work", str(tmp_path), "--out", str(out)])
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "| also passed OLD | OLD infra | items passed NEW |" in text
    assert "| mistral-large-4-0 | 2 | 2 | 2 | 1 | 0 | 1 | 1 |" in text


def test_longplan_keeps_reverified_rows_and_reuses_comments_by_row_content(tmp_path, monkeypatch):
    out = tmp_path / "out"
    items = [record("i1", "c1")]
    write_jsonl(out / "items.jsonl", items)
    answers = [f"```python\ndef period_of(cycles):\n    return {n}\n```" for n in (1, 2)]
    rows = [
        {"prompt": [*task_messages(items[0]), {"role": "assistant", "content": text}], "meta": {"item": "i1"}}
        for text in answers
    ]
    plans = {answers[0]: PLAN, answers[1]: PLAN.replace("f now", "g now")}
    asked = []

    def fake_annotate(rows, numbers, journal, *, known, **options):
        asked.append((journal.name, sorted(known)))
        fresh = {n: plans[rows[n]["prompt"][-1]["content"]] for n in numbers if n not in known}
        return {**known, **fresh}, {}

    monkeypatch.setenv("BASETEN_API_KEY", KEY)
    monkeypatch.setattr(mass_cli.rationale, "annotate", fake_annotate)
    monkeypatch.setattr(mass_cli, "load_runner", lambda kit: lambda runtime, code, tests: verdict("return 1" in code))
    command = ["longplan", "--work", str(tmp_path), "--out", str(out), "--verify-kit", str(tmp_path)]
    write_jsonl(out / "teacher_rows.jsonl", rows)
    mass_cli.main(command)
    kept = read_jsonl(out / "teacher_rows_longplan.jsonl")
    assert (
        len(kept) == 1
        and kept[0]["prompt"][-1]["content"] == f"```python\n{PLAN}\ndef period_of(cycles):\n    return 1\n```"
    )
    assert kept[0]["meta"]["longplan_annotator"] == "zai-org/GLM-5.3"
    write_jsonl(out / "teacher_rows.jsonl", rows[::-1])
    mass_cli.main(command)
    assert asked[1][1] == [0, 1] and asked[0][0] != asked[1][0]
    again = read_jsonl(out / "teacher_rows_longplan.jsonl")
    assert again[0]["prompt"][-1]["content"] == kept[0]["prompt"][-1]["content"]


def test_api_stages_refuse_to_run_beside_one_another(tmp_path):
    (tmp_path / "requests").mkdir()
    with (tmp_path / "requests" / ".lock").open("w") as handle:
        mass_cli._lock_exclusive(handle)
        with pytest.raises(SystemExit, match="one at a time"):
            mass_cli.main(["draft", "--work", str(tmp_path)])


def test_assemble_refuses_drafts_changed_after_verification(tmp_path):
    item = record("i1", "c1")
    write_jsonl(tmp_path / "drafts" / "mined.jsonl", [item])
    write_jsonl(tmp_path / "verification.jsonl", [{"id": "i1", "record_sha256": "stale", "gate": {"kept": True}}])
    arena = tmp_path / "arena.jsonl"
    write_jsonl(arena, [])
    with pytest.raises(SystemExit, match="changed after verification"):
        mass_cli.main(["assemble", "--work", str(tmp_path), "--out", str(tmp_path / "out"), "--arena", str(arena)])


def test_a_report_at_the_length_limit_counts_as_cut():
    # Every group shown names the change; a group cut off after them could have been an unrelated error.
    message = f"{MARKER}0 AttributeError: module 'math' has no attribute 'lcm' | 1 ValueError: lcm " + "x" * 300
    old = verdict(False, "AttributeError", "module 'math' has no attribute 'lcm'")
    result = decide(old, verdict(True), verdict(False, "AssertionError", message[:300]), REFERENCE, NAMES)
    assert (result.kept, result.rule) == (False, "diagnostic_truncated")


@pytest.mark.parametrize(
    "message",
    [
        "'type' object is not subscriptable",
        "name 'x' is not defined",
        "unsupported operand type(s) for +: 'int' and 'str'",
        "__init__() got an unexpected keyword argument 'flag'",
    ],
)
def test_generic_code_spans_tie_no_unrelated_error(message):
    names = change_names(
        "math.lcm", "Takes ``type``, ``name``, ``int`` and ``__init__``.", module="math", api="math.lcm"
    )
    assert names.spans == ()
    diagnostic = verdict(False, "AssertionError", f"{MARKER}0 TypeError: {message}")
    result = decide(verdict(False, "TypeError", message), verdict(True), diagnostic, REFERENCE, names)
    assert result.rule == "old_failure_unrelated"


def test_the_diagnostic_keeps_the_decorators_of_a_definition():
    tests = "import functools\n@functools.lru_cache(maxsize=None)\ndef twice(x):\n    return 2 * x\nassert twice.cache_info().hits == 0\n"
    assert "@functools.lru_cache" in diagnostic_tests(tests)
    assert run_diagnostic(tests)["passed"]


def test_scope_writes_the_in_scope_changes(tmp_path):
    path = tmp_path / "mined.jsonl"
    write_jsonl(path, [MINED, {**MINED, "version_new": "3.12"}, {**MINED, "module": "socket", "function": "socket.x"}])
    mass_cli.main(["scope", "--work", str(tmp_path), "--mined", str(path)])
    assert [row["function"] for row in read_jsonl(tmp_path / "changes.jsonl")] == ["math.lcm"]
    summary = json.loads((tmp_path / "scope.json").read_text(encoding="utf-8"))
    assert summary["dropped"] == {"module_unreachable": 1, "version_out_of_scope": 1}


def test_the_report_says_not_run_for_missing_stages_and_counts_what_ran(tmp_path):
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    (work / "verification_summary.json").write_text(
        json.dumps({"library:numpy": {"kept": 3, "fails_new": 1}, "rule": {"exception_names_change": 3}}),
        encoding="utf-8",
    )
    preface = tmp_path / "status.md"
    preface.write_text("Status: no keys.", encoding="utf-8")
    mass_cli.main(["report", "--work", str(work), "--out", str(out), "--preface", str(preface)])
    text = (out / "report.md").read_text(encoding="utf-8")
    assert text.startswith("# Mass real-change pool\n\nStatus: no keys.\n\n## Funnel")
    assert "| numpy | 1 | 3 |" in text and "Helper drafting: not run." in text
    assert "## Teachers\n\nNot run." in text and "- rows: not run" in text and "| baseten | 0.0000 | 40.0 |" in text


def test_a_variant_rerun_keeps_the_variants_of_changes_already_complete(tmp_path, monkeypatch):
    first = mined_change(MINED)
    second = mined_change({**MINED, "function": "math.isqrt", "text": "Added ``math.isqrt``."})
    write_jsonl(tmp_path / "changes.jsonl", [first.to_json(), second.to_json()])
    tasks = [record(f"{change.id}-1", change.id) for change in (first, second)]
    write_jsonl(tmp_path / "drafts" / "mined.jsonl", tasks)
    done = record(f"{first.id}-2", first.id, source="mined-variants", task_variant=2)
    write_jsonl(tmp_path / "drafts" / "mined-variants.jsonl", [done])
    kept = {"gate": {"kept": True}}
    write_jsonl(tmp_path / "verification.jsonl", [{"id": r["id"], **kept} for r in (*tasks, done)])
    monkeypatch.setenv("BASETEN_API_KEY", KEY)
    asked = []

    def fake_ask(prompts, journal, *, model, provider, **options):
        asked.extend(prompt["id"] for prompt in prompts)
        return {second.id: draft_reply()}, {}

    monkeypatch.setattr(mass_cli, "ask_helper", fake_ask)
    mass_cli.main(["variant", "--work", str(tmp_path)])
    assert asked == [second.id]
    variants = read_jsonl(tmp_path / "drafts" / "mined-variants.jsonl")
    assert [(r["id"], r["task_variant"]) for r in variants] == [(done["id"], 2), (f"{second.id}-2", 2)]
