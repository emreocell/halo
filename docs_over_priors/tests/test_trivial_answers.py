import json

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.harness import wire
from docs_over_priors.harness.expectations import Case, Suite
from docs_over_priors.realchange import mass_cli
from docs_over_priors.realchange.mass_items import judge_record, verification_runs
from docs_over_priors.realchange.strict_gate import EXCEPTION_NAMES_CHANGE, MARKER
from docs_over_priors.realchange.trivial_answers import (
    BATTERY_ENTRY_POINT,
    BATTERY_UNAVAILABLE,
    TRIVIAL_ANSWER_PASSES,
    battery_job,
    battery_tests,
    constant_expected,
    expected_literals,
    judge_battery_run,
    parse_passers,
)
from docs_over_priors.realchange.verification import BATTERY, SCORING_RUNTIME, build_jobs, job_id, judge_all, suite_of
from docs_over_priors.tests.test_realchange_mass import record, verdict
from docs_over_priors.tests.test_realchange_verification import GOOD, MISSING, candidate, draft, matrix, run_result


def battery_verdict(reference: str, tests: str, entry_point: str) -> dict:
    """The verdict verify-kit would report for `battery_tests`, run here on this file's own trusted fixtures."""
    scope = {"__name__": "__main__"}
    exec(compile(reference, "<reference>", "exec"), scope)
    try:
        exec(compile(battery_tests(tests, entry_point), "<tests>", "exec"), scope)
    except AssertionError as error:
        return verdict(False, "AssertionError", str(error)[:300])
    return verdict(True)


@pytest.mark.parametrize(
    ("reference", "tests", "labels"),
    [
        ("def ok(x):\n    return x > 0\n", "assert ok(1) == True\nassert ok(5) == True\n", ["return True", "return 1"]),
        ("def same(a, b):\n    return b\n", "assert same(1, 2) == 2\nassert same(3, 4) == 4\n", ["return the last argument", "return argument 2"]),
        ("def order(xs):\n    return sorted(xs)\n", "assert order([3, 1, 2]) == [1, 2, 3]\nassert order([2]) == [2]\n", ["return sorted(the first argument)"]),
        ("def code(n):\n    return 42\n", "assert code(1) == 42\nassert code(7) == 42\n", ["return 42"]),
        ("def by_key(x, *, key):\n    return key\n", "assert by_key(1, key='a') == 'a'\nassert by_key(2, key='b') == 'b'\n", ["return the last argument", "return argument 2"]),
    ],
)  # fmt: skip
def test_the_battery_names_every_trivial_answer_that_passes_every_assert(reference, tests, labels):
    assert parse_passers(battery_verdict(reference, tests, reference.split()[1].split("(")[0])) == labels


class Table:
    """A mapping-like argument whose reversal raises KeyError, which the battery's transforms do not catch."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        return self.rows[key]


def test_an_echo_is_caught_even_when_a_transform_of_another_argument_raises():
    reference = "def first(table, n):\n    return n\n"
    tests = "assert first(Table({'a': 1}), 2) == 2\nassert first(Table({'b': 2}), 5) == 5\n"
    scope = {"__name__": "__main__", "Table": Table}
    exec(compile(reference, "<reference>", "exec"), scope)
    with pytest.raises(AssertionError) as caught:
        exec(compile(battery_tests(tests, "first"), "<tests>", "exec"), scope)
    assert parse_passers(verdict(False, "AssertionError", str(caught.value))) == [
        "return the last argument",
        "return argument 2",
    ]


def test_a_report_cut_at_the_message_limit_marks_its_last_label():
    labels = parse_passers(verdict(False, "AssertionError", ("dop-trivial=" + "return 'x' | " * 30)[:300]))
    assert labels[0] == "return 'x'" and labels[-1].endswith(" (cut)")


def test_the_battery_leaves_discriminating_tests_alone_and_runs_their_setup():
    reference = "import math\n\ndef period_of(cycles):\n    return math.lcm(*cycles)\n"
    tests = "import math\nCASES = [([4, 6], 12), ([3], 3)]\nfor cycles, want in CASES:\n    assert period_of(cycles) == want\nassert period_of([]) == 1\n"
    assert parse_passers(battery_verdict(reference, tests, "period_of")) == []


def test_a_constant_is_found_only_when_every_assert_expects_one_literal():
    assert constant_expected("assert f(1) == [0]\nassert f(2) == [0]\n", "f") == "[0]"
    assert constant_expected("assert f(1) is True\nassert True == f(2)\n", "f") == "True"
    assert constant_expected("assert f(1) == [0]\nassert f(2) == [1]\n", "f") == ""
    assert constant_expected("assert f(1) == 0\nassert len(f(2)) == 1\n", "f") == ""
    assert constant_expected("x = 3\n", "f") == ""


def test_literal_candidates_come_from_every_comparing_assert_once_per_value():
    tests = "x = 3\nassert 'a' == f(x)\nassert f(1) == \"a\"\nassert len(f(2)) == 1\nassert f(4) is None\n"
    assert expected_literals(tests, "f") == {"return 'a'": '("a")', "return None": "(None)"}
    joined = 'assert f(1) == ("ab"\n                "cd")\nassert f(2) == "abcd"\n'
    assert constant_expected(joined, "f") == "'abcd'" and list(expected_literals(joined, "f")) == ["return 'abcd'"]
    assert expected_literals("assert f(1) == g(2)\n", "f") == {}


@pytest.mark.parametrize(
    ("result", "labels"),
    [
        (verdict(True), []),
        (verdict(False, "AssertionError", f"{'dop-trivial='}return 0 | return []"), ["return 0", "return []"]),
        (verdict(False, "Timeout", "no verdict", infra=True), None),
        (verdict(False, "NameError", "name 'f' is not defined"), None),
        (verdict(False, "AssertionError", "plain assert"), None),
    ],
)
def test_parse_passers_tells_trivial_from_clean_from_not_run(result, labels):
    assert parse_passers(result) == labels


def suite_answers(*answers: dict) -> dict:
    return run_result(outcomes=[["ok", wire.encode(answer)] for answer in answers])


def test_a_suite_battery_run_is_judged_against_every_case():
    suite = Suite((Case((1,), True), Case((2,), True)), entry_point="f")
    job = battery_job("item", suite, ["3.12"])
    assert job["entry_point"] == BATTERY_ENTRY_POINT and job["calls"] == [wire.encode([1]), wire.encode([2])]
    answers = suite_answers({"return True": True, "return 0": 0}, {"return True": True, "return 0": 0})
    assert judge_battery_run(answers, suite) == ["return True"]
    assert judge_battery_run(suite_answers({"return 0": 0}, {"return 0": 0}), suite) == []
    assert judge_battery_run(run_result("timeout"), suite) is None
    assert judge_battery_run(suite_answers({"return True": True}), suite) is None
    assert judge_battery_run(None, suite) is None


def strict_kept_verdicts(runs) -> dict:
    message = f"{MARKER}0,1,2,3 AttributeError: module 'math' has no attribute 'lcm'"
    return {
        runs.old.key: verdict(False, "AttributeError", "module 'math' has no attribute 'lcm'"),
        runs.new.key: verdict(True),
        runs.diagnostic.key: verdict(False, "AssertionError", message),
    }


def test_the_mass_gate_without_the_battery_judges_exactly_as_before():
    item = record()
    runs = verification_runs(item)
    assert runs.battery is None and not runs.battery_requested
    judged = judge_record(item, runs, strict_kept_verdicts(runs))
    assert list(judged) == ["id", "candidate_id", "record_sha256", "verifykit_kept", "gate", "old", "new"] + [
        "diagnostic_old",
        "latest",
    ]
    assert judged["gate"]["kept"]


@pytest.mark.parametrize(
    ("battery", "kept", "rule"),
    [
        (verdict(True), True, EXCEPTION_NAMES_CHANGE),
        (verdict(False, "AssertionError", "dop-trivial=return 1"), False, TRIVIAL_ANSWER_PASSES),
        (verdict(False, "Timeout", "", infra=True), False, BATTERY_UNAVAILABLE),
        (None, False, BATTERY_UNAVAILABLE),
    ],
)
def test_the_mass_gate_with_the_battery_drops_a_strict_kept_draft_a_trivial_answer_passes(battery, kept, rule):
    item = record()
    runs = verification_runs(item, battery=True)
    assert runs.battery.runtime == item["runtime_new"] and runs.battery in runs.all()
    verdicts = strict_kept_verdicts(runs) | ({runs.battery.key: battery} if battery else {})
    judged = judge_record(item, runs, verdicts)
    assert (judged["gate"]["kept"], judged["gate"]["rule"]) == (kept, rule)
    assert judged["strict_gate"]["kept"] and judged["strict_gate"]["rule"] == EXCEPTION_NAMES_CHANGE


def judge_all_one(made, cand, results, *, battery):
    return judge_all([made], {cand.id: cand}, results, battery=battery)[0]


def test_the_suite_gate_adds_and_judges_a_battery_job_only_when_asked():
    cand = candidate()
    made = draft(cand=cand)
    assert len(build_jobs([made])) == 2
    jobs = build_jobs([made], battery=True)
    assert jobs[-1]["job"] == job_id(made, BATTERY) and jobs[-1]["interpreters"] == [SCORING_RUNTIME]
    results = matrix(made, {"3.9": MISSING, "3.10": GOOD, "3.11": GOOD, "3.12": GOOD})
    from_default = judge_all_one(made, cand, results, battery=False)
    assert from_default.kept and BATTERY not in from_default.statuses
    with pytest.raises(ValueError, match="no battery job"):
        judge_all_one(made, cand, results, battery=True)
    results[SCORING_RUNTIME]["runs"].append({**run_result("timeout"), "job": job_id(made, BATTERY)})
    assert judge_all_one(made, cand, results, battery=True).reason == BATTERY_UNAVAILABLE
    clean = suite_answers(*({"return []": []} for _ in suite_of(made).cases))
    results[SCORING_RUNTIME]["runs"][-1] = {**clean, "job": job_id(made, BATTERY)}
    assert judge_all_one(made, cand, results, battery=True).kept
    echo = suite_answers(*({"return the first argument": case.expected} for case in suite_of(made).cases))
    results[SCORING_RUNTIME]["runs"][-1] = {**echo, "job": job_id(made, BATTERY)}
    judged = judge_all_one(made, cand, results, battery=True)
    assert judged.reason == TRIVIAL_ANSWER_PASSES
    assert judged.statuses[BATTERY][SCORING_RUNTIME]["detail"] == "return the first argument"


def fake_verify_kit(calls: list[tuple[str, str]]):
    """verify-kit for two drafts of `record()`: OLD lacks `math.lcm`; the draft marked `# echo` has trivial tests."""

    def run_one(runtime, code, tests):
        kind = "battery" if "__dop_battery" in tests else "diagnostic" if "__dop_failures" in tests else runtime
        calls.append((kind, "echo" if "# echo" in code else "clean"))
        if kind == "battery":
            return verdict(True) if "# echo" not in code else verdict(False, "AssertionError", "dop-trivial=return 1")
        if kind == "diagnostic":
            return verdict(
                False, "AssertionError", f"{MARKER}0,1,2,3 AttributeError: module 'math' has no attribute 'lcm'"
            )
        if runtime == "py38":
            return verdict(False, "AttributeError", "module 'math' has no attribute 'lcm'")
        return verdict(True)

    return run_one


@pytest.mark.parametrize("battery", [False, True])
def test_verify_runs_the_battery_for_strict_kept_drafts_and_the_latest_runtime_for_kept_ones(
    tmp_path, monkeypatch, battery
):
    clean = record("rm-1-1", "rm-1")
    echo = record("rm-2-1", "rm-2", reference_code=clean["reference_code"] + "# echo\n")
    write_jsonl(tmp_path / "drafts" / "mined.jsonl", [clean, echo])
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(mass_cli, "load_runner", lambda kit: fake_verify_kit(calls))
    argv = ["verify", "--work", str(tmp_path), "--verify-kit", str(tmp_path), "--jobs", "1"]
    mass_cli.main(argv + (["--degenerate-battery"] if battery else []))
    judged = {row["id"]: row for row in read_jsonl(tmp_path / "verification.jsonl")}
    if not battery:
        assert ("battery", "clean") not in calls and ("py312", "echo") in calls
        assert all(
            row["gate"]["kept"] and "battery" not in row and "strict_gate" not in row for row in judged.values()
        )
        return
    assert calls.index(("battery", "clean")) < calls.index(("py312", "clean")) and ("py312", "echo") not in calls
    assert judged["rm-1-1"]["gate"]["kept"] and judged["rm-1-1"]["latest"]["passed"]
    assert judged["rm-2-1"]["gate"]["rule"] == TRIVIAL_ANSWER_PASSES and judged["rm-2-1"]["latest"] is None
    assert judged["rm-2-1"]["strict_gate"]["kept"] and judged["rm-2-1"]["battery"]["trivial"] == ["return 1"]
    summary = json.loads((tmp_path / "verification_summary.json").read_text(encoding="utf-8"))
    assert summary["outcome"] == {"kept": 1, TRIVIAL_ANSWER_PASSES: 1}
