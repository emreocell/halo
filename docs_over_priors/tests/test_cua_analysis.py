import json
from unittest.mock import Mock

import pytest

from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import cua_analysis as analysis
from docs_over_priors.eval import run_eval
from docs_over_priors.tests.test_run_eval import cua_row


def test_eval_cli_records_cua_conditions_alongside_synthetic_answers(tmp_path, monkeypatch):
    arena = cua_row()
    key = arena["prog_syn_id"]
    monkeypatch.setattr(cua, "load_rows", lambda options: ([arena], "fixture"))
    monkeypatch.setattr(cua, "probe_modules", lambda: {})
    monkeypatch.setattr(cua, "check_references", lambda rows, workers: {key: cua.ReferenceCheck(True, True)})

    def judge(row, code, patched, limits, python):
        passed = patched and code.strip() == "answer = 1"
        return cua.ProgramRun(
            cua.RAN, "done", (("check", passed),), "" if passed else "AssertionError: wrong\nline two"
        )

    monkeypatch.setattr(cua, "run_program", judge)
    synthetic = {
        "id": "synthetic",
        "family": "rename",
        "function": "example",
        "control": False,
        "meta": {"difficulty": 3, "family_seen": True, "primary_family_seen": True},
        "prompt": [{"role": "system", "content": run_eval.SYSTEM_MESSAGE}],
        "tests": {},
        "shim_source": "",
    }
    responses = ["", "```python\nanswer = 1\n```", "```python\nanswer = 2\n```"]
    generator = Mock(side_effect=[[run_eval.Completion(text, 8, False)] for text in responses])
    generator.describe.return_value = {}
    path = tmp_path / "result.json"
    completions = tmp_path / "nested" / "all.jsonl"
    argv = [
        "--model",
        "fixture",
        "--seeds",
        "0",
        "--n",
        "1",
        "--workers",
        "1",
        "--external",
        "code_update_arena",
        "--out",
        str(path),
        "--completions-out",
        str(completions),
    ]
    assert (
        run_eval.main(argv, load_generator=lambda settings: generator, build_rows=lambda *args: ([synthetic], {})) == 0
    )

    rows = [json.loads(line) for line in completions.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert (rows[0]["id"], rows[0]["outcomes"], rows[0]["text"]) == ("synthetic", [False], "")
    records = {row["condition"]: row for row in rows[1:]}
    fresh, stale = records["documented"], records["undocumented"]
    for row in records.values():
        assert (row["benchmark"], row["id"], row["package"], row["update_type"]) == (
            "code_update_arena",
            key,
            "math",
            "modify-output-semantics",
        )
    assert (fresh["text"], fresh["code"], fresh["status"]) == (responses[1], "answer = 1\n", "scored")
    assert (fresh["new_all"], fresh["old_all"], fresh["upass"]) == (True, False, True)
    assert (stale["text"], stale["code"], stale["status"]) == (responses[2], "answer = 2\n", "failed")
    assert (stale["new_all"], stale["old_all"], stale["upass"]) == (False, None, False)
    assert stale["error"] == "AssertionError: wrong"
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["hygiene"]["rows"] == 1
    conditions = summary["external"]["code_update_arena"]["conditions"]
    assert conditions["documented"]["upass"]["passed"] == 1
    assert conditions["undocumented"]["pass"]["passed"] == 0


def cua_record(item="a", **changes):
    return {
        "id": item,
        "benchmark": "code_update_arena",
        "condition": "documented",
        "package": "pkg",
        "update_type": "modify-output-semantics",
        "status": "failed",
        "new_all": False,
        "old_all": None,
        "error": "test_1: AssertionError: bad result",
        "code": None,
        **changes,
    }


@pytest.mark.parametrize(
    ("fields", "category"),
    [
        ({"new_all": True, "old_all": False}, "upass"),
        ({"new_all": True, "old_all": True}, "conflict_insensitive"),
        ({"status": "no_code"}, "no_code_or_truncated"),
        ({"status": "rejected", "error": "does not parse: IndentationError"}, "syntax"),
        ({"status": "rejected", "error": "use of 'eval'"}, "screen_rejection"),
        ({"error": "test_value: TypeError: f() got an unexpected keyword argument 'axis'"}, "call_arguments"),
        ({"error": "test_value: ValueError: too many values to unpack (expected 2)"}, "type_or_shape"),
        ({"error": "test_value: AttributeError: 'list' object has no attribute 'shape'"}, "type_or_shape"),
        ({"error": "test_value: ImportError: cannot import name 'T'"}, "import_or_name"),
        ({"error": "test_value: AssertionError: expected 1, got 2"}, "result_mismatch"),
        ({"error": "test_value: ValueError: negative count"}, "value_or_runtime_error"),
        ({"error": "no result within 2s"}, "generation_or_execution_issue"),
        ({"error": "AssertionError: Expected (1, 2), but got (2, 1)"}, "result_mismatch"),
        ({"error": "AssertionError: Expected [[1, 2]], but got [[2, 1]]"}, "result_mismatch"),
        ({"error": ""}, "unresolved"),
    ],
)
def test_classify_recorded_symptoms(fields, category):
    assert analysis.classify(cua_record(**fields)) == category


def test_a_pass_whose_stale_run_was_unavailable_is_neither_upass_nor_conflict_insensitive(tmp_path):
    unrun = {"new_all": True, "old_all": None, "stale_unrun": True, "status": "stale_unrun"}
    assert analysis.classify(cua_record(**unrun)) == "stale_run_unavailable"
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(cua_record(**unrun)), encoding="utf-8")
    sample = analysis.load_run(path)[("documented", "a")].samples[0]
    assert (sample.category, sample.passed, sample.upass) == ("stale_run_unavailable", True, None)
    # Without the marker the same fields stay invalid: a pass needs a stale result.
    path.write_text(json.dumps(cua_record(new_all=True, old_all=None)), encoding="utf-8")
    with pytest.raises(ValueError, match="two-environment"):
        analysis.load_run(path)


def test_rename_requires_an_old_call_without_a_new_call():
    row = cua_record(update_type="modify-function-name", api_path="lib.old", signature="def lib.new(x)")
    for code in ("import lib as m\nm.old(x)", "from lib import old as f\nf(x)"):
        assert analysis.classify({**row, "code": code}) == "old_api_called"
    for code in ("# lib.old(x)\nlib.new(x)", "lib.old(x)\nlib.new(x)", 'print("lib.old(x)")', "other.old(x)"):
        assert analysis.classify({**row, "code": code}) == "result_mismatch"


def test_test_signature_conflict_requires_specific_evidence():
    row = cua_record(error="TypeError: solve() missing 1 required positional argument: 'dim'")
    item = {"solution_signature": "def solve(x, dim):", "unit_tests": "def test_f():\n    solve(3)"}
    assert analysis.classify(row, item) == "test_signature_conflict"
    for tests in ("solve(3, 4)", "solve(*inputs)", "solve(x=3, dim=1)", "solve(3)\nsolve(3, 4)"):
        assert analysis.classify(row, {**item, "unit_tests": tests}) == "call_arguments"
    assert analysis.classify({**row, "error": row["error"].replace("solve()", "helper()")}, item) == "call_arguments"


def test_paired_cli_uses_condition_and_id_and_reports_unmatched(tmp_path, capsys):
    base = tmp_path / "base.jsonl"
    ref = tmp_path / "ref.jsonl"
    both = {"new_all": True, "old_all": True}
    upass = {"new_all": True, "old_all": False}
    before = [cua_record("a", **both), cua_record("a", condition="undocumented", **upass), cua_record("b")]
    after = [cua_record("c"), cua_record("a", condition="undocumented"), cua_record("a", **upass)]
    for path, rows in ((base, before), (ref, after)):
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    analysis.main(["--runs", f"base={base}", f"ref={ref}"])
    report = json.loads(capsys.readouterr().out)
    assert report["runs"]["base"]["documented"]["total"] == 2
    paired = report["comparisons"]["ref"]
    doc = paired["documented"]
    assert (doc["paired"], doc["baseline_only"], doc["candidate_only"]) == (1, ["b"], ["c"])
    assert doc["upass"]["fixed"] == [{"id": "a", "before": "conflict_insensitive", "after": "upass"}]
    assert doc["pass"] == {"fixed": [], "broken": []}
    assert doc["category_delta_by_package"]["pkg"] == {"conflict_insensitive": -1, "upass": 1}
    assert doc["category_delta_by_update_type"]["modify-output-semantics"] == doc["category_delta_by_package"]["pkg"]
    assert paired["undocumented"]["pass"]["broken"] == paired["undocumented"]["upass"]["broken"]
    assert paired["undocumented"]["pass"]["broken"][0]["id"] == "a"


def test_standalone_joins_answers_by_id_and_skips_synthetic_rows(tmp_path):
    scores = tmp_path / "scores.jsonl"
    gens = tmp_path / "generations.jsonl"
    legacy = {
        "package": "pkg",
        "update_type": "modify-function-name",
        "api_path": "pkg.old",
        "has_code": True,
        "new_all": False,
        "old_all": False,
        "new_status": "ok",
        "new_err": "AssertionError",
    }
    rows = [{"id": "local", "family": "rename", "outcomes": [False]}, {**legacy, "id": "a"}, {**legacy, "id": "b"}]
    answers = [
        {"id": "b", "cond": "nodoc", "text": "~~~"},
        {"id": "a", "cond": "doc", "text": "```python\nimport pkg\npkg.old(0)\n```"},
    ]
    scores.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    gens.write_text("\n".join(map(json.dumps, answers)), encoding="utf-8")
    arena = {key: {"update": {**legacy, "signature": "pkg.new(x)"}} for key in ("a", "b")}
    run = analysis.load_run(scores, gens, arena)
    assert {key: row.category for key, row in run.items()} == {
        ("documented", "a"): "old_api_called",
        ("undocumented", "b"): "result_mismatch",
    }


def test_invalid_scores_never_become_failures_or_unpaired_wins(tmp_path):
    path = tmp_path / "records.jsonl"
    for rows, message in (
        ([cua_record(), cua_record()], "duplicate"),
        ([cua_record(new_all="false")], "two-environment"),
        ([cua_record(new_all=True, old_all=None)], "two-environment"),
        ([{"id": "synthetic", "family": "rename", "outcomes": [True]}], "no scored"),
    ):
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            analysis.load_run(path)


@pytest.mark.parametrize(
    ("condition", "usage", "reason"),
    [
        ("nodoc", {"completion_tokens": 10}, "generation condition"),
        ("doc", {"completion_tokens": 13}, "generation metadata"),
    ],
)
def test_mismatched_standalone_generations_are_rejected(tmp_path, condition, usage, reason):
    scores, gens = tmp_path / "score_doc.jsonl", tmp_path / "answers.jsonl"
    row = {"id": "a", "has_code": True, "new_status": "ok", "usage": {"completion_tokens": 10}}
    scores.write_text(json.dumps(row), encoding="utf-8")
    gens.write_text(json.dumps({"id": "a", "cond": condition, "usage": usage}), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        analysis.load_run(scores, gens)


def write_records(path, rows):
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return path


def test_samples_of_one_item_are_counted_apart_and_averaged_per_item(tmp_path):
    upass = {"new_all": True, "old_all": False}
    rows = [
        cua_record("a", sample=0, **upass),
        cua_record("a", sample=1),
        cua_record("a", sample=2, **upass),
        cua_record("b", sample=0),
        cua_record("b", sample=1),
        cua_record("b", sample=2),
    ]
    run = analysis.load_run(write_records(tmp_path / "records.jsonl", rows))
    item = run[("documented", "a")]
    assert [sample.upass for sample in item.samples] == [True, False, True]
    assert (item.pass_fraction, item.upass_fraction, item.category) == (2 / 3, 2 / 3, "upass")
    group = analysis.summarize(run)["documented"]
    assert (group["items"], group["total"]) == (2, 6)
    assert group["categories"] == {"upass": 2, "result_mismatch": 4}


def test_paired_cli_compares_per_item_fractions_when_there_are_several_samples(tmp_path, capsys):
    upass = {"new_all": True, "old_all": False}
    base = [cua_record("a", sample=index, **(upass if index == 0 else {})) for index in range(3)]
    ref = [cua_record("a", sample=index, **(upass if index < 2 else {})) for index in range(3)]
    paths = [write_records(tmp_path / f"{name}.jsonl", rows) for name, rows in (("base", base), ("ref", ref))]
    analysis.main(["--runs", f"base={paths[0]}", f"ref={paths[1]}"])
    doc = json.loads(capsys.readouterr().out)["comparisons"]["ref"]["documented"]
    assert doc["paired"] == 1
    assert doc["upass"]["fixed"] == [
        {"id": "a", "before": "result_mismatch", "after": "upass", "before_fraction": 1 / 3, "after_fraction": 2 / 3}
    ]
    assert doc["category_delta_by_package"]["pkg"] == {"upass": 1, "result_mismatch": -1}


def test_paired_cli_excludes_unavailable_upass_transitions(tmp_path, capsys):
    upass = {"new_all": True, "old_all": False}
    unrun = {"new_all": True, "old_all": None, "stale_unrun": True, "status": "stale_unrun"}
    before = [cua_record("to-known", **unrun), cua_record("to-unknown", **upass), cua_record("pass-only", **unrun)]
    after = [cua_record("to-known", **upass), cua_record("to-unknown", **unrun), cua_record("pass-only")]
    base = write_records(tmp_path / "base.jsonl", before)
    ref = write_records(tmp_path / "ref.jsonl", after)

    analysis.main(["--runs", f"base={base}", f"ref={ref}"])

    doc = json.loads(capsys.readouterr().out)["comparisons"]["ref"]["documented"]
    assert doc["paired"] == 3
    assert doc["pass"] == {
        "fixed": [],
        "broken": [{"id": "pass-only", "before": "stale_run_unavailable", "after": "result_mismatch"}],
    }
    assert doc["upass"] == {"fixed": [], "broken": []}


def test_paired_cli_averages_upass_over_decided_samples(tmp_path, capsys):
    upass = {"new_all": True, "old_all": False}
    before = [
        cua_record(sample=0, **upass),
        cua_record(sample=1, new_all=True, stale_unrun=True, status="stale_unrun"),
        cua_record(sample=2),
    ]
    after = [before[0], cua_record(sample=1, **upass), before[2]]
    base = write_records(tmp_path / "base.jsonl", before)
    ref = write_records(tmp_path / "ref.jsonl", after)

    analysis.main(["--runs", f"base={base}", f"ref={ref}"])

    doc = json.loads(capsys.readouterr().out)["comparisons"]["ref"]["documented"]
    assert doc["pass"] == {"fixed": [], "broken": []}
    assert doc["upass"]["fixed"] == [
        {"id": "a", "before": "upass", "after": "upass", "before_fraction": 1 / 2, "after_fraction": 2 / 3}
    ]


def test_a_repeated_sample_index_or_an_invalid_one_is_refused(tmp_path):
    path = tmp_path / "records.jsonl"
    for rows, message in (
        ([cua_record(sample=0), cua_record(sample=0)], "duplicate"),
        ([cua_record(sample=-1)], "sample index"),
        ([cua_record(sample="0")], "sample index"),
    ):
        write_records(path, rows)
        with pytest.raises(ValueError, match=message):
            analysis.load_run(path)
