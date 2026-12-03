import json
import urllib.error

import pytest

from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.eval import calibration
from docs_over_priors.eval.breakdown import format_breakdown, pass_counts, pooled
from docs_over_priors.pool import POOL_BY_NAME

ROWS = [
    {"id": "a", "family": "rename", "difficulty": 2, "control": False, "family_seen": True, "outcomes": [True, False]},
    {
        "id": "b",
        "family": "semantic_tweak",
        "difficulty": 3,
        "control": False,
        "family_seen": False,
        "outcomes": [False],
    },
    {"id": "a-control", "family": "rename", "difficulty": 2, "control": True, "family_seen": True, "outcomes": [True]},
]


def test_breakdown_separates_novelty_controls_and_pass_counts():
    report = format_breakdown(ROWS)
    assert "mutated  1/3 (33%)" in report
    assert "control  1/1 (100%)" in report
    assert "mutated seen_family: 1/2 (50%)" in report
    assert "mutated unseen_family: 0/1 (0%)" in report
    assert "family rename: mutated 1/2 (50%), control 1/1 (100%)" in report
    assert pass_counts(ROWS[:2]) == {0: 1, 1: 1}
    assert str(pooled([])) == "n/a"


def test_calibration_refuses_to_run_without_its_key(monkeypatch, tmp_path):
    monkeypatch.delenv("DOP_TEST_MISSING_KEY", raising=False)
    argv = ["--items", str(tmp_path / "x.jsonl"), "--results", str(tmp_path / "r.jsonl"), "--temperature", "0"]
    assert calibration.main([*argv, "--key-env", "DOP_TEST_MISSING_KEY"]) == 2


class ScriptedClient:
    def __init__(self, answers: list[str]):
        self.answers = answers

    def complete(self, messages, temperature, samples):
        return self.answers[:samples], 123, ""


@pytest.fixture(scope="module")
def row():
    item = generate_item(FAMILIES["rename"], POOL_BY_NAME["batched"], 1)
    parts = item.mutated
    return {
        "id": "rename-batched",
        "family": "rename",
        "control": False,
        "prompt": parts.prompt,
        "shim_source": parts.shim_source,
        "tests": parts.tests,
        "meta": parts.meta,
        "reference_solution": parts.reference_solution,
        "naive_solution": parts.naive_solution,
    }


class FixedClient:
    def __init__(self, answers: list[str]):
        self.answers = answers

    def complete(self, messages, temperature, samples):
        return self.answers, 123, ""


def test_evaluate_reports_a_wrong_number_of_answers_as_an_error():
    item = {
        "id": "x",
        "family": "rename",
        "control": False,
        "prompt": [],
        "shim_source": "",
        "tests": [],
        "meta": {"difficulty": 1, "family_seen": True, "layout": "l", "band": "b"},
    }
    for count in (1, 3):
        result = calibration.evaluate(FixedClient(["no code"] * count), item, 0.7, 2)
        assert result["error"] == f"{count} answers for 2 samples"
        assert result["outcomes"] == [] and result["tokens"] == 123
    matching = calibration.evaluate(FixedClient(["no code"] * 2), item, 0.7, 2)
    assert (matching["error"], matching["statuses"]) == ("", ["no_code", "no_code"])


def test_retries_wait_between_attempts_but_not_after_the_last_one(monkeypatch):
    def unavailable(request, timeout):
        raise urllib.error.HTTPError("u", 503, "busy", {}, None)

    sleeps = []
    monkeypatch.setattr(calibration.urllib.request, "urlopen", unavailable)
    monkeypatch.setattr(calibration.time, "sleep", sleeps.append)
    client = calibration.ChatClient("http://localhost", "m", "key", 10)
    assert client.complete([], 0.0, 1) == ([], 0, "http 503")
    assert sleeps == [2**attempt for attempt in range(calibration.MAX_ATTEMPTS - 1)]


def test_calibration_exits_nonzero_when_nothing_or_too_little_was_scored(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DOP_TEST_KEY", "unused")
    scored = {"family": "rename", "difficulty": 1, "control": False, "family_seen": True, "outcomes": [True]}

    def run(errors, total):
        items = tmp_path / "items.jsonl"
        items.write_text("".join(json.dumps({"id": index}) + chr(10) for index in range(total)), encoding="utf-8")
        rows = iter([{**scored, "tokens": 1, "error": "http 500" if index < errors else ""} for index in range(total)])
        monkeypatch.setattr(calibration, "evaluate", lambda *args: next(rows))
        argv = ["--items", str(items), "--results", str(tmp_path / "out.jsonl"), "--temperature", "0"]
        code = calibration.main([*argv, "--key-env", "DOP_TEST_KEY", "--workers", "1"])
        return code, capsys.readouterr().out

    assert run(0, 2)[0] == 0
    assert run(1, 2)[0] == 0
    assert run(2, 3)[0] == 1
    assert run(2, 2)[0] == 1
    code, printed = run(0, 0)
    assert code == 1
    assert f"max_tokens={calibration.DEFAULT_MAX_NEW_TOKENS}" in printed


def test_evaluate_scores_each_sampled_answer_in_the_sandbox(row):
    answers = [f"```python\n{row['reference_solution']}```", f"```python\n{row['naive_solution']}```", "no code"]
    result = calibration.evaluate(ScriptedClient(answers), row, 0.7, 3)
    assert result["outcomes"] == [True, False, False]
    assert result["statuses"][2] == "no_code"
    assert result["tokens"] == 123
