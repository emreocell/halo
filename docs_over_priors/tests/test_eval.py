import pytest

from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.eval import calibration
from docs_over_priors.eval.breakdown import format_breakdown, pass_counts, pooled
from docs_over_priors.pool import POOL_BY_NAME

ROWS = [
    {"id": "a", "family": "rename", "difficulty": 2, "control": False, "family_seen": True, "outcomes": [True, False]},
    {"id": "b", "family": "semantic_tweak", "difficulty": 3, "control": False, "family_seen": False, "outcomes": [False]},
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


def test_evaluate_scores_each_sampled_answer_in_the_sandbox(row):
    answers = [f"```python\n{row['reference_solution']}```", f"```python\n{row['naive_solution']}```", "no code"]
    result = calibration.evaluate(ScriptedClient(answers), row, 0.7, 3)
    assert result["outcomes"] == [True, False, False]
    assert result["statuses"][2] == "no_code"
    assert result["tokens"] == 123
