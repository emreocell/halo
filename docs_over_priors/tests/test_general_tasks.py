import ast
import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from docs_over_priors.build.conflict_filter import CONSTANT_EXPECTED, TRIVIAL_PASSED
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.records import read_jsonl
from docs_over_priors.data_pipeline.reference_sft import reference_answer
from docs_over_priors.general_tasks import chat_prompt, load_tasks
from docs_over_priors.general_tasks.verification import audit_tasks
from docs_over_priors.harness.expectations import suite_from_data, suite_to_data
from docs_over_priors.harness.extraction import extract_code_block

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_loader_returns_unique_tasks_with_typed_cases_and_matching_signatures():
    tasks = load_tasks()
    assert len(tasks) == 150
    assert [task.id for task in tasks] == sorted({task.id for task in tasks})
    assert len({task.prompt for task in tasks}) == len(tasks)
    assert len({task.category for task in tasks}) == 10
    assert set(Counter(task.category for task in tasks).values()) == {15}
    assert {task.difficulty for task in tasks} == {"easy", "medium", "hard"}

    for task in tasks:
        assert "lib_api" not in task.prompt + task.reference_solution
        suite = suite_from_data(task.tests)
        assert task.tests == suite_to_data(suite)
        assert 6 <= len(suite.cases) <= 10
        assert len({json.dumps(case["args"], sort_keys=True) for case in task.tests["cases"]}) == len(suite.cases)

        definitions = [node for node in ast.parse(task.reference_solution).body if isinstance(node, ast.FunctionDef)]
        (solve,) = [node for node in definitions if node.name == "solve"]
        params = [argument.arg for argument in solve.args.args]
        assert task.signature == f"solve({', '.join(params)})"
        assert all(len(case.args) == len(params) for case in suite.cases)


def test_replay_and_evaluation_are_disjoint_and_balanced():
    replay, evaluation = load_tasks("replay"), load_tasks("eval")
    assert len(replay) == 100
    assert len(evaluation) == 50
    assert {task.id for task in replay}.isdisjoint(task.id for task in evaluation)
    assert {task.prompt for task in replay}.isdisjoint(task.prompt for task in evaluation)
    assert {task.id for task in replay + evaluation} == {task.id for task in load_tasks()}
    for tasks, count in ((replay, 10), (evaluation, 5)):
        assert set(Counter(task.category for task in tasks).values()) == {count}
        assert {task.difficulty for task in tasks} == {"easy", "medium", "hard"}
    assert "general-arithmetic-pallets" in {task.id for task in replay}
    assert "general-arithmetic-meter" in {task.id for task in evaluation}

    with pytest.raises(ValueError, match="unknown general-task split"):
        load_tasks("train")


def test_every_reference_and_battery_passes_via_cli():
    result = subprocess.run(
        [sys.executable, "-m", "docs_over_priors.general_tasks", "--verify"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Checked 150 tasks, found 0 failures." in result.stdout


def test_audit_reports_wrong_reference_and_degenerate_suites():
    task = load_tasks()[0]
    wrong = replace(task, id="wrong", reference_solution="def solve(*args):\n    return None\n")
    echo_tests = {
        "compare": "exact",
        "cases": [{"args": [value], "expected": value} for value in range(6)],
    }
    echo = replace(task, id="echo", tests=echo_tests, reference_solution="def solve(value):\n    return value\n")
    constant_tests = {
        "compare": "exact",
        "cases": [{"args": [value], "expected": 42} for value in range(6)],
    }
    constant = replace(
        task, id="constant", tests=constant_tests, reference_solution="def solve(value):\n    return 42\n"
    )
    middle_tests = {
        "compare": "exact",
        "cases": [{"args": [None, value, None], "expected": value} for value in range(6)],
    }
    middle = replace(
        task, id="middle", tests=middle_tests, reference_solution="def solve(a, value, b):\n    return value\n"
    )

    problems = audit_tasks([wrong, echo, constant, middle])
    assert any(problem.startswith("wrong: reference failed:") for problem in problems)
    assert any(problem.startswith(f"echo: {TRIVIAL_PASSED}:") for problem in problems)
    assert any(problem.startswith(f"constant: {CONSTANT_EXPECTED}:") for problem in problems)
    assert [problem for problem in problems if problem.startswith("middle:")] == [
        f"middle: {TRIVIAL_PASSED}: return argument 2"
    ]


def test_cli_exports_the_pipeline_chat_and_scoring_formats(tmp_path):
    sft_path = tmp_path / "sft.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "docs_over_priors.general_tasks",
            "--emit-sft",
            str(sft_path),
            "--emit-eval",
            str(eval_path),
        ],
        cwd=REPO_ROOT,
        check=True,
        timeout=15,
    )
    replay = load_tasks("replay")
    evaluation = load_tasks("eval")
    sft_rows, eval_rows = read_jsonl(sft_path), read_jsonl(eval_path)
    train_prompts = set()
    for row, task in zip(sft_rows, replay, strict=True):
        assert set(row) == {"prompt"}
        system, user, assistant = row["prompt"]
        assert [system, user] == chat_prompt(task.prompt, task.signature)
        assert system == {"role": "system", "content": SYSTEM_MESSAGE}
        assert f"`{task.signature}`" in user["content"]
        assert "Answer with a single ```python code block." in user["content"]
        assert assistant == {"role": "assistant", "content": reference_answer(task.reference_solution)}
        assert extract_code_block(assistant["content"]).strip() == task.reference_solution.strip()
        train_prompts.add(user["content"])

    for row, task in zip(eval_rows, evaluation, strict=True):
        assert row == {
            "id": task.id,
            "category": task.category,
            "difficulty": task.difficulty,
            "prompt": chat_prompt(task.prompt, task.signature),
            "shim_source": "",
            "tests": task.tests,
        }
        assert [message["role"] for message in row["prompt"]] == ["system", "user"]
        assert row["prompt"][1]["content"] not in train_prompts
