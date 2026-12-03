import json
from pathlib import Path

import pytest

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.data_pipeline.leakage import LeakageError
from docs_over_priors.eval import humaneval
from docs_over_priors.eval.contamination import CODE, PROSE
from docs_over_priors.general_tasks import chat_prompt, load_tasks
from docs_over_priors.harness.expectations import suite_from_data
from docs_over_priors.modal.replay_datasets import validate_replay_row
from docs_over_priors.replay import cli, mbpp, overlap
from docs_over_priors.replay.tasks import GENERAL, MBPP, find_reference_problem, general_replay_tasks, item_record

HUMANEVAL_PROMPT = (
    'def below_zero(operations: list) -> bool:\n    """ You are given a list of deposit and withdrawal operations on a '
    "bank account that starts with zero balance. Your task is to detect if at any point the balance of account falls "
    'below zero, and at that point function should return True. Otherwise it should return False.\n    """\n'
)
HUMANEVAL_SOLUTION = (
    "    balance = 0\n    for op in operations:\n        balance += op\n        if balance < 0:\n"
    "            return True\n    return False\n"
)


def mbpp_row(**overrides) -> dict:
    row = {
        "task_id": 700,
        "text": "Write a function to  return the pair of minimum and maximum of a list.",
        "code": "def min_max(values):\r\n    return (min(values), max(values))",
        "test_list": [
            "assert min_max([3, 1, 2]) == (1, 3)",
            "assert min_max([5]) == (5, 5)",
            "assert min_max([-1, 4, 0]) == (-1, 4)",
        ],
        "test_setup_code": "",
        "challenge_test_list": [],
    }
    return {**row, **overrides}


@pytest.fixture
def humaneval_file(tmp_path: Path) -> Path:
    path = tmp_path / "HumanEval.jsonl"
    write_jsonl(
        path,
        [
            {
                "task_id": "HumanEval/3",
                "prompt": HUMANEVAL_PROMPT,
                "entry_point": "below_zero",
                "canonical_solution": HUMANEVAL_SOLUTION,
                "test": "def check(candidate):\n    assert candidate([1, -2]) is True\n",
            }
        ],
    )
    return path


@pytest.fixture
def held_out(humaneval_file: Path, tmp_path: Path) -> overlap.HeldOut:
    return overlap.load_held_out(humaneval.Options(humaneval_file, tmp_path, humaneval.DEFAULT_MAX_NEW_TOKENS))


def test_convert_stores_the_asserts_as_a_suite_and_shows_the_first_as_an_example():
    task = mbpp.convert(mbpp_row(), "train")
    assert (task.id, task.source, task.split) == ("mbpp-700", MBPP, "train")
    assert task.signature == "min_max(values)"
    assert task.statement == (
        "Write a function to return the pair of minimum and maximum of a list.\n"
        "Example: `assert min_max([3, 1, 2]) == (1, 3)`"
    )
    assert "\r" not in task.reference_solution
    suite = suite_from_data(task.tests)
    assert suite.entry_point == "min_max"
    assert [(case.args, case.expected) for case in suite.cases] == [
        (([3, 1, 2],), (1, 3)),
        (([5],), (5, 5)),
        (([-1, 4, 0],), (-1, 4)),
    ]
    user = item_record(task)["prompt"][1]["content"]
    assert user == chat_prompt(task.statement, "min_max(values)")[1]["content"]


def test_convert_reads_truth_and_identity_asserts():
    row = mbpp_row(
        code="def is_even(n):\n    return n % 2 == 0\n",
        test_list=["assert is_even(4)", "assert not is_even(3)", "assert is_even(0) is True"],
    )
    suite = suite_from_data(mbpp.convert(row, "validation").tests)
    assert [case.expected for case in suite.cases] == [True, False, True]


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"test_list": ["assert min_max([Pair(1, 2)]) == 1"]}, mbpp.NON_LITERAL),
        ({"test_list": ["assert min_max([1]) == (1, 1)", "assert other([1]) == 1"]}, mbpp.ENTRY_POINT),
        ({"test_list": ["assert min_max([1]) == {1}"]}, mbpp.UNENCODABLE),
        ({"test_list": ["assert round(min_max([1]), 2) == 1"]}, mbpp.NON_LITERAL),
        ({"test_list": ["assert min_max([1])[0] == 1"]}, mbpp.TEST_SHAPE),
        ({"test_list": ["assert min_max([1]) < 2"]}, mbpp.TEST_SHAPE),
        ({"test_setup_code": "import os"}, mbpp.SETUP_CODE),
        ({"code": "min_max = lambda values: (min(values), max(values))"}, mbpp.ENTRY_POINT),
    ],
)
def test_convert_refuses_tests_that_do_not_fit_a_suite(overrides, reason):
    with pytest.raises(mbpp.Unconvertible) as raised:
        mbpp.convert(mbpp_row(**overrides), "train")
    assert raised.value.reason == reason


def test_the_test_split_is_never_fetched(tmp_path):
    assert "test" not in mbpp.SPLIT_SHA256
    with pytest.raises(ValueError, match="not used for training"):
        mbpp.fetch_split("test", tmp_path)


@pytest.mark.parametrize(
    ("code", "problem"),
    [
        ("def min_max(values):\n    return (min(values), max(values))\n", None),
        ("def min_max(values):\n    return (max(values), min(values))\n", "reference_failed"),
        ("import os\n\ndef min_max(values):\n    return (min(values), max(values))\n", "reference_rejected"),
    ],
)
def test_reference_gate_runs_the_reference_in_the_sandbox(code, problem):
    assert find_reference_problem(mbpp.convert(mbpp_row(code=code), "train")) == problem


def test_reference_gate_drops_a_suite_a_trivial_answer_passes():
    row = mbpp_row(
        code="def copy_list(items):\n    return list(items)\n",
        test_list=[
            "assert copy_list([3, 1]) == [3, 1]",
            "assert copy_list([]) == []",
            "assert copy_list([[2]]) == [[2]]",
        ],
    )
    assert find_reference_problem(mbpp.convert(row, "train")) == "trivial_passed"


def test_general_replay_tasks_never_include_the_eval_split():
    tasks = general_replay_tasks()
    assert len(tasks) == 100
    assert {task.source for task in tasks} == {GENERAL}
    assert {task.id for task in tasks}.isdisjoint(task.id for task in load_tasks("eval"))


def test_general_replay_statements_are_not_near_duplicates_of_held_out_tasks(held_out):
    tasks = general_replay_tasks()
    for name, texts in (
        (PROSE, {task.id: task.statement for task in tasks}),
        (CODE, {task.id: task.reference_solution for task in tasks}),
    ):
        flagged, _ = overlap.find_near_duplicates(texts, name, held_out)
        assert flagged == {}


def test_near_duplicate_gate_flags_planted_copies_of_held_out_text(held_out):
    evaluation = load_tasks("eval")[0]
    statements = {
        "copy-of-general-eval": evaluation.prompt.replace(".", " ."),
        "copy-of-humaneval": "Given deposits and withdrawals: " + HUMANEVAL_PROMPT.split('"""')[1],
        "unrelated": "Write a function to count the vowels in a string.\nExample: `assert vowels('ab') == 1`",
    }
    flagged, summary = overlap.find_near_duplicates(statements, PROSE, held_out)
    assert flagged["copy-of-general-eval"]["held_out"] == f"{evaluation.id}#statement"
    assert flagged["copy-of-humaneval"]["held_out"] == "HumanEval/3#prompt"
    assert "unrelated" not in flagged
    assert summary["flagged"] == 2

    renamed = HUMANEVAL_SOLUTION.replace("op", "change")
    answers = {"near-copy": f"def f(operations):\n{HUMANEVAL_SOLUTION}", "renamed": f"def f(ops):\n{renamed}"}
    flagged, _ = overlap.find_near_duplicates(answers, CODE, held_out)
    assert set(flagged) == {"near-copy"}


def test_identical_held_out_prompts_are_refused(held_out):
    evaluation = load_tasks("eval")[0]
    record = {"id": "leak", "prompt": chat_prompt(evaluation.prompt, evaluation.signature)}
    with pytest.raises(LeakageError, match="leak"):
        overlap.require_distinct_prompts([record], held_out)
    humaneval_record = {"id": "he", "prompt": humaneval.build_messages({"prompt": HUMANEVAL_PROMPT})}
    with pytest.raises(LeakageError):
        overlap.require_distinct_prompts([humaneval_record], held_out)


def answer(code: str) -> str:
    return f"Here is the function.\n\n```python\n{code}```\n"


def test_rows_keep_at_most_two_distinct_passing_answers_per_task(tmp_path, humaneval_file):
    general = general_replay_tasks()[0]
    tasks = [general, mbpp.convert(mbpp_row(), "train")]
    items = tmp_path / "items.jsonl"
    write_jsonl(items, [item_record(task) for task in tasks])
    good = "def min_max(values):\n    return (min(values), max(values))\n"
    samples = {
        general.id: [answer(general.reference_solution), "no code", "no code", "no code"],
        "mbpp-700": [answer(good), answer(good + "\n"), answer(good.replace("values", "xs")), answer("x = 1\n")],
    }
    write_jsonl(tmp_path / "samples.jsonl", [{"id": key, "completions": value} for key, value in samples.items()])
    verdicts = {general.id: [True, False, False, False], "mbpp-700": [True, True, True, False]}
    write_jsonl(
        tmp_path / "scores.jsonl",
        [
            {"id": key, "index": index, "passed": passed, "status": "passed" if passed else "failed"}
            for key, value in verdicts.items()
            for index, passed in enumerate(value)
        ],
    )
    out, report_path = tmp_path / "replay.jsonl", tmp_path / "report.json"
    argv = [
        "rows",
        *("--items", str(items), "--samples", str(tmp_path / "samples.jsonl")),
        *("--scores", str(tmp_path / "scores.jsonl"), "--out", str(out), "--report", str(report_path)),
        *("--humaneval-data", str(humaneval_file), "--cache-dir", str(tmp_path)),
    ]
    assert cli.main(argv) == 0

    rows = read_jsonl(out)
    for number, row in enumerate(rows):
        validate_replay_row(row, f"row {number}")
        assert row["prompt"][0]["content"] == SYSTEM_MESSAGE
    answers = [row["prompt"][-1]["content"] for row in rows]
    assert answers == [samples[general.id][0], samples["mbpp-700"][0], samples["mbpp-700"][2]]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["sources"][MBPP] | {"statuses": None} == {
        "tasks": 1,
        "completions": 4,
        "passed": 3,
        "pass_rate": 0.75,
        "tasks_with_a_pass": 1,
        "tasks_all_passed": 0,
        "statuses": None,
        "rows": 2,
    }
    assert report["sources"][GENERAL]["rows"] == 1

    with pytest.raises(ValueError, match="never overwritten"):
        cli.main(argv)
