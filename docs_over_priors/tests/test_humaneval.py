import gzip
import hashlib
import json
import urllib.error

import pytest

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.eval import cua_program, humaneval
from docs_over_priors.eval.code_update_arena import ExternalEvalUnavailable
from docs_over_priors.eval.cua_program import ProgramLimits, ProgramRun

ADD = {
    "task_id": "HumanEval/0",
    "prompt": 'def add(a, b):\n    """Return a + b."""\n',
    "entry_point": "add",
    "canonical_solution": "    return a + b\n",
    "test": "METADATA = {}\n\n\ndef check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-1, 1) == 0\n",
}
# The prompt defines a helper the answer may leave out, as several HumanEval prompts do.
WITH_HELPER = {
    "task_id": "HumanEval/1",
    "prompt": (
        "from typing import List\n\n\ndef twice(x):\n    return 2 * x\n\n\n"
        'def quad(xs: List[int]) -> List[int]:\n    """Multiply every element by four."""\n'
    ),
    "entry_point": "quad",
    "canonical_solution": "    return [twice(twice(x)) for x in xs]\n",
    "test": "def check(candidate):\n    assert candidate([1, 2]) == [4, 8]\n",
}
# Needs a builtin the screen refuses, like HumanEval/160.
USES_EVAL = {
    "task_id": "HumanEval/2",
    "prompt": 'def calc(text):\n    """Evaluate text."""\n',
    "entry_point": "calc",
    "canonical_solution": "    return eval(text)\n",
    "test": "def check(candidate):\n    assert candidate('1+1') == 2\n",
}
PROBLEMS = [ADD, WITH_HELPER, USES_EVAL]


def block(code: str) -> str:
    return f"Here it is:\n```python\n{code}```\n"


def write_dataset(path, problems=PROBLEMS):
    raw = gzip.compress("".join(json.dumps(problem) + "\n" for problem in problems).encode())
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_the_canonical_solution_passes_and_a_wrong_one_fails():
    assert humaneval.check_canonical(ADD).passed
    assert humaneval.check_canonical(WITH_HELPER).passed
    wrong = humaneval.judge_code(ADD, "def add(a, b):\n    return a - b\n")
    assert wrong.status == humaneval.FAILED and "AssertionError" in wrong.detail
    stub_only = humaneval.judge_code(ADD, ADD["prompt"])
    assert stub_only.status == humaneval.FAILED


def test_an_answer_may_rely_on_the_prompts_helper_and_imports():
    answer = block("def quad(xs):\n    return [twice(twice(x)) for x in xs]\n")
    assert humaneval.score_candidate(WITH_HELPER, answer).passed


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("no fence at all", "no_code"),
        (block("def add(a, b):\n    return a +\n"), "syntax_error"),
        (block("import hashlib\n\ndef add(a, b):\n    return a + b\n"), "rejected"),
        (block("def add(a, b):\n    return eval('a + b')\n"), "rejected"),
        (block("def add(a, b):\n    return a + b\n\nraise RuntimeError('at import')\n"), "error"),
        (block("def add(a, b):\n    return a + b\n") + block("def add(a, b):\n    return 0\n"), "no_code"),
        (block("def add(a, b):\n    return a + b\n"), "passed"),
    ],
)
def test_answers_are_classified_before_and_while_running(text, status):
    assert humaneval.score_candidate(ADD, text).status == status


def test_a_runaway_answer_times_out_and_a_dead_child_is_a_crash(monkeypatch):
    loop = block("def add(a, b):\n    while True:\n        pass\n")
    verdict = humaneval.score_candidate(ADD, loop, ProgramLimits(1.0))
    assert verdict.status == "timeout" and not verdict.passed

    monkeypatch.setattr(
        cua_program, "run_program", lambda *args, **kwargs: ProgramRun("crashed", "", (), "child died")
    )
    crashed = humaneval.score_candidate(ADD, block("def add(a, b):\n    return a + b\n"))
    assert (crashed.status, crashed.detail, crashed.passed) == ("crashed", "child died", False)


def test_ceiling_lists_the_canonical_solutions_the_sandbox_cannot_run():
    references = humaneval.check_references(PROBLEMS, workers=2)
    summary = humaneval.summarize_references(PROBLEMS, references)
    assert (summary["problems"], summary["ceiling"]) == (3, 2)
    assert set(summary["unscorable"]) == {"HumanEval/2"}
    assert summary["unscorable"]["HumanEval/2"]["status"] == "rejected"


def test_prompt_uses_the_eval_system_message_and_one_neutral_instruction():
    system, user = humaneval.build_messages(ADD)
    assert system == {"role": "system", "content": SYSTEM_MESSAGE}
    assert user["role"] == "user"
    assert user["content"].startswith(humaneval.INSTRUCTION)
    assert ADD["prompt"].rstrip() in user["content"]
    assert "canonical" not in user["content"] and "assert" not in user["content"]


def options_for(path, samples=1):
    return humaneval.Options(path, path.parent, 128, samples)


def answers_by_prompt(correct: set[str]):
    """Answer the problems named in `correct` with their canonical code and the rest with a wrong body."""

    def generate(prompts, seed, max_new_tokens):
        texts = []
        for messages in prompts:
            problem = next(p for p in PROBLEMS if p["prompt"].rstrip() in messages[1]["content"])
            body = problem["canonical_solution"] if problem["task_id"] in correct else "    return None\n"
            texts.append(block(problem["prompt"] + body))
        return texts

    return generate


def test_run_scores_pass_at_1_on_the_runnable_problems_and_records_every_row(tmp_path):
    path = tmp_path / "HumanEval.jsonl.gz"
    digest = write_dataset(path)
    rows = []
    result = humaneval.run(options_for(path), answers_by_prompt({"HumanEval/0"}), 2, record=rows.append)
    assert result["n"] == 2
    assert result["dataset"]["sha256"] == digest and result["dataset"]["matches_pin"] is False
    assert result["references"]["ceiling"] == 2
    assert result["pass_at_1"]["passed"] == 1 and result["pass_at_1"]["total"] == 2
    assert result["pass_at_1"]["rate"] == 0.5 and len(result["pass_at_1"]["wilson95"]) == 2
    assert result["statuses"] == {"failed": 1, "passed": 1}
    assert "samples" not in result
    assert [(row["benchmark"], row["id"], row["sample"], row["passed"]) for row in rows] == [
        ("humaneval", "HumanEval/0", 0, True),
        ("humaneval", "HumanEval/1", 0, False),
    ]
    assert "pass@1" in humaneval.format_summary(result)


def test_several_samples_use_distinct_seeds_and_report_pooled_rate_and_pass_at_k(tmp_path):
    path = tmp_path / "HumanEval.jsonl.gz"
    write_dataset(path)
    seeds = []
    good = answers_by_prompt({"HumanEval/0", "HumanEval/1"})
    bad = answers_by_prompt(set())

    def generate(prompts, seed, max_new_tokens):
        seeds.append(seed)
        return (good if seed == 1 else bad)(prompts, seed, max_new_tokens)

    result = humaneval.run(options_for(path, samples=3), generate, 2)
    assert seeds == [0, 1, 2]
    assert result["pass_at_1"]["passed"] == 0
    samples = result["samples"]
    assert samples["seeds"] == [0, 1, 2]
    assert samples["pooled_pass"] == {"passed": 2, "total": 6}
    assert samples["pass_at_k"]["passed"] == 2 and samples["pass_at_k"]["total"] == 2


def test_a_wrong_number_of_answers_is_refused(tmp_path):
    path = tmp_path / "HumanEval.jsonl.gz"
    write_dataset(path)
    with pytest.raises(ValueError, match="answers for 2 prompts"):
        humaneval.run(options_for(path), lambda prompts, seed, limit: [], 1)


def test_plain_jsonl_loads_and_a_malformed_row_makes_the_benchmark_unavailable(tmp_path):
    plain = tmp_path / "HumanEval.jsonl"
    plain.write_text("".join(json.dumps(problem) + "\n" for problem in PROBLEMS), encoding="utf-8")
    rows, digest = humaneval.load_problems(humaneval.Options(plain, tmp_path, 1))
    assert [row["task_id"] for row in rows] == ["HumanEval/0", "HumanEval/1", "HumanEval/2"]
    assert digest == hashlib.sha256(plain.read_bytes()).hexdigest()
    broken = tmp_path / "broken.jsonl"
    broken.write_text(json.dumps({"task_id": "HumanEval/0"}) + "\n", encoding="utf-8")
    with pytest.raises(ExternalEvalUnavailable, match="lacks string fields"):
        humaneval.load_problems(humaneval.Options(broken, tmp_path, 1))


def test_a_download_that_differs_from_the_pinned_hash_is_refused_and_not_cached(tmp_path, monkeypatch):
    class Response:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self.data

    target = tmp_path / "cache" / humaneval.DATASET_FILE
    monkeypatch.setattr(humaneval.urllib.request, "urlopen", lambda url, timeout: Response(b"tampered"))
    with pytest.raises(ExternalEvalUnavailable, match="does not match sha256"):
        humaneval.download(target)
    assert not target.exists()

    def offline(url, timeout):
        raise urllib.error.URLError("no network in this test")

    monkeypatch.setattr(humaneval.urllib.request, "urlopen", offline)
    with pytest.raises(ExternalEvalUnavailable, match="--humaneval-data"):
        humaneval.load_problems(humaneval.Options(None, tmp_path / "empty", 1))
