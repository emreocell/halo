"""Fixture-backed external-only evaluation and paired scoring."""

import json

import pytest

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import cua_program, gsm8k, mbpp_test, paired, run_eval
from docs_over_priors.eval.benchmark_data import TestSplit as PinnedTestSplit
from docs_over_priors.eval.hf_generation import Completion
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER

MBPP = {
    "task_id": 11,
    "text": "Add two numbers.",
    "code": "never shown",
    "test_setup_code": "example = add(1, 2)",
    "test_list": ["assert add(1, 1) == 2", "assert add(example, 2) == 5", "assert add(0, 0) == 0"],
    "challenge_test_list": ["assert False"],
}
MATH = [{"question": f"What is {index} plus one?", "answer": f"One more.\n#### {index + 1}"} for index in range(6)]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Reasoning\n#### +01,234.000\n", "1234"),
        ("#### −0.00", "0"),
        ("#### -1.20", "-1.2"),
        ("#### 1,00", None),
        ("#### 42 dollars", None),
        ("#### 42\nMore text", None),
        ("42", None),
    ],
)
def test_final_number(answer, expected):
    assert gsm8k.extract_number(answer) == expected


def test_mbpp_needs_container_before_generation_or_execution(monkeypatch):
    monkeypatch.delenv(CONTAINER_MARKER, raising=False)
    with pytest.raises(RuntimeError, match=CONTAINER_MARKER):
        mbpp_test.score_candidate(MBPP, "```python\ndef add(a, b):\n    return a + b\n```")
    with pytest.raises(RuntimeError, match=CONTAINER_MARKER):
        mbpp_test.run(32, None, 1)


def test_external_only_records_both_for_pairing(monkeypatch, tmp_path):
    monkeypatch.setenv(CONTAINER_MARKER, "1")
    monkeypatch.setattr(PinnedTestSplit, "load", lambda self: [MBPP] if self.name == mbpp_test.DATASET.name else MATH)
    sent = []

    def contained(program, limits, interpreter, *, max_result_bytes):
        sent.append(program)
        return cua_program.ProgramRun(cua_program.RAN, "done", (("test_mbpp", True),), "")

    class Generator:
        def __call__(self, prompts, seed, max_new_tokens):
            assert seed == 0
            if len(prompts) == 1:
                assert prompts[0][0]["content"] == SYSTEM_MESSAGE
                assert MBPP["test_list"][0] in prompts[0][1]["content"]
                assert MBPP["test_list"][1] not in prompts[0][1]["content"]
                return [Completion("```python\ndef add(a, b):\n    return a + b\n```", 10, False)]
            assert all("#### <number>" in prompt[1]["content"] for prompt in prompts)
            return [Completion("#### 999", 3, False)] * len(prompts)

        def describe(self):
            return {}

    def no_own_rows(*args):
        pytest.fail("external-only must skip synthetic rows")

    monkeypatch.setattr(cua_program, "run_program", contained)
    out, completions = tmp_path / "result.json", tmp_path / "completions.jsonl"
    assert (
        run_eval.main(
            [
                "--model",
                "fixture",
                "--external-only",
                "--external",
                "mbpp_test,gsm8k",
                "--gsm8k-n",
                "2",
                "--temperature",
                "0",
                "--out",
                str(out),
                "--completions-out",
                str(completions),
            ],
            load_generator=lambda settings: Generator(),
            build_rows=no_own_rows,
        )
        == 0
    )
    assert len(sent) == 1
    assert sent[0]["unit_tests"].startswith(MBPP["test_setup_code"])
    assert all(check in sent[0]["unit_tests"] for check in MBPP["test_list"])
    assert "assert False" not in sent[0]["unit_tests"]
    result = json.loads(out.read_text())
    assert set(result["external"]) == {"mbpp_test", "gsm8k"} and "slices" not in result
    assert result["external"]["mbpp_test"]["pass_at_1"]["passed"] == 1
    assert result["external"]["gsm8k"]["pass_at_1"]["passed"] == 0
    rows = read_jsonl(completions)
    metrics = paired.collect_metrics(rows)
    assert metrics == {
        "mbpp_test": {(None, "mbpp-test-11"): [1.0]},
        "gsm8k": {(None, "gsm8k-test-3"): [0.0], (None, "gsm8k-test-5"): [0.0]},
    }
