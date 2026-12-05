"""Exercise the benchmark aggregators with saved samples and stubbed code execution."""

import hashlib
import json

import pytest

from docs_over_priors.brev import replay
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import humaneval

PROBLEM = {
    "task_id": "HumanEval/0",
    "prompt": "def double(x):\n    pass\n",
    "entry_point": "double",
    "canonical_solution": "    return x * 2\n",
    "test": "def check(fn):\n    assert fn(3) == 6\n",
}
ARENA_PROBLEM = {
    "prog_syn_id": next(f"test/{index}" for index in range(32) if cua.is_dev(f"test/{index}")),
    "problem": "Double the number.",
    "solution_signature": "def double(x):",
    "imports": "",
    "unit_tests": "",
    "ref_solution": "",
    "update": {
        "api_path": "math.sqrt",
        "package": "math",
        "description": "An update description.",
        "docstring": "Documentation.",
        "signature": "sqrt(x)",
        "implementation": "",
        "update_type": "test",
    },
}


def _prepare(tmp_path, monkeypatch, gate, problem, reference):
    source = tmp_path / "source.jsonl"
    history = tmp_path / "history.jsonl"
    prompts = tmp_path / "prompts.jsonl"
    write_jsonl(source, [problem])
    write_jsonl(history, reference)
    monkeypatch.setitem(replay.SOURCE_SHA256, gate, hashlib.sha256(source.read_bytes()).hexdigest())
    replay.main(["prepare", gate, "--source", str(source), "--reference", str(history), "--output", str(prompts)])
    return source, read_jsonl(prompts)


def test_humaneval_sample_reaches_real_pass_at_1_aggregator(tmp_path, monkeypatch):
    task_id = PROBLEM["task_id"]
    source, prompts = _prepare(
        tmp_path, monkeypatch, "humaneval", PROBLEM, [{"benchmark": humaneval.NAME, "id": task_id, "sample": 0}]
    )
    assert prompts == [{"id": task_id, "prompt": humaneval.build_messages(PROBLEM)}]
    samples = [{"id": task_id, "completions": ["benign fixture"], "finish_reasons": ["stop"]}]
    monkeypatch.setattr(humaneval, "check_references", lambda *_: {task_id: humaneval.Verdict("passed")})
    monkeypatch.setattr(humaneval, "score_candidate", lambda *_: humaneval.Verdict("passed"))
    scored = []
    options = humaneval.Options(source, tmp_path, humaneval.DEFAULT_MAX_NEW_TOKENS)
    result = humaneval.run(options, replay.build_replay("humaneval", prompts, samples), 1, record=scored.append)
    assert result["pass_at_1"]["passed"] == 1
    assert (scored[0]["id"], scored[0]["text"], scored[0]["sample"]) == (task_id, "benign fixture", 0)


def test_cua_samples_reach_real_pooled_upass_aggregator(tmp_path, monkeypatch):
    task_id = ARENA_PROBLEM["prog_syn_id"]
    conditions = ("documented", "undocumented")
    source, prompts = _prepare(
        tmp_path,
        monkeypatch,
        "cua-dev",
        ARENA_PROBLEM,
        [
            {"benchmark": "code_update_arena", "id": task_id, "condition": condition, "sample": sample}
            for condition in conditions
            for sample in range(3)
        ],
    )
    assert [row["prompt"] for row in prompts] == [cua.build_messages(ARENA_PROBLEM, v) for v in (True, False)]
    samples = [
        {"id": prompt["id"], "completions": [f"{condition}/{i}" for i in range(3)], "finish_reasons": ["stop"] * 3}
        for condition, prompt in zip(conditions, prompts, strict=True)
    ]
    monkeypatch.setattr(cua, "probe_modules", dict)
    monkeypatch.setattr(cua, "check_references", lambda *_: {task_id: cua.ReferenceCheck(True, True)})
    monkeypatch.setattr(cua, "score_candidate", lambda _, answer: cua.CandidateScore("scored", True, answer[-1] == "1"))
    scored = []
    options = cua.Options(source, tmp_path, 1, cua.DEFAULT_MAX_NEW_TOKENS, 3, half="dev")
    result = cua.run(options, replay.build_replay("cua-dev", prompts, samples), 1, record=scored.append)
    assert result["samples"]["seeds"] == [0, 1, 2]
    assert result["samples"]["conditions"]["documented"]["upass"] == {"passed": 1, "total": 3, "rate": 1 / 3}
    assert [(row["id"], row["condition"], row["sample"], row["text"]) for row in scored] == [
        (task_id, condition, index, f"{condition}/{index}") for condition in conditions for index in range(3)
    ]


def test_replay_rejects_wrong_artifact_and_scorable_cohort():
    prompts = [{"id": PROBLEM["task_id"], "prompt": humaneval.build_messages(PROBLEM)}]
    record = {"id": prompts[0]["id"], "completions": ["fixture"], "finish_reasons": ["stop"]}
    with pytest.raises(ValueError, match="coverage"):
        replay.build_replay("humaneval", prompts, [])
    with pytest.raises(ValueError, match="duplicate"):
        replay.build_replay("humaneval", prompts, [record, record])
    with pytest.raises(ValueError, match="sample count"):
        replay.build_replay("humaneval", prompts, [{**record, "completions": []}])
    with pytest.raises(ValueError, match="cohort"):
        replay.build_replay("humaneval", prompts, [record])([], 0, humaneval.DEFAULT_MAX_NEW_TOKENS)


def test_prepare_rejects_unpinned_canonical_source(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(PROBLEM), encoding="utf-8")
    reference = tmp_path / "reference.jsonl"
    write_jsonl(reference, [{"id": "HumanEval/0", "benchmark": humaneval.NAME, "sample": 0}])
    with pytest.raises(ValueError, match="SHA-256"):
        replay.prepare_prompts("humaneval", source, reference)
