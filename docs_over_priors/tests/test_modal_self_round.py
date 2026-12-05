"""Regression tests for sampling a volume adapter and assembling its verified rows."""

import json
from contextlib import nullcontext
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.data_pipeline.sft_rows import build_sft_row
from docs_over_priors.modal.checkpoints import require_latest_adapter
from docs_over_priors.modal.self_round import build_rows, match_items, partition_reference
from docs_over_priors.natural.training_overlap import build_report
from docs_over_priors.sampling_adapter import verify_model_revision


def checkpoint(root: Path, step: int, *, complete: bool = True, revision: str | None = None) -> Path:
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    config = {"base_model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512-BF16", "r": 32}
    if revision:
        config["revision"] = revision
    (path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "adapter_model.safetensors").touch()
    if complete:
        (path / "trainer_state.json").touch()
    return path


def downloaded(model_dir: Path, files: tuple[str, ...], commit: str) -> None:
    """Write the metadata `huggingface_hub` leaves for a `local_dir` download."""
    metadata = model_dir / ".cache" / "huggingface" / "download"
    metadata.mkdir(parents=True, exist_ok=True)
    for name in files:
        (metadata / f"{name}.metadata").write_text(f"{commit}\netag\n1.0\n", encoding="utf-8")


def item(item_id: str) -> dict:
    return {
        "id": item_id,
        "shim_source": "",
        "tests": {"entry_point": "solve"},
        "prompt": [{"role": "system", "content": "Write Python."}, {"role": "user", "content": item_id}],
    }


def test_latest_checkpoint_skips_incomplete_steps(tmp_path: Path):
    checkpoint(tmp_path, 9)
    expected = checkpoint(tmp_path, 12)
    checkpoint(tmp_path, 100, complete=False)
    assert require_latest_adapter(tmp_path) == expected
    with pytest.raises(FileNotFoundError, match="no complete"):
        require_latest_adapter(tmp_path / "missing")


def test_model_revision_must_match_every_downloaded_file(tmp_path: Path):
    files = ("params.json", "consolidated.safetensors")
    downloaded(tmp_path, files, "abc")
    verify_model_revision(tmp_path, files, "abc")
    with pytest.raises(ValueError, match="revision def"):
        verify_model_revision(tmp_path, files, "def")
    (tmp_path / ".cache" / "huggingface" / "download" / "params.json.metadata").unlink()
    with pytest.raises(ValueError, match="'params.json': None"):
        verify_model_revision(tmp_path, files, "abc")


@pytest.mark.parametrize("adapted", [False, True])
def test_modal_sample_uses_adapter_in_engine_and_each_chat(tmp_path: Path, monkeypatch, adapted: bool):
    pytest.importorskip("modal")
    from docs_over_priors.modal import sample_vllm  # noqa: PLC0415

    source = item("one")
    write_jsonl(tmp_path / "input.jsonl", [source])
    adapter = checkpoint(tmp_path / "checkpoints" / "run", 12, revision="pinned")
    downloaded(tmp_path / "model", sample_vllm.MODEL_FILES, "pinned")
    monkeypatch.setattr(sample_vllm, "MODEL_DIR", tmp_path / "model")
    output = SimpleNamespace(
        prompt_token_ids=[5], outputs=[SimpleNamespace(text="sample", token_ids=[1], finish_reason="stop")]
    )
    engine = Mock()
    engine.chat.return_value = [output]
    llm, request, params = Mock(return_value=engine), Mock(), Mock()
    monkeypatch.setattr(sample_vllm, "INPUT_DIR", tmp_path)
    monkeypatch.setattr(sample_vllm, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(sample_vllm, "CHECKPOINT_MOUNT", str(tmp_path))
    monkeypatch.setattr(sample_vllm, "volume", Mock())
    monkeypatch.setattr(sample_vllm, "time", SimpleNamespace(monotonic=count().__next__, time=lambda: 0))
    monkeypatch.setattr(sample_vllm, "measure_gpu_memory", lambda _: nullcontext(([], [])))
    monkeypatch.setattr(
        sample_vllm, "encode_prompt", Mock(return_value=SimpleNamespace(tokens=[5], text="Write Python."))
    )
    monkeypatch.setattr(sample_vllm, "MaxLoRARanks", Literal[16, 32, 64], raising=False)
    monkeypatch.setattr(sample_vllm, "LoRARequest", request, raising=False)
    monkeypatch.setattr(sample_vllm, "LLM", llm, raising=False)
    monkeypatch.setattr(sample_vllm, "SamplingParams", params, raising=False)

    report = sample_vllm.sample.local(
        "input.jsonl", "out.jsonl", 0, num_samples=1, adapter_run="run" if adapted else ""
    )

    chat_options = {"lora_request": request.return_value} if adapted else {}
    engine.chat.assert_called_once_with([source["prompt"]], params.return_value, use_tqdm=False, **chat_options)
    if adapted:
        request.assert_called_once_with("sampling-adapter", 1, str(adapter))
        assert llm.call_args.kwargs["enable_lora"] is True
        assert llm.call_args.kwargs["max_lora_rank"] == 32
        assert report["adapter_checkpoint"] == "run/checkpoint-12"
    else:
        request.assert_not_called()
        assert "enable_lora" not in llm.call_args.kwargs
        assert "adapter_checkpoint" not in report
    assert read_jsonl(tmp_path / "out.jsonl") == [{"id": "one", "completions": ["sample"], "finish_reasons": ["stop"]}]


def test_modal_sample_refuses_an_adapter_on_another_base_revision(tmp_path: Path, monkeypatch):
    pytest.importorskip("modal")
    from docs_over_priors.modal import sample_vllm  # noqa: PLC0415

    write_jsonl(tmp_path / "input.jsonl", [item("one")])
    checkpoint(tmp_path / "checkpoints" / "run", 12, revision="pinned")
    downloaded(tmp_path / "model", sample_vllm.MODEL_FILES, "newer")
    llm = Mock()
    for name, value in {
        "INPUT_DIR": tmp_path,
        "OUTPUT_DIR": tmp_path,
        "MODEL_DIR": tmp_path / "model",
        "CHECKPOINT_MOUNT": str(tmp_path),
        "volume": Mock(),
        "MaxLoRARanks": Literal[16, 32, 64],
        "LLM": llm,
    }.items():
        monkeypatch.setattr(sample_vllm, name, value, raising=False)

    with pytest.raises(ValueError, match="base revision pinned"):
        sample_vllm.sample.local("input.jsonl", "out.jsonl", 0, num_samples=1, adapter_run="run")
    llm.assert_not_called()


def test_sources_keep_the_annotated_reference_rows():
    prompt = item("teacher")["prompt"]
    teacher = build_sft_row(prompt, "answer")
    annotated = build_sft_row(prompt, "# Docs: comment\nanswer")
    replay = build_sft_row(item("replay")["prompt"], "replay answer")
    real = build_sft_row(item("real")["prompt"], "real answer")
    rows = partition_reference(
        [real, annotated, replay], [annotated, replay], [teacher, replay], [teacher], [real], [replay]
    )
    assert rows == {"previous": [], "teacher": [annotated], "real": [real], "replay": [replay]}
    assert match_items([annotated, annotated, real], [item("real"), item("teacher")]) == [
        item("teacher"),
        item("real"),
    ]
    with pytest.raises(ValueError, match="Matched 1 of 2"):
        match_items([annotated, real], [item("real")])


def test_self_rows_prefer_base_failures_and_keep_only_distinct_passes():
    hard, easy = item("hard"), item("easy")
    first = "```python\n# Docs: model's comment\nreturn 1\n```"
    second = "```python\nreturn 2\n```"
    samples = {"easy": [first, second, first, second], "hard": [first, first, "incorrect", second]}
    scores = {
        "easy": {index: (True, "pass") for index in range(4)},
        "hard": {index: (index != 2, "fail" if index == 2 else "pass") for index in range(4)},
    }
    teacher = build_sft_row(easy["prompt"], "teacher")
    replay = build_sft_row(item("replay")["prompt"], "replay")
    sources = {"previous": [teacher, teacher], "teacher": [teacher], "real": [], "replay": [replay]}

    rows, provenance, report = build_rows(sources, [easy, hard], samples, scores, {"hard": {0: (False, "fail")}})

    collected = {entry["source"]: [] for entry in provenance}
    for index, row in enumerate(rows):
        entry = provenance[index]
        assert entry["index"] == index
        collected[entry["source"]].append(row)
    assert collected["teacher"] == [teacher]
    assert collected["replay"] == [replay]
    assert {row["prompt"][-1]["content"] for row in collected["self"]} == {first, second}
    assert all(entry["item_id"] == "hard" for entry in provenance if entry["source"] == "self")
    assert report["eligible_self_rows"] == 3
    assert report["kept_base_failure_rows"] == 2
    with pytest.raises(ValueError, match="tolerances"):
        build_rows({**sources, "previous": [teacher] * 20}, [easy, hard], samples, scores, {})


def test_natural_audit_detects_exact_prompts_and_named_api():
    natural = {**item("same"), "reference_solution": "pass", "naive_solution": "pass"}
    train = [build_sft_row(natural["prompt"], "call package.changed(1)")]
    report = build_report(train, [natural], ["package.changed", "package.other"])
    assert report["identical_prompt_fingerprints"] == 1
    assert report["rows_naming_natural_paths"] == {0: ["package.changed"]}
