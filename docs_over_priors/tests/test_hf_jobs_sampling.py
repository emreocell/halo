"""Verify vLLM sampling contracts without loading GPU dependencies."""

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.data_pipeline.records import load_samples
from docs_over_priors.data_pipeline.stage_inputs import prompt_rows
from docs_over_priors.hf_jobs.stages import BASE_MODEL

pytest.importorskip("huggingface_hub")


@pytest.fixture
def sampling(monkeypatch):
    engine = Mock()
    vllm = SimpleNamespace(LLM=Mock(return_value=engine), SamplingParams=Mock())
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.config.lora", SimpleNamespace(MaxLoRARanks=Literal[16, 32, 64]))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=Mock()))
    module = import_module("docs_over_priors.hf_jobs.sampling")
    monkeypatch.setattr(module, "LLM", vllm.LLM)
    monkeypatch.setattr(module, "SamplingParams", vllm.SamplingParams)
    monkeypatch.setattr(module, "LoRARequest", sys.modules["vllm.lora.request"].LoRARequest)
    monkeypatch.setattr(module, "snapshot_download", Mock(return_value="/base"))
    monkeypatch.setattr(module, "hf_hub_download", Mock())
    return module, engine


@pytest.mark.parametrize("checkpoint", ["base", "merged", "merged-with-tekken", "adapter", "adapter-rank-pattern"])
def test_sampling_keeps_pipeline_prompts_and_writes_one_group_per_item(
    tmp_path: Path, monkeypatch, sampling, checkpoint
):
    module, engine = sampling
    source, destination = tmp_path / "prompts.jsonl", tmp_path / "samples.jsonl"
    messages = [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": "Write solve."}]
    write_jsonl(source, prompt_rows([{"id": "one", "prompt": messages}]))
    args = [
        "sampling",
        str(source),
        str(destination),
        "--num-prompts",
        "0",
        "--num-samples",
        "4",
        "--temperature",
        "0.7",
        "--max-tokens",
        "700",
        "--max-model-len",
        "4096",
        "--chunk-size",
        "512",
        "--seed",
        "0",
    ]
    model = tmp_path / "merged"
    merged, has_tekken = checkpoint.startswith("merged"), checkpoint == "merged-with-tekken"
    adapted = checkpoint.startswith("adapter")
    engine_options, download_options, chat_options = {}, {}, {}
    if merged:
        model.mkdir()
        if has_tekken:
            (model / "tekken.json").touch()
        args += ["--model", str(model)]
    if adapted:
        adapter = tmp_path / "adapter"
        adapter.mkdir()
        rank_pattern = {"q_proj": 48} if checkpoint == "adapter-rank-pattern" else {}
        write_jsonl(
            adapter / "adapter_config.json",
            [{"base_model_name_or_path": BASE_MODEL, "r": 32, "rank_pattern": rank_pattern, "revision": "base-sha"}],
        )
        args += ["--adapter", str(adapter)]
        engine_options = {"enable_lora": True, "max_lora_rank": 64 if rank_pattern else 32}
        download_options = {"revision": "base-sha"}
        chat_options = {"lora_request": module.LoRARequest.return_value}
    monkeypatch.setattr(sys, "argv", args)
    completions = ["one", "two\nlines", "three", "four"]
    engine.chat.return_value = [SimpleNamespace(outputs=[SimpleNamespace(text=text) for text in completions])]

    module.main()

    model_format = "hf" if merged else "mistral"
    module.LLM.assert_called_once_with(
        model=str(model) if merged else "/base",
        tokenizer_mode="mistral",
        config_format=model_format,
        load_format=model_format,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 0},
        seed=0,
        **engine_options,
    )
    if merged:
        module.snapshot_download.assert_not_called()
        if has_tekken:
            module.hf_hub_download.assert_not_called()
        else:
            module.hf_hub_download.assert_called_once_with(BASE_MODEL, "tekken.json", local_dir=model, token=False)
    else:
        module.snapshot_download.assert_called_once_with(
            BASE_MODEL, allow_patterns=list(module.MODEL_FILES), token=False, **download_options
        )
        module.hf_hub_download.assert_not_called()
    if adapted:
        module.LoRARequest.assert_called_once_with("sampling-adapter", 1, str(adapter))
    else:
        module.LoRARequest.assert_not_called()
    module.SamplingParams.assert_called_once_with(n=4, temperature=0.7, top_p=1.0, max_tokens=700, seed=0)
    engine.chat.assert_called_once_with([messages], module.SamplingParams.return_value, use_tqdm=False, **chat_options)
    assert load_samples(destination) == {"one": completions}


def test_sampling_rejects_prompts_without_an_explicit_system_message(tmp_path: Path, sampling):
    module, _ = sampling
    source = tmp_path / "prompts.jsonl"
    write_jsonl(source, [{"id": "one", "prompt": [{"role": "user", "content": "Write solve."}]}])
    with pytest.raises(ValueError, match="explicit system message"):
        module.load_prompts(source, 0)
