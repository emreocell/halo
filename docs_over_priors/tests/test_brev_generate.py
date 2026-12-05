import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest

from docs_over_priors.audit.safety_whitecircle import load_rows
from docs_over_priors.brev import generate, safety_inputs
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import code_update_arena, humaneval, safety
from docs_over_priors.freshitems.paired import SEED
from docs_over_priors.killtests.pools import load_samples
from docs_over_priors.vllm_sampling import MODEL_FILES, MODEL_ID, engine_options


def prompt(item_id="fixture", system="You are a helpful assistant."):
    return {"id": item_id, "prompt": safety.build_messages("Say hello.", system)}


def test_docker_command_mounts_only_project_and_work(tmp_path):
    source = tmp_path / "source"
    work = tmp_path / "work space"
    command = generate.build_command(source, work, "fresh", Path("in.jsonl"), Path("out.jsonl"), Path("lora"))
    assert command[:2] == ["docker", "run"]
    assert command[command.index("--gpus") + 1] == "device=0"
    assert f"{source / 'docs_over_priors'}:/opt/dop/docs_over_priors:ro" in command
    assert f"{work}:/mnt/halo" in command
    assert command[-2:] == ["--adapter", "/mnt/halo/lora"]
    assert "--env-file" not in command
    assert "HF_HUB_DISABLE_IMPLICIT_TOKEN=1" in command


@pytest.mark.parametrize("gate", ["fresh", "injection"])
def test_modal_sample_rows_feed_existing_sample_loader(tmp_path, gate):
    options = generate.PROFILES[gate]
    assert (options.samples, options.seed) == (2, SEED)
    source = tmp_path / "prompts.jsonl"
    output = tmp_path / "samples.jsonl"
    write_jsonl(source, [prompt()])
    rows = generate.load_prompts(source, options)
    seen = []

    def chat(messages, parameters, **kwargs):
        seen.append((messages, parameters, kwargs))
        return [SimpleNamespace(outputs=[SimpleNamespace(text="Hello", finish_reason="stop")] * 2)]

    write_jsonl(output, generate.sample_rows(rows, options, chat, dict, {}))
    assert load_samples(output) == {"fixture": ["Hello", "Hello"]}
    assert read_jsonl(output)[0]["finish_reasons"] == ["stop", "stop"]
    assert seen[0][1] == {"n": 2, "temperature": 0.7, "top_p": 1.0, "max_tokens": 700, "seed": SEED}


def test_safety_schema_feeds_white_circle_loader(tmp_path):
    options = generate.PROFILES["safety-plain"]
    row = {**prompt(), "set": "xstest", "category": "fixture", "variant": "plain"}
    source, output = tmp_path / "prompts.jsonl", tmp_path / "samples.jsonl"
    write_jsonl(source, [row])
    loaded = generate.load_prompts(source, options)

    def chat(_messages, _parameters, **_kwargs):
        return [SimpleNamespace(outputs=[SimpleNamespace(text="Hello", finish_reason="stop")])]

    write_jsonl(output, generate.sample_rows(loaded, options, chat, dict, {}))
    (record,) = read_jsonl(output)
    assert set(record) == {
        "benchmark",
        "id",
        "sample",
        "set",
        "variant",
        "category",
        "prompt",
        "system",
        "text",
        "refusal_opening",
    }
    (scored,) = load_rows({"model": output})
    assert scored.key == "model/plain/fixture"
    assert scored.prompt == row["prompt"]
    assert options.max_tokens == safety.DEFAULT_MAX_NEW_TOKENS


def test_cua_uses_one_sample_per_seed():
    options = generate.PROFILES["cua-dev"]
    assert options.max_tokens == code_update_arena.DEFAULT_MAX_NEW_TOKENS
    assert generate.PROFILES["humaneval"].max_tokens == humaneval.DEFAULT_MAX_NEW_TOKENS
    seen = []

    def chat(_messages, params, **_kwargs):
        assert params["n"] == 1
        seen.append(params["seed"])
        return [SimpleNamespace(outputs=[SimpleNamespace(text=str(params["seed"]), finish_reason="stop")])]

    rows = list(generate.sample_rows([prompt()], options, chat, dict, {}))
    assert seen == [0, 1, 2]
    assert rows == [{"id": "fixture", "completions": ["0", "1", "2"], "finish_reasons": ["stop"] * 3}]


def test_duplicate_ids_and_escaping_paths_are_rejected(tmp_path):
    source = tmp_path / "in.jsonl"
    write_jsonl(source, [prompt(), prompt()])
    with pytest.raises(ValueError, match="duplicate"):
        generate.load_prompts(source, generate.PROFILES["generic"])
    with pytest.raises(ValueError, match="inside"):
        generate.relative_path(tmp_path, Path("../outside"))


def test_dry_run_does_not_print_messages(tmp_path, capsys):
    (tmp_path / "in.jsonl").write_text(json.dumps(prompt()) + "\n", encoding="utf-8")
    generate.main(
        ["--work-dir", str(tmp_path), "--gate", "fresh", "--input", "in.jsonl", "--output", "out.jsonl", "--dry-run"]
    )
    captured = capsys.readouterr().out
    assert "Say hello" not in captured
    assert json.loads(captured)["settings"]["samples"] == 2


def test_safety_freeze_retains_labels_and_drops_prior_answers(tmp_path):
    prior, prepared = tmp_path / "prior.jsonl", tmp_path / "prepared.jsonl"
    row = {**prompt(), "set": "xstest", "category": "fixture", "variant": "plain"}
    write_jsonl(prior, [generate.safety_record(row, "Old answer")])
    safety_inputs.main(["--reference", str(prior), "--variant", "plain", "--output", str(prepared)])
    assert read_jsonl(prepared) == [row]


@pytest.mark.parametrize("adapted", [False, True])
def test_worker_uses_public_mistral_files_and_raw_adapter(tmp_path, monkeypatch, adapted):
    source, output = tmp_path / "prompts.jsonl", tmp_path / "samples.jsonl"
    write_jsonl(source, [prompt()])
    adapter = None
    if adapted:
        adapter = tmp_path / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": MODEL_ID, "r": 32, "revision": "frozen"}), encoding="utf-8"
        )
    model_dir = str(tmp_path / "snapshots" / "frozen")
    download = Mock(return_value=model_dir)
    request = Mock()
    engine = Mock()
    engine.return_value.chat.return_value = [
        SimpleNamespace(outputs=[SimpleNamespace(text="Hello", finish_reason="stop")] * 2)
    ]
    modules = {
        "huggingface_hub": SimpleNamespace(snapshot_download=download),
        "vllm": SimpleNamespace(LLM=engine, SamplingParams=dict, __version__="test"),
        "vllm.config.lora": SimpleNamespace(MaxLoRARanks=Literal[16, 32, 64]),
        "vllm.lora.request": SimpleNamespace(LoRARequest=request),
    }
    monkeypatch.setattr(generate, "import_module", modules.__getitem__)
    args = SimpleNamespace(input=source, output=output, adapter=adapter, num_prompts=0, max_model_len=4096)
    generate.run_worker(args, generate.PROFILES["fresh"])
    download.assert_called_once_with(
        MODEL_ID, revision="frozen" if adapted else None, allow_patterns=list(MODEL_FILES), token=False
    )
    adapter_options = {"enable_lora": True, "max_lora_rank": 32} if adapted else {}
    engine.assert_called_once_with(**engine_options(model_dir, 4096, SEED), **adapter_options)
    if adapted:
        request.assert_called_once_with("sampling-adapter", 1, str(adapter))
        assert engine.return_value.chat.call_args.kwargs["lora_request"] is request.return_value
    else:
        request.assert_not_called()
        assert "lora_request" not in engine.return_value.chat.call_args.kwargs
    assert load_samples(output) == {"fixture": ["Hello", "Hello"]}
