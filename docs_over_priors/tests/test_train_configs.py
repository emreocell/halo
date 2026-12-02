"""CPU recipe checks and optional Halo parser and WhiteHalo serialization tests."""

import ast
import re
from importlib.util import find_spec
from pathlib import Path

import pytest

HAS_HALO_PARSER = all(
    find_spec(module) is not None
    for module in ("resource", "peft", "ruamel", "torch", "transformers", "trl", "triton")
)
HAS_WHITEHALO = find_spec("whitehalo") is not None
HAS_MODAL = find_spec("modal") is not None

if HAS_HALO_PARSER:
    from trl import SFTConfig

    from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments

if HAS_WHITEHALO:
    from whitehalo.codec import encode_inline_config_yaml

    from docs_over_priors.modal.inline_config import build_inline_config

if HAS_MODAL:
    from docs_over_priors.modal import smoke_sft

yaml = pytest.importorskip("yaml", reason="PyYAML is not installed in every test environment")

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "docs_over_priors" / "configs"
CONFIG_NAMES = ("sft_reference", "sft_rft", "grpo_offline")
REQUIRED_KEYS = frozenset(
    {
        "model_name_or_path",
        "output_dir",
        "dataset",
        "max_steps",
        "warmup_steps",
        "save_steps",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
        "seed",
        "report_to",
        "push_to_hub",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "gradient_checkpointing_kwargs",
    }
)


@pytest.fixture(params=CONFIG_NAMES)
def recipe(request):
    values = yaml.safe_load((CONFIG_ROOT / f"{request.param}.yaml").read_text(encoding="utf-8"))
    assert isinstance(values, dict)
    return request.param, values


def test_launcher_inputs_are_present(recipe):
    _, values = recipe
    assert values.keys() >= REQUIRED_KEYS
    assert values["model_name_or_path"] == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert isinstance(values["dataset"], list) and len(values["dataset"]) == 1
    assert values["dataset"][0].startswith("/mnt/halo/data/")
    assert values["output_dir"].startswith("/mnt/halo/checkpoints/")


@pytest.mark.skipif(not HAS_HALO_PARSER, reason="requires the Halo image's parser dependencies")
def test_halo_parser_accepts_recipe_and_rejects_unknown_key(recipe):
    name, values = recipe
    types = (
        (OfflineGRPOScriptArguments, OfflineGRPOConfig) if name == "grpo_offline" else (SFTScriptArguments, SFTConfig)
    )
    parser = HaloArgumentParser((*types, ModelArguments, ParallelismArguments))
    cpu_values = {**values, "use_cpu": True}
    data, training, model, _ = parser.parse_dict(cpu_values)
    assert data.dataset == values["dataset"]
    assert training.gradient_checkpointing_kwargs == {"use_reentrant": False}
    assert model.model_name_or_path == values["model_name_or_path"]
    with pytest.raises(ValueError, match="unknown_config_field"):
        parser.parse_dict({**cpu_values, "unknown_config_field": True})


def assert_inline_config_round_trip(values: dict) -> None:
    config = build_inline_config(values)
    resolved = yaml.safe_load(encode_inline_config_yaml(config, resolved_output_dir=config.output_dir))
    reserved = ("model_name_or_path", "output_dir", "dataset")
    assert tuple(resolved) == (*reserved, *(key for key in values if key not in reserved))
    assert resolved == {**values, "output_dir": Path(values["output_dir"]).as_posix()}


@pytest.mark.skipif(not HAS_WHITEHALO, reason="requires the WhiteHalo SDK")
def test_recipe_inline_config_round_trip(recipe):
    _, values = recipe
    assert_inline_config_round_trip(values)


@pytest.mark.skipif(not (HAS_MODAL and HAS_WHITEHALO), reason="requires the Modal and WhiteHalo SDKs")
@pytest.mark.parametrize("method", ("sft", "grpo"))
def test_smoke_inline_config_round_trip(method):
    values = smoke_sft.sft_values(10, 256) if method == "sft" else smoke_sft.grpo_values(5)
    assert_inline_config_round_trip(values)


def test_runs_are_reproducible_and_do_not_upload(recipe):
    _, values = recipe
    assert type(values["seed"]) is int and values["seed"] == 42
    assert values["report_to"] == "none"
    assert values["push_to_hub"] is False
    assert values["eval_strategy"] == "no"
    assert values["num_train_epochs"] == 1.0
    assert values["max_steps"] == -1
    assert values["save_strategy"] == "steps" and values["save_steps"] > 0
    assert values["save_total_limit"] == 2
    assert values["save_only_model"] is False


def test_one_h100_lora_scope_and_memory_settings(recipe):
    _, values = recipe
    assert values["use_peft"] is True
    assert values["lora_r"] in (32, 64)
    assert values["lora_alpha"] == 2 * values["lora_r"]
    assert values["per_device_train_batch_size"] == 1
    assert values["gradient_accumulation_steps"] == 16
    assert values["gradient_checkpointing"] is True
    assert values["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert values["use_liger_kernel"] is False
    pattern = values["lora_target_modules"]
    for projection in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        parent = "self_attn" if projection in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        assert re.fullmatch(pattern, f"base_model.model.language_model.layers.0.{parent}.{projection}")
        assert re.fullmatch(pattern, f"base_model.model.language_model.layers.39.{parent}.{projection}")
        assert not re.fullmatch(pattern, f"base_model.model.vision_tower.transformer.layers.0.{parent}.{projection}")
    for name in (
        "model.multi_modal_projector.linear_1",
        "model.language_model.lm_head",
        "model.language_model.embed_tokens",
    ):
        assert not re.fullmatch(pattern, name)


def test_method_specific_masking_and_loss(recipe):
    name, values = recipe
    if name == "grpo_offline":
        assert "max_length" not in values
        assert "assistant_message_template" not in values
        assert values["max_prompt_length"] + values["max_completion_length"] == 4096
        assert values["loss_type"] == "dapo"
        assert values["advantage_method"] == "minmax"
        assert values["policy_gradient_formulation"] == "prob_weighted"
        assert values["drop_degenerate_groups"] is True
        assert values["kl_beta"] == 0.0
        assert values["min_log_prob"] < values["initial_min_log_prob"] < 0
        assert values["use_chunked_grpo_logprobs"] is True
        assert values["learning_rate"] == 5.0e-6
        assert values["remove_unused_columns"] is False
    else:
        assert values["conversation_field"] == "prompt"
        assert values["assistant_message_template"] == "[/INST]"
        assert values["train_on_completions_only"] is True
        assert values["max_length"] == 4096
        assert values["packing"] is False
        assert "loss_type" not in values
        assert values["learning_rate"] == (1.0e-4 if name == "sft_reference" else 5.0e-5)


def test_launcher_ships_exactly_the_config_names():
    tree = ast.parse((REPO_ROOT / "docs_over_priors/modal/train_halo.py").read_text(encoding="utf-8"))
    names = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "CONFIG_NAMES" for target in node.targets)
    )
    assert names == CONFIG_NAMES
    assert {path.stem for path in CONFIG_ROOT.glob("*.yaml")} == set(names)
