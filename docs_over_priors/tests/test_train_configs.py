"""Offline YAML contracts for the Halo recipes, without importing Halo or allocating a GPU."""

import ast
import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML is not installed in every test environment")

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "docs_over_priors" / "configs"
CONFIG_NAMES = ("sft_reference", "sft_rft", "grpo_offline")
EXAMPLES = {
    "sft_reference": ("examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml",),
    "sft_rft": ("examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml",),
    "grpo_offline": (
        "examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml",
        "examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml",
    ),
}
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
# Both training dataclasses inherit these transformers.TrainingArguments fields.
# gradient_checkpointing is also exercised by smoke_sft.grpo_values.
INHERITED_OVERRIDES = frozenset({"seed", "push_to_hub", "gradient_checkpointing"})


def declared_fields(path: str) -> set[str]:
    tree = ast.parse((REPO_ROOT / path).read_text(encoding="utf-8"))
    return {
        node.target.id
        for cls in tree.body
        if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }


def allowed_keys(config_name: str) -> set[str]:
    allowed = set(INHERITED_OVERRIDES)
    for example in EXAMPLES[config_name]:
        allowed.update(yaml.safe_load((REPO_ROOT / example).read_text(encoding="utf-8")))
    smoke = ast.parse((REPO_ROOT / "docs_over_priors/modal/smoke_sft.py").read_text(encoding="utf-8"))
    functions = {"lora_entries", "grpo_values" if config_name == "grpo_offline" else "sft_values"}
    for function in smoke.body:
        if isinstance(function, ast.FunctionDef) and function.name in functions:
            for node in ast.walk(function):
                if isinstance(node, ast.Dict):
                    allowed.update(
                        key.value for key in node.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)
                    )
    if config_name == "grpo_offline":
        allowed.update(declared_fields("halo/configs/grpo_offline.py") - {"max_length"})
        allowed.update(declared_fields("halo/configs/grpo.py"))
    else:
        allowed.update(declared_fields("halo/configs/sft.py"))
    return allowed


@pytest.fixture(params=CONFIG_NAMES)
def recipe(request):
    values = yaml.safe_load((CONFIG_ROOT / f"{request.param}.yaml").read_text(encoding="utf-8"))
    assert isinstance(values, dict)
    return request.param, values


def test_keys_are_declared_and_launcher_inputs_are_present(recipe):
    name, values = recipe
    assert values.keys() >= REQUIRED_KEYS
    unknown = values.keys() - allowed_keys(name)
    assert not unknown, f"undeclared config keys: {unknown}"
    assert values["model_name_or_path"] == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert isinstance(values["dataset"], list) and len(values["dataset"]) == 1
    assert values["dataset"][0].startswith("/mnt/halo/data/")
    assert values["output_dir"].startswith("/mnt/halo/checkpoints/")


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
