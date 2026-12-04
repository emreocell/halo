"""CPU config/data preflight, single-H100 Halo training, and CPU LoRA merge on a persistent Modal Volume."""

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import modal

from docs_over_priors.modal.gpu_memory import measure_gpu_memory
from docs_over_priors.recipes import require_recipe
from docs_over_priors.training_overrides import (
    build_override_flags,
    split_override,
    split_override_list,
    validate_overrides,
)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_MOUNT = "/mnt/halo"
VOLUME_ROOT = Path(VOLUME_MOUNT)
CONFIG_ROOT = "/opt/docs_over_priors/configs"
LOG_PATTERN = re.compile(r"train_runtime|samples_per_second|steps_per_second|peak|reserved|tok/s|grad_norm|loss")
GPU_POLL_SECONDS = 2.0

app = modal.App("halo-docs-over-priors-train")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            # Without it whitehalo may pick Modal's read-only debug mount as scratch.
            "HALO_SCRATCH": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        }
    )
    .add_local_dir(str(Path(__file__).resolve().parents[1] / "configs"), remote_path=CONFIG_ROOT)
    .add_local_python_source(
        "docs_over_priors.modal.inline_config",
        "docs_over_priors.modal.gpu_memory",
        "docs_over_priors.recipes",
        "docs_over_priors.training_overrides",
    )
)

with image.imports():
    import whitehalo as wh
    import yaml
    from transformers import AutoTokenizer

    from docs_over_priors.modal.inline_config import build_inline_config
    from halo.configs.parser import HaloArgumentParser
    from halo.data.chat_render import render_chat_template, tokenize_rendered
    from halo.data.pipeline.preferences import render_preference_row, tokenize_preference_row
    from halo.data.pipeline.prompt_completion import render_prompt_completions, tokenize_prompt_completions
    from halo.data.turn_markers import resolve_eos_token_ids

volume = modal.Volume.from_name("halo-dop-smoke", create_if_missing=True, version=2)

# Upload a pipeline JSONL before check/train, e.g.:
# modal volume put halo-dop-smoke ./reference_sft.jsonl data/reference_sft.jsonl
# modal run docs_over_priors/modal/train_halo.py --stage train --config-name sft_reference \
#   --dataset-path data/reference_sft.jsonl --output-name reference-v1 --max-steps 20 --timeout 2400


def resolve_volume_path(value: str) -> Path:
    """Accept a Volume-relative or mounted POSIX path, refusing traversal outside the Volume."""
    path = PurePosixPath(value)
    if not value or "\\" in value or ".." in path.parts:
        raise ValueError(f"{value!r} must be a POSIX path inside halo-dop-smoke")
    mounted = path if path.is_absolute() else PurePosixPath(VOLUME_MOUNT) / path
    if not mounted.is_relative_to(VOLUME_MOUNT) or mounted == PurePosixPath(VOLUME_MOUNT):
        raise ValueError(f"{value!r} must point inside /mnt/halo")
    return Path(str(mounted))


def validate_output_name(output_name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", output_name):
        raise ValueError(
            "output_name must be 1-96 letters, digits, dots, underscores or hyphens; start with a letter/digit"
        )


def load_config(config_name: str, dataset_path: str, output_name: str, max_steps: int) -> dict:
    require_recipe(config_name)
    if max_steps < 0:
        raise ValueError("max_steps must be 0 (one epoch) or a positive step override")
    validate_output_name(output_name)
    values = yaml.safe_load((Path(CONFIG_ROOT) / f"{config_name}.yaml").read_text(encoding="utf-8"))
    if dataset_path:
        values["dataset"] = [str(resolve_volume_path(dataset_path))]
    values["output_dir"] = str(VOLUME_ROOT / "checkpoints" / output_name)
    if max_steps:
        values["max_steps"] = max_steps
        values["warmup_steps"] = min(values["warmup_steps"], max(1, max_steps // 10))
        values["save_steps"] = min(values["save_steps"], max_steps)
    return values


def build_recipe_parser(config_name: str) -> "HaloArgumentParser":
    recipe = require_recipe(config_name)
    module = importlib.import_module(recipe.script_module)
    types = tuple(getattr(module, name) for name in recipe.argument_classes)
    return HaloArgumentParser((*types, module.ModelArguments, module.ParallelismArguments))


def apply_overrides(config_name: str, values: dict, overrides: tuple[str, ...]) -> dict:
    """Return values with each override cast to its field type by Halo's own override parser, which refuses unknown
    keys; the values a run then sees match what `halo launch` builds from the same flags."""
    if not overrides:
        return values
    with TemporaryDirectory() as directory:
        recipe_file = Path(directory) / "recipe.yaml"
        recipe_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        merged = build_recipe_parser(config_name).load_values([str(recipe_file), *build_override_flags(overrides)])
    return {**values, **{key: merged[key] for key, _ in map(split_override, overrides)}}


def parse_config(config_name: str, values: dict) -> None:
    # The CPU preflight container has no GPU, and TrainingArguments refuses bf16 there unless use_cpu is set. The flag
    # is applied to the parsed copy only: the values that reach the H100 run are unchanged.
    build_recipe_parser(config_name).parse_dict({**values, "use_cpu": True})


def validate_messages(messages: list, role: str | None = None) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError("each conversation must be a nonempty message list")
    for message in messages:
        if (
            not isinstance(message, dict)
            or message.get("role") not in ("system", "user", "assistant")
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError("each message needs a supported role and nonempty text content")
    if role and messages[0]["role"] != role:
        raise ValueError(f"conversation must start with an explicit {role} message")


def count_sft_tokens(row: dict, tokenizer, render, values: dict, line_number: int) -> tuple[int, int, int]:
    prompt = row["prompt"]
    if prompt[-1]["role"] != "assistant":
        raise ValueError(f"row {line_number}: SFT prompt must include its assistant answer")
    sequence_tokens = len(tokenize_rendered(tokenizer, render(prompt))["input_ids"])
    prompt_tokens = len(tokenize_rendered(tokenizer, render(prompt[:-1]), for_generation=True)["input_ids"])
    if sequence_tokens > values["max_length"]:
        raise ValueError(f"row {line_number}: {sequence_tokens} tokens exceed max_length")
    return prompt_tokens, sequence_tokens - prompt_tokens, sequence_tokens


def count_grpo_tokens(row: dict, tokenizer, render, values: dict, line_number: int) -> tuple[int, int, int]:
    completions, rewards = row["completions"], row["rewards"]
    if not isinstance(completions, list) or not isinstance(rewards, list) or len(completions) != len(rewards):
        raise ValueError(f"row {line_number}: completions/rewards must be aligned lists")
    if any(type(reward) not in (int, float) or reward not in (0, 1) for reward in rewards):
        raise ValueError(f"row {line_number}: pipeline rewards must be binary numbers")
    if set(rewards) != {0, 1}:
        raise ValueError(f"row {line_number}: GRPO needs both passing and failing completions")
    for completion in completions:
        validate_messages(completion, "assistant")
    prompt_text, texts = render_prompt_completions(
        render, row["prompt"], [("completions", completion) for completion in completions]
    )
    prompt_ids, answers = tokenize_prompt_completions(
        prompt_text,
        texts,
        tokenizer,
        max_prompt_length=None,
        max_completion_length=None,
        truncation_mode="keep_end",
        joint_boundary=False,
        eos_token_ids=resolve_eos_token_ids(tokenizer),
    )
    prompt_tokens, completion_tokens = len(prompt_ids), max(map(len, answers))
    if prompt_tokens > values["max_prompt_length"] or completion_tokens > values["max_completion_length"]:
        raise ValueError(
            f"row {line_number}: {prompt_tokens} prompt/{completion_tokens} completion tokens exceed caps"
        )
    return prompt_tokens, completion_tokens, prompt_tokens + completion_tokens


def count_dpo_tokens(row: dict, tokenizer, _render, values: dict, line_number: int) -> tuple[int, int, int]:
    if [message["role"] for message in row["prompt"]] != ["system", "user"]:
        raise ValueError(f"row {line_number}: DPO prompt needs a system message and a user message")
    for field in ("chosen", "rejected"):
        validate_messages(row[field], "assistant")
        if len(row[field]) != 1:
            raise ValueError(f"row {line_number}: {field} must be one assistant continuation")
    tokens = tokenize_preference_row(
        render_preference_row(row, tokenizer),
        tokenizer,
        max_prompt_length=None,
        max_completion_length=None,
        truncation_mode=values["truncation_mode"],
        eos_token_ids=resolve_eos_token_ids(tokenizer),
    )
    prompt = len(tokens["prompt_input_ids"])
    completion = max(len(tokens["chosen_input_ids"]), len(tokens["rejected_input_ids"]))
    if prompt + completion > values["max_length"]:
        raise ValueError(f"row {line_number}: {prompt + completion} tokens exceed max_length")
    return prompt, completion, prompt + completion


TOKEN_COUNTERS = {"sft": count_sft_tokens, "grpo": count_grpo_tokens, "dpo": count_dpo_tokens}


def check_dataset(config_name: str, values: dict) -> dict:
    """Reject schema drift and truncation using Halo's rendering/tokenization before allocating a GPU."""
    path = resolve_volume_path(values["dataset"][0])
    if not path.is_file() or path.suffix != ".jsonl":
        raise ValueError("dataset_path must name a pipeline JSONL file on halo-dop-smoke")
    tokenizer = AutoTokenizer.from_pretrained(values["model_name_or_path"], token=False)
    render = partial(render_chat_template, tokenizer)
    peaks = {"rows": 0, "max_prompt_tokens": 0, "max_completion_tokens": 0, "max_sequence_tokens": 0}
    count_tokens = TOKEN_COUNTERS[require_recipe(config_name).objective]
    system_message = None
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = row["prompt"]
            validate_messages(prompt, "system")
            if system_message is None:
                system_message = prompt[0]["content"]
            if prompt[0]["content"] != system_message:
                raise ValueError(f"row {line_number}: system message must be fixed across the dataset")
            prompt_tokens, completion_tokens, sequence_tokens = count_tokens(
                row, tokenizer, render, values, line_number
            )
            peaks["rows"] += 1
            peaks["max_prompt_tokens"] = max(peaks["max_prompt_tokens"], prompt_tokens)
            peaks["max_completion_tokens"] = max(peaks["max_completion_tokens"], completion_tokens)
            peaks["max_sequence_tokens"] = max(peaks["max_sequence_tokens"], sequence_tokens)
    if not peaks["rows"]:
        raise ValueError("dataset is empty")
    return peaks


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=2, memory=16384, timeout=1800)
def check_configs(
    config_name: str, dataset_path: str, output_name: str, max_steps: int = 0, overrides: tuple[str, ...] = ()
) -> dict:
    overrides = validate_overrides(overrides)
    # The dataset caps below must be the ones the run will use, so the overrides apply before either check.
    values = apply_overrides(config_name, load_config(config_name, dataset_path, output_name, max_steps), overrides)
    parse_config(config_name, values)
    result = {"config": config_name, "parser": "ok", "overrides": list(overrides), "values": values}
    if dataset_path:
        volume.reload()
        (VOLUME_ROOT / "tmp").mkdir(parents=True, exist_ok=True)
        result["dataset"] = check_dataset(config_name, values)
        volume.commit()
    return result


def summarize_log(output_dir: Path) -> list[str]:
    log = output_dir / "log" / "run.log"
    if not log.is_file():
        return []
    return [line for line in log.read_text(errors="replace").splitlines() if LOG_PATTERN.search(line)][-40:]


@app.function(image=image, gpu="H100", volumes={VOLUME_MOUNT: volume}, cpu=8, memory=65536, timeout=3600)
def train(
    config_name: str, dataset_path: str, output_name: str, max_steps: int = 0, overrides: tuple[str, ...] = ()
) -> dict:
    overrides = validate_overrides(overrides)
    if not dataset_path:
        raise ValueError("train requires dataset_path; run the CPU check stage first")
    volume.reload()
    values = load_config(config_name, dataset_path, output_name, max_steps)
    output_dir = Path(values["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("output_name is already populated; use a new output_name")
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "merged"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(VOLUME_ROOT).free < 50 * 1024**3:
        raise RuntimeError(
            "training requires at least 50 GiB free on halo-dop-smoke for weights, caches and checkpoints"
        )
    subprocess.run(["nvidia-smi"], check=True, capture_output=True, text=True)
    os.chdir("/workspace")
    cfg = build_inline_config(values)
    peaks: list[int] = []
    errors: list[str] = []
    started = time.monotonic()
    result = None
    try:
        with measure_gpu_memory(GPU_POLL_SECONDS, check=True) as (peaks, errors):
            started = time.monotonic()
            result = wh.launch(build_launch_request(config_name, cfg, overrides))
    finally:
        summary = {
            "returncode": result.returncode if result is not None else None,
            "config": config_name,
            "overrides": list(overrides),
            "wall_seconds": round(time.monotonic() - started, 1),
            "nvidia_smi_peak_mib": max(peaks) if peaks else None,
            "memory_sampling_errors": errors,
            "output_dir": str(output_dir),
            "log_lines": summarize_log(output_dir),
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        volume.commit()
    if result.returncode:
        raise RuntimeError(json.dumps(summary))
    return summary


def build_launch_request(config_name: str, cfg: "wh.InlineConfig", overrides: tuple[str, ...]) -> "wh.LaunchRequest":
    return wh.LaunchRequest(
        method=wh.TrainingMethod(require_recipe(config_name).launch_method),
        config=cfg,
        nproc=1,
        overrides=tuple(wh.override(*split_override(text)) for text in overrides),
    )


def require_latest_adapter(output_dir: Path) -> Path:
    candidates = []
    for path in output_dir.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and all(
            (path / name).is_file()
            for name in ("trainer_state.json", "adapter_config.json", "adapter_model.safetensors")
        ):
            candidates.append((int(match[1]), path))
    if not candidates:
        raise FileNotFoundError(f"no complete LoRA checkpoint under {output_dir}")
    return max(candidates)[1]


def merge_into(adapter_dir: Path, output_name: str) -> dict:
    """Merge `adapter_dir` into its base model at merged/<output_name>; refuses a populated output."""
    merged_dir = VOLUME_ROOT / "merged" / output_name
    if merged_dir.exists() and any(merged_dir.iterdir()):
        raise FileExistsError("merged output is already populated; choose a fresh output_name for training")
    if shutil.disk_usage(VOLUME_ROOT).free < 25 * 1024**3:
        raise RuntimeError("merge requires at least 25 GiB free on halo-dop-smoke")
    started = time.monotonic()
    try:
        subprocess.run(
            [
                sys.executable,
                "scripts/after_training/merge_peft_adapters.py",
                f"--adapter_dir={adapter_dir}",
                f"--output_dir={merged_dir}",
                "--device_map=cpu",
            ],
            check=True,
            cwd="/workspace",
        )
    finally:
        volume.commit()
    return {
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
        "merge_seconds": round(time.monotonic() - started, 1),
        "merged_files": sorted(path.name for path in merged_dir.iterdir()),
    }


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=8, memory=65536, timeout=1800)
def merge(output_name: str) -> dict:
    validate_output_name(output_name)
    volume.reload()
    output_dir = VOLUME_ROOT / "checkpoints" / output_name
    summary_path = output_dir / "training_summary.json"
    if not summary_path.is_file() or json.loads(summary_path.read_text(encoding="utf-8"))["returncode"] != 0:
        raise RuntimeError("merge requires a completed successful train stage; inspect training_summary.json")
    adapter_dir = require_latest_adapter(output_dir)
    step = json.loads((adapter_dir / "trainer_state.json").read_text(encoding="utf-8"))["global_step"]
    return {**merge_into(adapter_dir, output_name), "global_step": step}


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=8, memory=65536, timeout=1800)
def merge_adapter(adapter_path: str, output_name: str) -> dict:
    """Merge an adapter that was not trained here (one uploaded to the Volume, e.g. a weight average)."""
    validate_output_name(output_name)
    volume.reload()
    adapter_dir = resolve_volume_path(adapter_path)
    missing = [
        name for name in ("adapter_config.json", "adapter_model.safetensors") if not (adapter_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{adapter_path} on halo-dop-smoke lacks {missing}")
    return merge_into(adapter_dir, output_name)


@app.local_entrypoint()
def main(
    stage: str = "check",
    config_name: str = "sft_reference",
    dataset_path: str = "",
    output_name: str = "",
    max_steps: int = 0,
    timeout: int = 3600,
    overrides: str = "",
    adapter_path: str = "",
) -> None:
    """`overrides` is comma-separated KEY=VALUE scalars for Halo, e.g. `kl_beta=0.05,learning_rate=3e-6`.

    `--stage merge-adapter --adapter-path DIR` merges an adapter folder already on the Volume (no training).
    """
    if stage not in ("check", "train", "merge", "merge-adapter"):
        raise ValueError("stage must be check, train, merge or merge-adapter")
    if bool(adapter_path) != (stage == "merge-adapter"):
        raise ValueError("--adapter-path goes with --stage merge-adapter, and only with it")
    require_recipe(config_name)
    override_values = split_override_list(overrides)
    output_name = output_name or config_name
    validate_output_name(output_name)
    if not 60 <= timeout <= 86400:
        raise ValueError("timeout must be 60-86400 seconds")
    if stage == "merge":
        result = merge.with_options(timeout=timeout).remote(output_name)
    elif stage == "merge-adapter":
        resolve_volume_path(adapter_path)
        result = merge_adapter.with_options(timeout=timeout).remote(adapter_path, output_name)
    else:
        if stage == "train" and not dataset_path:
            raise ValueError("train requires --dataset-path on halo-dop-smoke")
        # Only after the CPU parser and data checks succeed can the H100 function be scheduled.
        result = check_configs.remote(config_name, dataset_path, output_name, max_steps, override_values)
        if stage == "train":
            result = train.with_options(timeout=timeout).remote(
                config_name, dataset_path, output_name, max_steps, override_values
            )
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
