"""CPU config/data preflight, single-H100 Halo training, and CPU LoRA merge on a persistent Modal Volume."""

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path, PurePosixPath

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_MOUNT = "/mnt/halo"
VOLUME_ROOT = Path(VOLUME_MOUNT)
CONFIG_ROOT = "/opt/docs_over_priors/configs"
CONFIG_NAMES = ("sft_reference", "sft_rft", "grpo_offline")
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
)

with image.imports():
    import whitehalo as wh
    import yaml
    from transformers import AutoTokenizer

    from halo.configs.parser import HaloArgumentParser
    from halo.data.chat_render import render_chat_template, tokenize_rendered
    from halo.data.pipeline.prompt_completion import render_prompt_completions, tokenize_prompt_completions
    from halo.data.turn_markers import resolve_eos_token_ids

volume = modal.Volume.from_name("halo-dop-smoke", create_if_missing=True, version=2)

# Upload a pipeline JSONL before check/train, e.g.:
# modal volume put halo-dop-smoke ./reference_sft.jsonl data/reference_sft.jsonl
# modal run docs_over_priors/modal/train_halo.py --stage train --config-name sft_reference \
#   --dataset-path data/reference_sft.jsonl --output-name reference-v1 --max-steps 20 --timeout 2400


def config_entries(values: dict) -> tuple:
    entries = []
    for key, value in values.items():
        if isinstance(value, dict):
            value = wh.ConfigTable(entries=config_entries(value))
        entries.append(wh.ConfigEntry(key=key, value=value))
    return tuple(entries)


def inline_config(values: dict):
    reserved = ("model_name_or_path", "output_dir", "dataset")
    return wh.InlineConfig(
        model_name_or_path=values["model_name_or_path"],
        output_dir=Path(values["output_dir"]),
        dataset=tuple(values["dataset"]),
        extra=config_entries({key: value for key, value in values.items() if key not in reserved}),
    )


def resolve_volume_path(value: str) -> Path:
    """Accept a Volume-relative or mounted POSIX path, refusing traversal outside the Volume."""
    path = PurePosixPath(value)
    if not value or "\\" in value or ".." in path.parts:
        raise ValueError("dataset_path must be a POSIX path inside halo-dop-smoke")
    mounted = path if path.is_absolute() else PurePosixPath(VOLUME_MOUNT) / path
    if not mounted.is_relative_to(VOLUME_MOUNT) or mounted == PurePosixPath(VOLUME_MOUNT):
        raise ValueError("dataset_path must point inside /mnt/halo")
    return Path(str(mounted))


def validate_output_name(output_name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", output_name):
        raise ValueError(
            "output_name must be 1-96 letters, digits, dots, underscores or hyphens; start with a letter/digit"
        )


def load_config(config_name: str, dataset_path: str, output_name: str, max_steps: int) -> dict:
    if config_name not in CONFIG_NAMES:
        raise ValueError(f"config_name must be one of {CONFIG_NAMES}")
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


def parse_config(config_name: str, values: dict) -> None:
    module = importlib.import_module(
        "scripts.training.grpo.offline" if config_name == "grpo_offline" else "scripts.training.sft"
    )
    types = (
        (module.OfflineGRPOScriptArguments, module.OfflineGRPOConfig)
        if config_name == "grpo_offline"
        else (module.SFTScriptArguments, module.SFTConfig)
    )
    # The CPU preflight container has no GPU, and TrainingArguments refuses bf16 there unless use_cpu is set. The flag
    # is applied to the parsed copy only: the values that reach the H100 run are unchanged.
    HaloArgumentParser((*types, module.ModelArguments, module.ParallelismArguments)).parse_dict(
        {**values, "use_cpu": True}
    )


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


def check_dataset(config_name: str, values: dict) -> dict:
    """Reject schema drift and truncation using Halo's rendering/tokenization before allocating a GPU."""
    path = resolve_volume_path(values["dataset"][0])
    if not path.is_file() or path.suffix != ".jsonl":
        raise ValueError("dataset_path must name a pipeline JSONL file on halo-dop-smoke")
    tokenizer = AutoTokenizer.from_pretrained(values["model_name_or_path"], token=False)
    render = partial(render_chat_template, tokenizer)
    peaks = {"rows": 0, "max_prompt_tokens": 0, "max_completion_tokens": 0, "max_sequence_tokens": 0}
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
            if config_name == "grpo_offline":
                completions, rewards = row["completions"], row["rewards"]
                if (
                    not isinstance(completions, list)
                    or not isinstance(rewards, list)
                    or len(completions) != len(rewards)
                ):
                    raise ValueError(f"row {line_number}: completions/rewards must be aligned lists")
                if any(type(reward) not in (int, float) or reward not in (0, 1) for reward in rewards):
                    raise ValueError(f"row {line_number}: pipeline rewards must be binary numbers")
                if set(rewards) != {0, 1}:
                    raise ValueError(f"row {line_number}: GRPO needs both passing and failing completions")
                for completion in completions:
                    validate_messages(completion, "assistant")
                prompt_text, texts = render_prompt_completions(
                    render, prompt, [("completions", completion) for completion in completions]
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
                sequence_tokens = prompt_tokens + completion_tokens
                if prompt_tokens > values["max_prompt_length"] or completion_tokens > values["max_completion_length"]:
                    raise ValueError(
                        f"row {line_number}: {prompt_tokens} prompt/{completion_tokens} completion tokens exceed caps"
                    )
            else:
                if prompt[-1]["role"] != "assistant":
                    raise ValueError(f"row {line_number}: SFT prompt must include its assistant answer")
                sequence_tokens = len(tokenize_rendered(tokenizer, render(prompt))["input_ids"])
                prompt_tokens = len(
                    tokenize_rendered(tokenizer, render(prompt[:-1]), for_generation=True)["input_ids"]
                )
                completion_tokens = sequence_tokens - prompt_tokens
                if sequence_tokens > values["max_length"]:
                    raise ValueError(f"row {line_number}: {sequence_tokens} tokens exceed max_length")
            peaks["rows"] += 1
            peaks["max_prompt_tokens"] = max(peaks["max_prompt_tokens"], prompt_tokens)
            peaks["max_completion_tokens"] = max(peaks["max_completion_tokens"], completion_tokens)
            peaks["max_sequence_tokens"] = max(peaks["max_sequence_tokens"], sequence_tokens)
    if not peaks["rows"]:
        raise ValueError("dataset is empty")
    return peaks


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=2, memory=16384, timeout=1800)
def check_configs(config_name: str, dataset_path: str, output_name: str, max_steps: int = 0) -> dict:
    values = load_config(config_name, dataset_path, output_name, max_steps)
    parse_config(config_name, values)
    result = {"config": config_name, "parser": "ok", "values": values}
    if dataset_path:
        volume.reload()
        (VOLUME_ROOT / "tmp").mkdir(parents=True, exist_ok=True)
        result["dataset"] = check_dataset(config_name, values)
        volume.commit()
    return result


def sample_gpu_memory(stop: threading.Event, peaks: list[int], errors: list[str]) -> None:
    while not stop.is_set():
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            )
            peaks.append(max(int(value) for value in result.stdout.split()))
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            errors.append(f"{type(error).__name__}: {error}")
            return
        stop.wait(GPU_POLL_SECONDS)


def summarize_log(output_dir: Path) -> list[str]:
    log = output_dir / "log" / "run.log"
    if not log.is_file():
        return []
    return [line for line in log.read_text(errors="replace").splitlines() if LOG_PATTERN.search(line)][-40:]


@app.function(image=image, gpu="H100", volumes={VOLUME_MOUNT: volume}, cpu=8, memory=65536, timeout=3600)
def train(config_name: str, dataset_path: str, output_name: str, max_steps: int = 0) -> dict:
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
    cfg = inline_config(values)
    peaks: list[int] = []
    errors: list[str] = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample_gpu_memory, args=(stop, peaks, errors), daemon=True)
    sampler.start()
    started = time.monotonic()
    result = None
    try:
        result = (
            wh.grpo(cfg, mode=wh.GrpoMode.OFFLINE, nproc=1) if config_name == "grpo_offline" else wh.sft(cfg, nproc=1)
        )
    finally:
        stop.set()
        sampler.join(timeout=20)
        summary = {
            "returncode": result.returncode if result is not None else None,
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


def find_latest_adapter(output_dir: Path) -> Path:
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


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=8, memory=65536, timeout=1800)
def merge(output_name: str) -> dict:
    validate_output_name(output_name)
    volume.reload()
    output_dir = VOLUME_ROOT / "checkpoints" / output_name
    summary_path = output_dir / "training_summary.json"
    if not summary_path.is_file() or json.loads(summary_path.read_text(encoding="utf-8"))["returncode"] != 0:
        raise RuntimeError("merge requires a completed successful train stage; inspect training_summary.json")
    adapter_dir = find_latest_adapter(output_dir)
    step = json.loads((adapter_dir / "trainer_state.json").read_text(encoding="utf-8"))["global_step"]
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
        "global_step": step,
        "merge_seconds": round(time.monotonic() - started, 1),
        "merged_files": sorted(path.name for path in merged_dir.iterdir()),
    }


@app.local_entrypoint()
def main(
    stage: str = "check",
    config_name: str = "sft_reference",
    dataset_path: str = "",
    output_name: str = "",
    max_steps: int = 0,
    timeout: int = 3600,
) -> None:
    if stage not in ("check", "train", "merge"):
        raise ValueError("stage must be check, train or merge")
    if config_name not in CONFIG_NAMES:
        raise ValueError(f"config_name must be one of {CONFIG_NAMES}")
    output_name = output_name or config_name
    validate_output_name(output_name)
    if not 60 <= timeout <= 86400:
        raise ValueError("timeout must be 60-86400 seconds")
    if stage == "merge":
        result = merge.with_options(timeout=timeout).remote(output_name)
    else:
        if stage == "train" and not dataset_path:
            raise ValueError("train requires --dataset-path on halo-dop-smoke")
        # Only after the CPU parser and data checks succeed can the H100 function be scheduled.
        result = check_configs.remote(config_name, dataset_path, output_name, max_steps)
        if stage == "train":
            result = train.with_options(timeout=timeout).remote(config_name, dataset_path, output_name, max_steps)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
