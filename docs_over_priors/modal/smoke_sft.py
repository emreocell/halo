"""Modal smoke tests for Halo on Ministral-3-8B: LoRA SFT, adapter merge, merged-model load, offline GRPO.

Every stage is its own Modal function so a failure never repays an earlier one. The Hopper image is pulled once and
cached by Modal; files live on one Volume. Nothing here needs a Hugging Face token: the model and datasets are public.

    modal run docs_over_priors/modal/smoke_sft.py --stage probe     # CPU only: versions, tools, vLLM presence
    modal run docs_over_priors/modal/smoke_sft.py --stage check     # CPU only: parse both configs with Halo's parser
    modal run docs_over_priors/modal/smoke_sft.py --stage sft       # 1x H100, LoRA SFT, max_steps from --max-steps
    modal run docs_over_priors/modal/smoke_sft.py --stage merge     # CPU: merge the adapter into the base
    modal run docs_over_priors/modal/smoke_sft.py --stage verify    # L4: load the merged model and generate
    modal run docs_over_priors/modal/smoke_sft.py --stage grpo      # 1x H100, offline GRPO on synthetic groups
"""

import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
VOLUME_MOUNT = "/mnt/halo"  # a plain str: the client may run on Windows, where Path would mangle it
VOLUME_ROOT = Path(VOLUME_MOUNT)
SFT_OUTPUT = VOLUME_ROOT / "checkpoints" / "ministral3-8b-smoke-sft-lora"
MERGED_OUTPUT = VOLUME_ROOT / "merged" / "ministral3-8b-smoke-sft-lora"
GRPO_OUTPUT = VOLUME_ROOT / "checkpoints" / "ministral3-8b-smoke-offline-grpo-lora"
GRPO_DATA = VOLUME_ROOT / "data" / "gsm8k_synthetic_offline_grpo.jsonl"

# The language model's projections only: a name list would also adapt Pixtral's attention and feed-forward.
LORA_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)

LOG_PATTERN = re.compile(
    r"train_runtime|samples_per_second|steps_per_second|peak|reserved|tok/s|tokens_per|grad_norm|loss"
)
GPU_POLL_SECONDS = 2.0

app = modal.App("halo-ministral3-8b-smoke")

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
            "HALO_IN_CONTAINER": "1",
        }
    )
)

with image.imports():
    import datasets
    import torch
    import transformers
    import whitehalo as wh
    from safetensors import safe_open

    from halo.configs.parser import HaloArgumentParser

volume = modal.Volume.from_name("halo-dop-smoke", create_if_missing=True, version=2)


def make_directories() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "merged", "data"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)


def config_entries(values: dict) -> tuple:
    entries = []
    for key, value in values.items():
        if isinstance(value, dict):
            value = wh.ConfigTable(entries=config_entries(value))
        entries.append(wh.ConfigEntry(key=key, value=value))
    return tuple(entries)


def inline_config(values: dict):
    """Split the keys InlineConfig types itself from the rest, which travel as entries."""
    reserved = ("model_name_or_path", "output_dir", "dataset")
    extra = {key: value for key, value in values.items() if key not in reserved}
    return wh.InlineConfig(
        model_name_or_path=values["model_name_or_path"],
        output_dir=Path(values["output_dir"]),
        dataset=tuple(values["dataset"]),
        extra=config_entries(extra),
    )


def lora_entries() -> dict:
    return {
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": LORA_TARGETS,
    }


def sft_values(max_steps: int, num_rows: int) -> dict:
    return {
        "model_name_or_path": MODEL_ID,
        "output_dir": str(SFT_OUTPUT),
        "dataset": [f"HuggingFaceH4/ultrachat_200k@train_sft[:{num_rows}]"],
        "use_liger_kernel": False,  # Liger has no applier for this class
        "conversation_field": "messages",
        # [/INST] immediately precedes the assistant content in the Ministral 3 template.
        "assistant_message_template": "[/INST]",
        **lora_entries(),
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 2,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 2,
        "max_steps": max_steps,
        "max_length": 2048,
        "packing": False,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": max_steps,
        "save_only_model": True,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "enable_efficiency_metrics": True,
        "dataloader_num_workers": 2,
    }


def grpo_values(max_steps: int) -> dict:
    return {
        "model_name_or_path": MODEL_ID,
        "output_dir": str(GRPO_OUTPUT),
        "dataset": [str(GRPO_DATA)],
        "use_liger_kernel": False,
        "loss_type": "dapo",
        "initial_min_log_prob": -0.5,
        **lora_entries(),
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": 5.0e-6,
        "warmup_steps": 1,
        "max_steps": max_steps,
        "max_prompt_length": 512,
        "max_completion_length": 512,
        "save_strategy": "steps",
        "save_steps": max_steps,
        "save_only_model": True,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "enable_efficiency_metrics": True,
        "dataloader_num_workers": 0,
        "remove_unused_columns": False,
        "dataloader_drop_last": True,
    }


def sample_gpu_memory(stop: threading.Event, peaks: list[int]) -> None:
    while not stop.is_set():
        query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        out = subprocess.run(query, capture_output=True, text=True, check=False).stdout.split()
        if out:
            peaks.append(max(int(value) for value in out))
        stop.wait(GPU_POLL_SECONDS)


def summarize_log(output_dir: Path) -> list[str]:
    log = output_dir / "log" / "run.log"
    if not log.exists():
        return []
    return [line for line in log.read_text(errors="replace").splitlines() if LOG_PATTERN.search(line)][-40:]


def run_training(launch, output_dir: Path) -> dict:
    make_directories()
    peaks: list[int] = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample_gpu_memory, args=(stop, peaks), daemon=True)
    sampler.start()
    started = time.monotonic()
    result = launch()
    wall_seconds = time.monotonic() - started
    stop.set()
    sampler.join()
    volume.commit()
    return {
        "returncode": result.returncode,
        "wall_seconds": round(wall_seconds, 1),
        "nvidia_smi_peak_mib": max(peaks) if peaks else None,
        "output_dir": str(output_dir),
        "log_lines": summarize_log(output_dir),
    }


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=4, memory=16384, timeout=900)
def probe() -> dict:
    scripts = sorted(path.name for path in Path("/workspace/scripts/after_training").glob("*.py"))
    return {
        # torch's version type is its own class, which the Windows client cannot unpickle: return plain str.
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "whitehalo": importlib.metadata.version("whitehalo"),
        "peft": importlib.metadata.version("peft"),
        "trl": importlib.metadata.version("trl"),
        "vllm_importable": importlib.util.find_spec("vllm") is not None,
        "after_training_scripts": scripts,
    }


@app.function(image=image, cpu=2, memory=16384, timeout=900)
def check_configs() -> dict:
    """Parse both configs with the real Halo dataclasses on a CPU container, so a bad key never costs GPU time."""
    sft_script = importlib.import_module("scripts.training.sft")
    grpo_script = importlib.import_module("scripts.training.grpo.offline")
    cases = {
        "sft": (
            (
                sft_script.SFTScriptArguments,
                sft_script.SFTConfig,
                sft_script.ModelArguments,
                sft_script.ParallelismArguments,
            ),
            sft_values(10, 256),
        ),
        "offline_grpo": (
            (
                grpo_script.OfflineGRPOScriptArguments,
                grpo_script.OfflineGRPOConfig,
                grpo_script.ModelArguments,
                grpo_script.ParallelismArguments,
            ),
            grpo_values(5),
        ),
    }
    verdicts = {}
    for name, (types, values) in cases.items():
        try:
            HaloArgumentParser(types).parse_dict(values)
            verdicts[name] = "ok"
        except Exception as error:  # noqa: BLE001 - the message is the result
            verdicts[name] = f"{type(error).__name__}: {error}"
    return verdicts


@app.function(
    image=image,
    gpu="H100",
    volumes={VOLUME_MOUNT: volume},
    timeout=40 * 60,
)
def train_sft(max_steps: int = 10, num_rows: int = 256) -> dict:
    os.chdir("/workspace")
    cfg = inline_config(sft_values(max_steps, num_rows))
    return run_training(lambda: wh.sft(cfg, nproc=1), SFT_OUTPUT)


@app.function(
    image=image,
    volumes={VOLUME_MOUNT: volume},
    cpu=8,
    memory=65536,
    timeout=30 * 60,
)
def merge_adapter() -> dict:
    volume.reload()
    make_directories()
    adapters = sorted(SFT_OUTPUT.rglob("adapter_model.safetensors"), key=lambda path: len(path.parts))
    if not adapters:
        raise FileNotFoundError(f"no adapter_model.safetensors under {SFT_OUTPUT}")
    adapter_dir = adapters[0].parent
    with safe_open(adapters[0], framework="pt") as handle:
        keys = list(handle.keys())
    started = time.monotonic()
    subprocess.run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            f"--adapter_dir={adapter_dir}",
            f"--output_dir={MERGED_OUTPUT}",
        ],
        check=True,
        cwd="/workspace",
    )
    seconds = time.monotonic() - started
    volume.commit()
    return {
        "adapter_dir": str(adapter_dir),
        "adapter_keys": len(keys),
        "adapter_keys_outside_language_model": sum("language_model" not in key for key in keys),
        "merge_seconds": round(seconds, 1),
        "merged_files": sorted(path.name for path in MERGED_OUTPUT.iterdir()),
    }


@app.function(
    image=image,
    gpu="L4",
    volumes={VOLUME_MOUNT: volume},
    timeout=20 * 60,
)
def verify_merged() -> dict:
    volume.reload()
    tokenizer = transformers.AutoTokenizer.from_pretrained(MERGED_OUTPUT)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        MERGED_OUTPUT, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    messages = [{"role": "user", "content": "Reply with one short sentence about the sea."}]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    inputs = {name: tensor.to("cuda") for name, tensor in inputs.items()}
    output = model.generate(**inputs, max_new_tokens=24, do_sample=False)
    text = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return {
        "model_class": type(model).__name__,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "generation": text,
    }


def build_offline_grpo_rows(num_prompts: int) -> list[dict]:
    """Synthetic groups for a smoke run: the gold GSM8K answer scores 1, copies with a wrong final number score 0."""
    rows = datasets.load_dataset("openai/gsm8k", "main", split=f"train[:{num_prompts}]")
    groups = []
    for row in rows:
        gold = row["answer"]
        final = gold.rsplit("####", 1)[-1].strip().replace(",", "")
        if not final.lstrip("-").isdigit():
            continue
        wrong = [gold.rsplit("####", 1)[0] + f"#### {int(final) + offset}" for offset in (1, 2, 3)]
        completions = [gold, *wrong]
        groups.append(
            {
                "prompt": [{"role": "user", "content": row["question"]}],
                "completions": [[{"role": "assistant", "content": text}] for text in completions],
                "rewards": [1.0, 0.0, 0.0, 0.0],
            }
        )
    return groups


@app.function(
    image=image,
    gpu="H100",
    volumes={VOLUME_MOUNT: volume},
    timeout=30 * 60,
)
def train_offline_grpo(max_steps: int = 5, num_prompts: int = 64) -> dict:
    make_directories()
    GRPO_DATA.write_text("\n".join(json.dumps(group) for group in build_offline_grpo_rows(num_prompts)) + "\n")
    os.chdir("/workspace")
    cfg = inline_config(grpo_values(max_steps))
    return run_training(lambda: wh.grpo(cfg, mode=wh.GrpoMode.OFFLINE, nproc=1), GRPO_OUTPUT)


STAGES = {
    "probe": lambda args: probe.remote(),
    "check": lambda args: check_configs.remote(),
    "sft": lambda args: train_sft.remote(max_steps=args["max_steps"]),
    "merge": lambda args: merge_adapter.remote(),
    "verify": lambda args: verify_merged.remote(),
    "grpo": lambda args: train_offline_grpo.remote(max_steps=args["max_steps"]),
}


@app.local_entrypoint()
def main(stage: str, max_steps: int = 10) -> None:
    if stage not in STAGES:
        raise SystemExit(f"stage must be one of {sorted(STAGES)}")
    sys.stdout.write(json.dumps(STAGES[stage]({"max_steps": max_steps}), indent=2) + "\n")
