"""Modal sampling stage: k completions per prompt from Ministral-3-8B on one H100 with vLLM's offline engine.

Runs on Halo's separate vLLM image (the Halo training image carries no vLLM). The Hub release is served in Mistral
format, which applies the model's long-context query scale from params.json. Prompts are always rendered with the
explicit system message each row carries: the Hub chat template would otherwise add a dated default system prompt.

Input rows: {"id": str, "prompt": [{"role", "content"}, ...]}.
Output rows: {"id", "completions": [str, ...], "finish_reasons": [str, ...]}.

    modal run docs_over_priors/modal/sample_vllm.py --stage probe       # CPU: versions, model class vLLM resolves
    modal run docs_over_priors/modal/sample_vllm.py --stage download    # CPU: model files into the Volume
    modal run docs_over_priors/modal/sample_vllm.py --stage render      # CPU: show how the system message renders
    modal run docs_over_priors/modal/sample_vllm.py --stage sample --input-path prompts.jsonl --output-name out.jsonl
    # Add --adapter-run RUN to use the latest complete checkpoint in halo-dop-smoke/checkpoints/RUN.
    modal volume get halo-dop-sampling outputs/out.jsonl ./out.jsonl     # fetch the samples
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import get_args

import modal

from docs_over_priors.modal.checkpoints import require_latest_adapter, validate_output_name
from docs_over_priors.modal.gpu_memory import measure_gpu_memory
from docs_over_priors.sampling_adapter import load_sampling_adapter, verify_model_revision

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
VOLUME_MOUNT = "/mnt/halo"  # a plain str: the client may run on Windows, where Path would mangle it
CHECKPOINT_MOUNT = "/mnt/halo-training"
VOLUME_ROOT = Path(VOLUME_MOUNT)
MODEL_DIR = VOLUME_ROOT / "models" / "ministral3-8b-bf16"
INPUT_DIR = VOLUME_ROOT / "inputs"
OUTPUT_DIR = VOLUME_ROOT / "outputs"
# Mistral-format files only: the repo also ships a 17 GB HF-format copy of the weights that this stage never reads.
MODEL_FILES = ("params.json", "consolidated.safetensors", "tekken.json", "SYSTEM_PROMPT.txt")
UNWANTED_DEFAULT_PROMPT_MARKERS = ("Le Chat", "The current date is")
GPU_POLL_SECONDS = 1.0
MODAL_DEPS_DIR = "/opt/modal_client_deps"
MODAL_CLIENT_REQUIREMENTS = (
    "aiohttp cbor2 certifi 'click~=8.1' 'grpclib>=0.4.7,<0.4.10' 'protobuf>=4.21.3,!=4.24.0,<8' 'rich>=12' "
    "'synchronicity~=0.12.7' toml types-certifi types-toml watchfiles 'typing_extensions~=4.6'"
)

app = modal.App("halo-dop-sample-vllm")

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])  # the image's entrypoint is `vllm serve`
    # Modal finds the image's interpreter as `python` (the vLLM image ships `python3` only) and imports its client from
    # packages the image must hold. They go to a side directory on a .pth line, which sys.path reads after
    # site-packages, so the pins vLLM installed keep winning.
    .run_commands(
        "command -v python || ln -s $(command -v python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir --target {MODAL_DEPS_DIR} {MODAL_CLIENT_REQUIREMENTS}",
        f"echo {MODAL_DEPS_DIR} > /usr/local/lib/python3.12/dist-packages/zz_modal_client.pth",
        "python3 -c 'import grpclib, synchronicity, cbor2, aiohttp'",
    )
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_CACHE_ROOT": "/mnt/halo/vllm_cache"})
    .add_local_python_source(
        "docs_over_priors.modal.checkpoints",
        "docs_over_priors.modal.gpu_memory",
        "docs_over_priors.sampling_adapter",
    )
)

with image.imports():
    import vllm
    from huggingface_hub import snapshot_download
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config.lora import MaxLoRARanks
    from vllm.engine.arg_utils import EngineArgs
    from vllm.lora.request import LoRARequest

volume = modal.Volume.from_name("halo-dop-sampling", create_if_missing=True, version=2)
checkpoint_volume = modal.Volume.from_name("halo-dop-smoke", version=2).with_mount_options(read_only=True)


def engine_kwargs(max_model_len: int, seed: int) -> dict:
    return {
        "model": str(MODEL_DIR),
        "tokenizer_mode": "mistral",
        "config_format": "mistral",
        "load_format": "mistral",
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.9,
        "limit_mm_per_prompt": {"image": 0},  # text only: skips the vision tower's profiling pass
        "seed": seed,
    }


def read_prompts(path: Path, limit: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[:limit] if limit > 0 else rows
    if not rows:
        raise ValueError(f"{path.name}: no sampling prompts")
    for row in rows:
        messages = row["prompt"]
        if not isinstance(row["id"], str) or not messages or messages[0]["role"] != "system":
            raise ValueError(f"row {row.get('id')!r} must carry an explicit system message as its first message")
    return rows


def encode_prompt(messages: list[dict]):
    tokenizer = MistralTokenizer.from_file(str(MODEL_DIR / "tekken.json"))
    return tokenizer.encode_chat_completion(ChatCompletionRequest.from_openai(messages))


def check_system_rendering(rendered: str, system_text: str) -> dict:
    return {
        "contains_explicit_system_text": system_text in rendered,
        "default_prompt_markers_found": [m for m in UNWANTED_DEFAULT_PROMPT_MARKERS if m in rendered],
    }


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=4, memory=16384, timeout=900)
def probe() -> dict:
    """Versions, and the model class vLLM resolves for the Mistral-format files, without a GPU."""
    volume.reload()
    result = {"vllm": vllm.__version__, "python": sys.version.split()[0], "model_present": MODEL_DIR.exists()}
    if not MODEL_DIR.exists():
        return result
    try:
        config = EngineArgs(**engine_kwargs(4096, 0)).create_model_config()
        result["architectures"] = list(config.architectures)
        result["max_model_len"] = config.max_model_len
    except Exception as error:  # noqa: BLE001 - the message is the result
        result["config_error"] = f"{type(error).__name__}: {error}"
    return result


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=4, memory=16384, timeout=1800)
def download() -> dict:
    started = time.monotonic()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(MODEL_ID, allow_patterns=list(MODEL_FILES), local_dir=str(MODEL_DIR))
    volume.commit()
    return {
        "seconds": round(time.monotonic() - started, 1),
        "files": {path.name: path.stat().st_size for path in sorted(MODEL_DIR.iterdir()) if path.is_file()},
    }


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=2, memory=8192, timeout=600)
def render() -> dict:
    """Render one prompt the way mistral_common does and check no default system prompt sneaks in."""
    volume.reload()
    system_text = "You are a careful Python programmer."
    messages = [{"role": "system", "content": system_text}, {"role": "user", "content": "Say hi."}]
    rendered = encode_prompt(messages).text
    return {"rendered": rendered, **check_system_rendering(rendered, system_text)}


@app.function(image=image, gpu="H100", volumes={VOLUME_MOUNT: volume}, timeout=30 * 60)
def sample(
    input_name: str,
    output_name: str,
    submitted_at: float,
    num_prompts: int = 0,
    num_samples: int = 4,
    temperature: float = 0.7,
    max_tokens: int = 700,
    max_model_len: int = 4096,
    chunk_size: int = 512,
    seed: int = 0,
    adapter_run: str = "",
) -> dict:
    entered = time.monotonic()
    # Container boot plus Volume mount; the client's and the container's wall clocks differ a little.
    queue_seconds = time.time() - submitted_at
    volume.reload()
    rows = read_prompts(INPUT_DIR / input_name, num_prompts)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    adapter_dir = None
    options = {}
    chat_options = {}
    if adapter_run:
        validate_output_name(adapter_run)
        adapter_dir = require_latest_adapter(Path(CHECKPOINT_MOUNT) / "checkpoints" / adapter_run)
        rank, revision = load_sampling_adapter(adapter_dir, MODEL_ID, get_args(MaxLoRARanks))
        # A download here would run on the GPU clock; the Volume copy must already be the pinned revision.
        if revision:
            verify_model_revision(MODEL_DIR, MODEL_FILES, revision)
        options.update(enable_lora=True, max_lora_rank=rank)
        chat_options["lora_request"] = LoRARequest("sampling-adapter", 1, str(adapter_dir))

    with measure_gpu_memory(GPU_POLL_SECONDS) as (peaks, errors):
        started = time.monotonic()
        llm = LLM(**engine_kwargs(max_model_len, seed), **options)
        init_seconds = time.monotonic() - started

        params = SamplingParams(n=num_samples, temperature=temperature, top_p=1.0, max_tokens=max_tokens, seed=seed)
        finish_reasons: Counter = Counter()
        prompt_tokens = completion_tokens = 0
        first_prompt_check: dict = {}
        started = time.monotonic()
        with (OUTPUT_DIR / output_name).open("w", encoding="utf-8") as sink:
            for start in range(0, len(rows), chunk_size):
                chunk = rows[start : start + chunk_size]
                outputs = llm.chat([row["prompt"] for row in chunk], params, use_tqdm=False, **chat_options)
                if not first_prompt_check:
                    head = chunk[0]["prompt"]
                    expected = encode_prompt(head)
                    first_prompt_check = {
                        **check_system_rendering(expected.text, head[0]["content"]),
                        "engine_prompt_tokens": len(outputs[0].prompt_token_ids),
                        "mistral_common_prompt_tokens": len(expected.tokens),
                        "engine_matches_mistral_common": list(outputs[0].prompt_token_ids) == list(expected.tokens),
                    }
                for row, output in zip(chunk, outputs, strict=True):
                    if len(output.outputs) != num_samples:
                        raise RuntimeError(
                            f"vLLM returned {len(output.outputs)} of {num_samples} samples for {row['id']}"
                        )
                    prompt_tokens += len(output.prompt_token_ids)
                    for completion in output.outputs:
                        completion_tokens += len(completion.token_ids)
                        finish_reasons[completion.finish_reason] += 1
                    record = {
                        "id": row["id"],
                        "completions": [c.text for c in output.outputs],
                        "finish_reasons": [c.finish_reason for c in output.outputs],
                    }
                    sink.write(json.dumps(record) + "\n")
        generate_seconds = time.monotonic() - started

    report = {
        "prompts": len(rows),
        "samples_per_prompt": num_samples,
        "completions": len(rows) * num_samples,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "mean_completion_tokens": round(completion_tokens / (len(rows) * num_samples), 1),
        "finish_reasons": dict(finish_reasons),
        "queue_to_function_entry_seconds": round(queue_seconds, 1),
        "llm_init_seconds": round(init_seconds, 1),
        "generate_seconds": round(generate_seconds, 1),
        "completion_tokens_per_second": round(completion_tokens / generate_seconds, 1),
        "function_total_seconds": round(time.monotonic() - entered, 1),
        "nvidia_smi_peak_mib": max(peaks) if peaks else None,
        "memory_sampling_errors": errors,
        "first_prompt_check": first_prompt_check,
        "output": str(OUTPUT_DIR / output_name),
    }
    if adapter_dir is not None:
        report["adapter_checkpoint"] = f"{adapter_run}/{adapter_dir.name}"
    (OUTPUT_DIR / f"{output_name}.report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    volume.commit()
    return report


STAGES = {
    "probe": lambda args: probe.remote(),
    "download": lambda args: download.remote(),
    "render": lambda args: render.remote(),
}


@app.local_entrypoint()
def main(
    stage: str,
    input_path: str = "",
    output_name: str = "samples.jsonl",
    num_prompts: int = 0,
    num_samples: int = 4,
    temperature: float = 0.7,
    max_tokens: int = 700,
    max_model_len: int = 4096,
    chunk_size: int = 512,
    seed: int = 0,
    adapter_run: str = "",
) -> None:
    if stage in STAGES:
        result = STAGES[stage]({})
    elif stage == "sample":
        if adapter_run:
            validate_output_name(adapter_run)
        local_input = Path(input_path)
        if not local_input.is_file():
            raise SystemExit("--input-path must point at a JSONL prompt file")
        with volume.batch_upload(force=True) as batch:
            batch.put_file(str(local_input), f"inputs/{local_input.name}")
        sampler = sample
        if adapter_run:
            sampler = sample.with_options(volumes={VOLUME_MOUNT: volume, CHECKPOINT_MOUNT: checkpoint_volume})
        result = sampler.remote(
            input_name=local_input.name,
            output_name=output_name,
            submitted_at=time.time(),
            num_prompts=num_prompts,
            num_samples=num_samples,
            temperature=temperature,
            max_tokens=max_tokens,
            max_model_len=max_model_len,
            chunk_size=chunk_size,
            seed=seed,
            adapter_run=adapter_run,
        )
    else:
        raise SystemExit(f"stage must be one of {sorted([*STAGES, 'sample'])}")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
