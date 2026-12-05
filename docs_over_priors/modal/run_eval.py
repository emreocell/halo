"""Modal wrapper that runs the single-command evaluation on Halo's public training image.

The container starts from `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and adds the LibEvolutionEval parser and
this repository's `docs_over_priors` package. The evaluation itself is `python -m docs_over_priors.eval.run_eval`,
started exactly as a judge would start it; this file only provisions the container, samples GPU memory and returns the
result. The model comes from the public Hub, or from the merged SFT smoke model on the Volume.

    modal run docs_over_priors/modal/run_eval.py --stage probe                       # CPU: sandbox, chat template, versions
    modal run docs_over_priors/modal/run_eval.py --stage download                    # CPU: model files into the Volume cache
    modal run docs_over_priors/modal/run_eval.py --stage cua-references --cua-n 40   # CPU: CodeUpdateArena reference check
    modal run docs_over_priors/modal/run_eval.py --stage eval --n 16 --seeds "0"     # 1x H100
    modal run docs_over_priors/modal/run_eval.py --stage eval --model smoke-sft --out result.json
    modal run docs_over_priors/modal/run_eval.py --stage eval --presentation mixed --out result.json
    modal run docs_over_priors/modal/run_eval.py --stage eval --pools all --out result.json
    modal run docs_over_priors/modal/run_eval.py --stage eval --external code_update_arena --completions-out base.jsonl
    modal run docs_over_priors/modal/run_eval.py --stage eval --external code_update_arena --cua-samples 5
    modal run docs_over_priors/modal/run_eval.py --stage eval --external code_update_arena,natural,general,humaneval
    modal run docs_over_priors/modal/run_eval.py --stage eval --external-only --external libevol --temperature 0
    modal run docs_over_priors/modal/run_eval.py --stage eval --external-only --external safety --safety-variants dop_guard
    modal run docs_over_priors/modal/run_eval.py --stage eval --external-only --external planted --planted-prompts p.jsonl
    modal volume get halo-dop-smoke eval_out/base.jsonl ./base.jsonl

`--model` takes `base`, `smoke-sft` or any Hub id or Volume path.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

from docs_over_priors.build.splits import STDLIB, resolve_pools
from docs_over_priors.eval import faithqa, gsm8k, libevol
from docs_over_priors.eval.code_update_arena import DEFAULT_ITEMS as DEFAULT_CUA_ITEMS
from docs_over_priors.eval.run_eval import DIAGNOSTIC_EXTERNALS, EXTERNAL_EVALS
from docs_over_priors.eval.settings import (
    ANSWER_INSTRUCTIONS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_ITEMS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEEDS,
    DEFAULT_TEMPERATURE,
    NO_INSTRUCTION,
)
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.pandas_surface import NUMPY_VERSION
from docs_over_priors.harness.pandas_surface import VERSION as PANDAS_VERSION
from docs_over_priors.hf_jobs.stages import ARTIFACT_URI, validate_artifact
from docs_over_priors.modal.gpu_memory import measure_gpu_memory

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
VOLUME_MOUNT = "/mnt/halo"  # a plain str: the client may run on Windows, where Path would mangle it
MODELS = {"base": MODEL_ID, "smoke-sft": f"{VOLUME_MOUNT}/merged/ministral3-8b-smoke-sft-lora"}
WORKSPACE = "/workspace"
GPU_POLL_SECONDS = 1.0
STDOUT_TAIL_CHARS = 6000
# The Mistral-format copy of the weights is not what transformers reads.
SKIPPED_MODEL_FILES = ["consolidated*.safetensors"]
PRESENTATIONS = ("module", "in_place", "mixed")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
VOLUME_ADAPTER_PREFIX = "vol://"
BOUNDED_TIMEOUT_SECONDS = 1200
OUTPUT_GRACE_SECONDS = 20

REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path(WORKSPACE)

app = modal.App("halo-dop-run-eval")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    # The scoring pair of numpy and pandas items, the same as `score_batch` installs; Halo's lock pins an older numpy.
    .pip_install(f"numpy=={NUMPY_VERSION}", f"pandas=={PANDAS_VERSION}")
    .pip_install(*libevol.PARSER_REQUIREMENTS)
    .env(
        {
            "PYTHONPATH": WORKSPACE,
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": f"{VOLUME_MOUNT}/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TMPDIR": f"{VOLUME_MOUNT}/tmp",
            CONTAINER_MARKER: "1",
        }
    )
    .add_local_dir(
        REPO_ROOT / "docs_over_priors",
        remote_path=f"{WORKSPACE}/docs_over_priors",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

with image.imports():
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    from docs_over_priors.build.generation import generate_dataset
    from docs_over_priors.eval.hf_generation import render_prompts

volume = modal.Volume.from_name("halo-dop-smoke", create_if_missing=True, version=2)


def resolve_model(name: str) -> str:
    return MODELS.get(name, name)


def external_arguments(external: str) -> list[str]:
    """One `--external` flag per benchmark of a comma- or space-separated list; an unknown name is refused."""
    names = list(dict.fromkeys(name for name in re.split(r"[,\s]+", external) if name))
    known = EXTERNAL_EVALS | DIAGNOSTIC_EXTERNALS
    unknown = [name for name in names if name not in known]
    if unknown:
        raise SystemExit(f"--external must name {', '.join(known)}, not {', '.join(unknown)}")
    return [argument for name in names for argument in ("--external", name)]


def run_module(module: str, arguments: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    environment = {name: value for name, value in os.environ.items() if name != "HF_TOKEN"}
    environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    command = [sys.executable, "-m", module, *arguments]
    try:
        return subprocess.run(
            command, cwd=WORKSPACE, env=environment, capture_output=True, text=True, check=False, timeout=timeout
        )
    except subprocess.TimeoutExpired as error:
        stdout = (error.stdout or b"").decode("utf-8", errors="replace")
        stderr = (error.stderr or b"").decode("utf-8", errors="replace")
        return subprocess.CompletedProcess(command, 124, stdout, f"{stderr}\nEval reached its time limit.")


def parse_adapter_uri(uri: str) -> tuple[str, str]:
    match = re.fullmatch(r"hf://datasets/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/(.*)", uri)
    if match is None or not uri.startswith(ARTIFACT_URI):
        raise ValueError("--adapter requires an hf://datasets/<owner>/<repo>/runs/.../outputs/adapter URI")
    repo_id = match[1]
    return repo_id, validate_artifact(uri, repo_id, "adapter")


def volume_adapter_path(uri: str) -> str | None:
    """The Volume-relative checkpoint directory of a `vol://<path>` adapter, None for any other URI."""
    if not uri.startswith(VOLUME_ADAPTER_PREFIX):
        return None
    path = uri.removeprefix(VOLUME_ADAPTER_PREFIX)
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)*", path):
        raise ValueError("--adapter vol://<path> wants a plain relative path under the Volume")
    return path


def fetch_adapter(uri: str, directory: Path) -> list[str]:
    volume_path = volume_adapter_path(uri)
    if volume_path is not None:
        adapter = Path(VOLUME_MOUNT) / volume_path
        if not all((adapter / filename).is_file() for filename in ADAPTER_FILES):
            raise FileNotFoundError(
                "The Volume checkpoint must contain adapter_config.json and adapter_model.safetensors"
            )
        return ["--adapter", str(adapter), "--adapter-label", uri]
    repo_id, path = parse_adapter_uri(uri)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("The Modal eval container needs HF_TOKEN to download a private adapter")
    snapshot_download(
        repo_id,
        repo_type="dataset",
        token=token,
        local_dir=directory,
        allow_patterns=[f"{path}/{filename}" for filename in ADAPTER_FILES],
    )
    adapter = directory / path
    if not all((adapter / filename).is_file() for filename in ADAPTER_FILES):
        raise FileNotFoundError(
            "The requested artifact must contain adapter_config.json and adapter_model.safetensors"
        )
    return ["--adapter", str(adapter), "--adapter-label", uri]


def count_regex_fix_changes(model: str, rendered: list[str]) -> int:
    """How many rendered prompts tokenize differently once the Hub tokenizer's regex fix is on."""
    plain = transformers.AutoTokenizer.from_pretrained(model)
    fixed = transformers.AutoTokenizer.from_pretrained(model, fix_mistral_regex=True)
    pairs = [(plain(text, add_special_tokens=False), fixed(text, add_special_tokens=False)) for text in rendered]
    return sum(first["input_ids"] != second["input_ids"] for first, second in pairs)


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=4, memory=16384, timeout=1800)
def probe(model: str) -> dict:
    """What the eval depends on, without a GPU: libraries, the sandbox on Linux, and the chat template's system prompt."""
    volume.reload()
    started = time.monotonic()
    rows, stats = generate_dataset("eval", 8, 0, 4, 3, True)
    item_seconds = time.monotonic() - started
    tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    rendered = render_prompts(tokenizer, [row["prompt"] for row in rows[:12]])
    without_system = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Say hi."}], tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer(rendered[0], add_special_tokens=False)["input_ids"]
    return {
        "regex_fix_changes_token_ids": {"prompts": len(rendered), "changed": count_regex_fix_changes(model, rendered)},
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "modules": {
            name: importlib.util.find_spec(name) is not None
            for name in ("numpy", "pandas", "sympy", "scipy", "pytest", "huggingface_hub", "accelerate")
        },
        "items_built": len(rows),
        "item_seconds": round(item_seconds, 1),
        "attempts": {family: family_stats.attempts for family, family_stats in stats.items()},
        "explicit_system_rendering": rendered[0][:300],
        "first_token_ids": ids[:8],
        "bos_token_id": tokenizer.bos_token_id,
        "default_prompt_without_system_message": without_system[:400],
    }


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=4, memory=16384, timeout=3600)
def download(model: str) -> dict:
    started = time.monotonic()
    path = snapshot_download(model, ignore_patterns=SKIPPED_MODEL_FILES)
    volume.commit()
    return {"path": path, "seconds": round(time.monotonic() - started, 1)}


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=8, memory=32768, timeout=3600)
def cua_references(count: int) -> dict:
    """Run the CodeUpdateArena reference solutions through the executor in this container."""
    started = time.monotonic()
    done = run_module("docs_over_priors.eval.code_update_arena", ["--cua-n", str(count), "--workers", "8"])
    return {
        "returncode": done.returncode,
        "seconds": round(time.monotonic() - started, 1),
        "stdout": done.stdout[-STDOUT_TAIL_CHARS:],
        "stderr": done.stderr[-STDOUT_TAIL_CHARS:],
    }


def _evaluate(model: str, arguments: list[str], submitted_at: float, adapter: str, timeout: int | None = None) -> dict:
    entered = time.monotonic()
    queue_seconds = time.time() - submitted_at
    volume.reload()
    with tempfile.TemporaryDirectory(prefix="dop-eval-") as directory:
        out_path = Path(directory) / "result.json"
        if adapter:
            arguments = [*arguments, *fetch_adapter(adapter, Path(directory))]
        remaining = None if timeout is None else max(1, timeout - OUTPUT_GRACE_SECONDS - (time.monotonic() - entered))
        with measure_gpu_memory(GPU_POLL_SECONDS) as (peaks, errors):
            started = time.monotonic()
            done = run_module(
                "docs_over_priors.eval.run_eval", ["--model", model, "--out", str(out_path), *arguments], remaining
            )
            wall_seconds = time.monotonic() - started
        result = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else None
    volume.commit()
    return {
        "returncode": done.returncode,
        "queue_to_function_entry_seconds": round(queue_seconds, 1),
        "run_eval_wall_seconds": round(wall_seconds, 1),
        "function_total_seconds": round(time.monotonic() - entered, 1),
        "nvidia_smi_peak_mib": max(peaks) if peaks else None,
        "memory_sampling_errors": errors,
        "stdout": done.stdout[-STDOUT_TAIL_CHARS:],
        "stderr_tail": done.stderr[-STDOUT_TAIL_CHARS:],
        "result": result,
    }


# Several CodeUpdateArena samples per item make the run several times longer.
@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={VOLUME_MOUNT: volume}, timeout=4 * 3600)
def evaluate(model: str, arguments: list[str], submitted_at: float, adapter: str = "") -> dict:
    return _evaluate(model, arguments, submitted_at, adapter)


@app.function(
    image=image,
    gpu="H100!",
    cpu=(8, 8),
    memory=(65536, 65536),
    volumes={VOLUME_MOUNT: volume},
    timeout=BOUNDED_TIMEOUT_SECONDS,
    startup_timeout=60,
    max_containers=1,
    scaledown_window=5,
    retries=0,
    single_use_containers=True,
)
def evaluate_bounded(model: str, arguments: list[str], submitted_at: float, adapter: str = "") -> dict:
    return _evaluate(model, arguments, submitted_at, adapter, BOUNDED_TIMEOUT_SECONDS)


@app.local_entrypoint()
def main(
    stage: str,
    model: str = "base",
    presentation: str = "module",
    pools: str = STDLIB,
    seeds: str = " ".join(map(str, DEFAULT_SEEDS)),
    n: int = DEFAULT_ITEMS,
    difficulty: int = 3,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    external: str = "",
    cua_n: int = DEFAULT_CUA_ITEMS,
    cua_samples: int = 1,
    out: str = "",
    completions_out: str = "",
    adapter: str = "",
    external_only: bool = False,
    gsm8k_n: int = gsm8k.DATASET.size,
    faithqa_n: int = faithqa.DEFAULT_ROWS,
    libevol_per_category: int = libevol.DEFAULT_PER_CATEGORY,
    libevol_max_new_tokens: int = libevol.DEFAULT_MAX_NEW_TOKENS,
    answer_instruction: str = NO_INSTRUCTION,
    bounded: bool = False,
    cua_prompt_style: str = "",
    cua_half: str = "",
    libevol_slice: str = "",
    libevol_extraction: str = "",
    cua_system_guard: str = "",
    cua_conditions: str = "",
    safety_variants: str = "",
    safety_sets: str = "",
    safety_skip: str = "",
    planted_prompts: str = "",
    planted_arms: str = "",
) -> None:
    """`out` is a local path (outside the repository) that receives the full result JSON of an eval stage.

    `external` lists the evaluation-only benchmarks to add, separated by commas or spaces."""
    target = resolve_model(model)
    if stage != "eval" and (adapter or external_only or bounded):
        raise SystemExit("--adapter, --external-only and --bounded require --stage eval")
    if presentation not in PRESENTATIONS:
        raise SystemExit(f"--presentation must be one of {', '.join(PRESENTATIONS)}")
    try:
        pools = resolve_pools(pools)
    except ValueError as error:
        raise SystemExit(f"--pools: {error}") from error
    if answer_instruction not in ANSWER_INSTRUCTIONS:
        raise SystemExit(f"--answer-instruction must be one of {', '.join(ANSWER_INSTRUCTIONS)}")
    if stage == "probe":
        result = probe.remote(target)
    elif stage == "download":
        result = download.remote(target)
    elif stage == "cua-references":
        result = cua_references.remote(cua_n)
    elif stage == "eval":
        arguments = [
            "--seeds",
            *seeds.split(),
            "--n",
            str(n),
            "--difficulty",
            str(difficulty),
            "--presentation",
            presentation,
            "--pools",
            pools,
            "--max-new-tokens",
            str(max_new_tokens),
            "--temperature",
            str(temperature),
            "--batch-size",
            str(batch_size),
            "--cua-n",
            str(cua_n),
            "--cua-samples",
            str(cua_samples),
        ]
        external_flags = external_arguments(external)
        arguments += external_flags
        if answer_instruction != NO_INSTRUCTION:
            arguments += ["--answer-instruction", answer_instruction]
        if cua_prompt_style:
            arguments += ["--cua-prompt-style", cua_prompt_style]
        if cua_half:
            arguments += ["--cua-half", cua_half]
        if cua_system_guard:
            arguments += ["--cua-system-guard", cua_system_guard]
        if cua_conditions:
            arguments += ["--cua-conditions", cua_conditions]
        if safety_variants:
            arguments += ["--safety-variants", *safety_variants.split()]
        if safety_sets:
            arguments += ["--safety-sets", *safety_sets.split()]
        if safety_skip:
            arguments += ["--safety-skip", *safety_skip.split()]
        if planted_prompts:
            if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", planted_prompts):
                raise ValueError("--planted-prompts requires a filename under inputs on the Volume")
            arguments += ["--planted-prompts", f"{VOLUME_MOUNT}/inputs/{planted_prompts}"]
        if planted_arms:
            arguments += ["--planted-arms", *planted_arms.split()]
        if faithqa_n != faithqa.DEFAULT_ROWS:
            arguments += ["--faithqa-n", str(faithqa_n)]
        if libevol.NAME in external_flags[1::2]:
            if libevol_per_category < 0 or libevol_max_new_tokens < 1:
                raise ValueError("--libevol-per-category must be non-negative and --libevol-max-new-tokens positive")
            arguments += [
                "--libevol-per-category",
                str(libevol_per_category),
                "--libevol-max-new-tokens",
                str(libevol_max_new_tokens),
                "--libevol-cache-dir",
                f"{VOLUME_MOUNT}/external/{libevol.NAME}/{libevol.REVISION}",
            ]
            if libevol_slice:
                arguments += ["--libevol-slice", libevol_slice]
            if libevol_extraction:
                arguments += ["--libevol-extraction", libevol_extraction]
        if external_only:
            if not external:
                raise ValueError("--external-only needs --external")
            arguments += ["--external-only"]
        if gsm8k_n != gsm8k.DATASET.size:
            if not 1 <= gsm8k_n <= gsm8k.DATASET.size:
                raise ValueError(f"--gsm8k-n must be between 1 and {gsm8k.DATASET.size}")
            arguments += ["--gsm8k-n", str(gsm8k_n)]
        if completions_out:
            if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", completions_out):
                raise ValueError("--completions-out requires a filename under eval_out")
            filename = completions_out.removesuffix(".jsonl") + ".jsonl"
            arguments += ["--completions-out", f"{VOLUME_MOUNT}/eval_out/{filename}"]
        runner = evaluate_bounded if bounded else evaluate
        if adapter and volume_adapter_path(adapter) is not None:
            result = runner.remote(target, arguments, time.time(), adapter)
        elif adapter:
            parse_adapter_uri(adapter)
            token = os.environ.get("HF_TOKEN")
            if not token:
                raise RuntimeError("The credential launcher must inject HF_TOKEN for private adapter eval")
            runner = runner.with_options(secrets=[modal.Secret.from_dict({"HF_TOKEN": token})])
            result = runner.remote(target, arguments, time.time(), adapter)
        else:
            result = runner.remote(target, arguments, time.time())
        if out and result["result"] is not None:
            Path(out).write_text(json.dumps(result["result"], indent=2) + "\n", encoding="utf-8")
        result = {key: value for key, value in result.items() if key != "result"}
    else:
        raise SystemExit("stage must be probe, download, cua-references or eval")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    if stage in ("eval", "cua-references") and result["returncode"]:
        raise SystemExit(result["returncode"])
