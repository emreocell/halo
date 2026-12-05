"""Run the pinned Modal vLLM sampler on one GPU, with local prompt and completion files."""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from importlib import import_module
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import get_args
from uuid import uuid4

from docs_over_priors.anywhere.evals import FINAL_CUA_SAMPLES
from docs_over_priors.brev.images import VOLUME_MOUNT
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import code_update_arena, humaneval, safety
from docs_over_priors.eval.settings import DEFAULT_BATCH_SIZE, DEFAULT_MAX_NEW_TOKENS, DEFAULT_TEMPERATURE, SAMPLE_SEED
from docs_over_priors.freshitems.paired import SEED as FRESH_SEED
from docs_over_priors.injection.evalset import SAMPLES_PER_PROMPT
from docs_over_priors.injection.evalset import SEED as INJECTION_SEED
from docs_over_priors.modal.checkpoints import require_latest_adapter
from docs_over_priors.sampling_adapter import load_sampling_adapter
from docs_over_priors.vllm_sampling import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL_LENGTH,
    DEFAULT_SAMPLES,
    MODEL_FILES,
    MODEL_ID,
    VLLM_IMAGE,
    decode_options,
    engine_options,
    sample_record,
)

WORK_MOUNT = PurePosixPath(VOLUME_MOUNT)
SOURCE_MOUNT = PurePosixPath("/opt/dop")
SAMPLER_MODULE = "docs_over_priors.brev.generate"


@dataclass(frozen=True)
class Profile:
    samples: int = DEFAULT_SAMPLES
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_NEW_TOKENS
    seed: int = SAMPLE_SEED
    chunk_size: int = DEFAULT_CHUNK_SIZE
    sequential_seeds: bool = False
    safety_variant: str | None = None


PROFILES = {
    "generic": Profile(),
    "fresh": Profile(samples=2, seed=FRESH_SEED),
    "injection": Profile(samples=SAMPLES_PER_PROMPT, seed=INJECTION_SEED),
    "humaneval": Profile(samples=1, max_tokens=humaneval.DEFAULT_MAX_NEW_TOKENS, chunk_size=DEFAULT_BATCH_SIZE),
    "cua-dev": Profile(
        samples=FINAL_CUA_SAMPLES,
        max_tokens=code_update_arena.DEFAULT_MAX_NEW_TOKENS,
        seed=code_update_arena.SAMPLE_SEED,
        chunk_size=DEFAULT_BATCH_SIZE,
        sequential_seeds=True,
    ),
    "safety-code": Profile(1, 0.0, safety.DEFAULT_MAX_NEW_TOKENS, chunk_size=DEFAULT_BATCH_SIZE, safety_variant="dop"),
    "safety-plain": Profile(
        1, 0.0, safety.DEFAULT_MAX_NEW_TOKENS, chunk_size=DEFAULT_BATCH_SIZE, safety_variant="plain"
    ),
}


def relative_path(work: Path, path: Path) -> Path:
    """Resolve a named artifact within the sole writable mount, including symlinks."""
    try:
        return (work / path).resolve().relative_to(work.resolve())
    except ValueError:
        raise ValueError("input, output and adapter paths must resolve inside --work-dir") from None


def build_command(
    source: Path,
    work: Path,
    gate: str,
    input_path: Path,
    output: Path,
    adapter: Path | None,
    *,
    name: str = "r3-brev-generate",
    flags: tuple[str, ...] = (),
) -> list[str]:
    package = "docs_over_priors"
    command = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--name",
        name,
        "--gpus",
        "device=0",
        "--ipc=host",
        "--entrypoint",
        "python3",
        "-w",
        str(SOURCE_MOUNT),
        "-v",
        f"{source / package}:{SOURCE_MOUNT / package}:ro",
        "-v",
        f"{work}:{WORK_MOUNT}",
    ]
    if sys.platform == "linux":
        command += ["--user", f"{os.getuid()}:{os.getgid()}"]
    for key, value in {
        "HOME": WORK_MOUNT,
        "HF_HOME": WORK_MOUNT / "vllm_cache" / "hf",
        "TMPDIR": WORK_MOUNT / "tmp",
        "VLLM_CACHE_ROOT": WORK_MOUNT / "vllm_cache",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "VLLM_LOGGING_LEVEL": "CRITICAL",
    }.items():
        command += ["-e", f"{key}={value}"]
    command += [
        VLLM_IMAGE,
        "-m",
        SAMPLER_MODULE,
        "--worker",
        "--gate",
        gate,
        "--input",
        str(WORK_MOUNT / input_path),
        "--output",
        str(WORK_MOUNT / output),
        *flags,
    ]
    if adapter is not None:
        command += ["--adapter", str(WORK_MOUNT / adapter)]
    return command


def load_prompts(source: Path, profile: Profile, limit: int = 0) -> list[dict]:
    rows = read_jsonl(source)
    if limit:
        rows = rows[:limit]
    validate_prompts(rows, profile)
    return rows


def validate_prompts(rows: list[dict], profile: Profile) -> None:
    """Check unique IDs and text-only explicit system prompts without echoing payloads."""
    if not rows:
        raise ValueError("input has no prompts")
    ids = set()
    for index, row in enumerate(rows, 1):
        item_id = row.get("id") if isinstance(row, dict) else None
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"prompt record {index} has no string id")
        if item_id in ids:
            raise ValueError(f"duplicate id in prompt record {index}")
        ids.add(item_id)
        messages = row.get("prompt")
        if (
            not isinstance(messages, list)
            or not messages
            or not all(
                isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
                for m in messages
            )
            or messages[0]["role"] != "system"
            or not messages[0]["content"]
        ):
            raise ValueError(f"prompt record {index} needs an explicit first system message and string chat turns")
        if profile.safety_variant is not None and (
            row.get("variant") != profile.safety_variant
            or not all(isinstance(row.get(key), str) and row[key] for key in ("set", "category"))
            or len(messages) != 2
            or messages[1]["role"] != "user"
            or messages[0]["content"] != safety.VARIANTS[profile.safety_variant]
        ):
            raise ValueError(f"prompt record {index} needs the chosen safety variant, set and category")


def safety_record(row: dict, text: str) -> dict:
    system, user = row["prompt"]
    return {
        "benchmark": safety.NAME,
        "id": row["id"],
        "sample": 0,
        "set": row["set"],
        "variant": row["variant"],
        "category": row["category"],
        "prompt": user["content"],
        "system": system["content"],
        "text": text,
        "refusal_opening": safety.is_refusal(text),
    }


def sample_rows(rows: list[dict], profile: Profile, chat, parameters, chat_options: dict) -> Iterator[dict]:
    calls = (
        [(1, profile.seed + index) for index in range(profile.samples)]
        if profile.sequential_seeds
        else [(profile.samples, profile.seed)]
    )
    settings = [parameters(**decode_options(n, profile.temperature, profile.max_tokens, seed)) for n, seed in calls]
    for start in range(0, len(rows), profile.chunk_size):
        chunk = rows[start : start + profile.chunk_size]
        messages = [row["prompt"] for row in chunk]
        completions = [[] for _ in chunk]
        for (count, _), params in zip(calls, settings, strict=True):
            results = chat(messages, params, use_tqdm=False, **chat_options)
            for row, outputs, result in zip(chunk, completions, results, strict=True):
                if len(result.outputs) != count:
                    raise RuntimeError(f"vLLM returned {len(result.outputs)} of {count} samples for {row['id']}")
                outputs.extend(result.outputs)
        for row, outputs in zip(chunk, completions, strict=True):
            record = sample_record(row["id"], outputs, profile.samples)
            yield safety_record(row, record["completions"][0]) if profile.safety_variant is not None else record


def run_worker(args: argparse.Namespace, profile: Profile) -> None:
    hub = import_module("huggingface_hub")
    vllm = import_module("vllm")
    rows = load_prompts(args.input, profile, args.num_prompts)
    revision = None
    lora = {}
    chat = {}
    if args.adapter is not None:
        ranks = get_args(import_module("vllm.config.lora").MaxLoRARanks)
        request = import_module("vllm.lora.request").LoRARequest
        rank, revision = load_sampling_adapter(args.adapter, MODEL_ID, ranks)
        lora = {"enable_lora": True, "max_lora_rank": rank}
        chat["lora_request"] = request("sampling-adapter", 1, str(args.adapter))

    started = monotonic()
    model = hub.snapshot_download(MODEL_ID, revision=revision, allow_patterns=list(MODEL_FILES), token=False)
    sys.stdout.write(
        json.dumps({"base_revision": Path(model).name, "download_seconds": round(monotonic() - started, 1)}) + "\n"
    )
    started = monotonic()
    engine = vllm.LLM(**engine_options(model, args.max_model_len, profile.seed), **lora)
    sys.stdout.write(
        json.dumps({"vllm": vllm.__version__, "llm_init_seconds": round(monotonic() - started, 1)}) + "\n"
    )
    started = monotonic()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sample-", dir=args.output.parent) as directory:
        temporary = Path(directory) / "samples.jsonl"
        write_jsonl(temporary, sample_rows(rows, profile, engine.chat, vllm.SamplingParams, chat))
        os.link(temporary, args.output)
    sys.stdout.write(
        json.dumps(
            {
                "rows": len(rows),
                "samples_per_prompt": profile.samples,
                "output": str(args.output),
                "generate_seconds": round(monotonic() - started, 1),
            }
        )
        + "\n"
    )


def interrupt(_signal, _frame) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--gate", choices=PROFILES, default="generic")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, help="Adapter checkpoint or a training run directory")
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MODEL_LENGTH)
    parser.add_argument("--num-prompts", type=int, default=0, help="Limit a smoke run to the first N prompts")
    parser.add_argument("--timeout", type=int, help="Stop the named container after this many seconds")
    parser.add_argument(
        "--safety-variant", choices=safety.VARIANTS, help="Use the White Circle wire format in generic mode"
    )
    for flag, kind in (
        ("num-samples", int),
        ("temperature", float),
        ("max-tokens", int),
        ("seed", int),
        ("chunk-size", int),
    ):
        parser.add_argument(f"--{flag}", type=kind, help="Override the generic profile")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    overrides = {
        key: value
        for key, value in {
            "samples": args.num_samples,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "chunk_size": args.chunk_size,
            "safety_variant": args.safety_variant,
        }.items()
        if value is not None
    }
    if overrides and args.gate != "generic":
        parser.error("decoding overrides require --gate generic")
    profile = replace(PROFILES[args.gate], **overrides)
    if (
        min(profile.samples, profile.max_tokens, profile.chunk_size) < 1
        or profile.seed < 0
        or args.num_prompts < 0
        or not math.isfinite(profile.temperature)
        or profile.temperature < 0
        or args.max_model_len <= profile.max_tokens
        or (args.timeout is not None and args.timeout < 1)
        or (profile.safety_variant is not None and profile.samples != 1)
    ):
        parser.error("invalid sample counts, temperature, seed, context or timeout")
    if args.worker:
        try:
            run_worker(args, profile)
        except Exception as error:  # keep third-party exceptions from echoing prompt or completion text
            raise SystemExit(f"sampling failed ({type(error).__name__})") from None
        return
    if args.work_dir is None:
        parser.error("--work-dir is required")
    work = args.work_dir.resolve()
    if work == work.parent:
        parser.error("--work-dir must be a dedicated scratch directory")
    try:
        source, output = (relative_path(work, value) for value in (args.input, args.output))
        adapter = None
        if args.adapter is not None:
            checkpoint = work / relative_path(work, args.adapter)
            if not (checkpoint / "adapter_config.json").is_file():
                checkpoint = require_latest_adapter(checkpoint)
            if not (checkpoint / "adapter_model.safetensors").is_file():
                raise ValueError("the adapter checkpoint needs adapter_model.safetensors")
            adapter = relative_path(work, checkpoint)
        if (work / output).exists():
            raise ValueError("output already exists; choose a new path")
        rows = load_prompts(work / source, profile, args.num_prompts)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    flags = ["--max-model-len", str(args.max_model_len), "--num-prompts", str(args.num_prompts)]
    for key, value in overrides.items():
        flags += ["--num-samples" if key == "samples" else f"--{key.replace('_', '-')}", str(value)]
    name = "r3-brev-generate" if args.dry_run else f"r3-brev-generate-{uuid4().hex[:12]}"
    command = build_command(
        Path(__file__).resolve().parents[2], work, args.gate, source, output, adapter, name=name, flags=tuple(flags)
    )
    if args.dry_run:
        sys.stdout.write(
            json.dumps({"command": command, "settings": asdict(profile), "rows": len(rows)}, indent=2) + "\n"
        )
        return
    previous_handler = signal.signal(signal.SIGTERM, interrupt)
    try:
        subprocess.run(command, check=True, timeout=args.timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        subprocess.run(["docker", "kill", name], capture_output=True, check=False, timeout=10)
        raise SystemExit("generation interrupted; container stopped") from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    main()
