"""Generate training completions on the Mistral-format vLLM image."""

import argparse
import json
from pathlib import Path
from typing import get_args

from huggingface_hub import hf_hub_download, snapshot_download
from vllm import LLM, SamplingParams
from vllm.config.lora import MaxLoRARanks
from vllm.lora.request import LoRARequest

from docs_over_priors.data_pipeline.records import read_jsonl, require_record_id
from docs_over_priors.hf_jobs.stages import BASE_MODEL

MODEL_FILES = ("params.json", "consolidated.safetensors", "tekken.json", "SYSTEM_PROMPT.txt")
MIN_LORA_RANK_CAPACITY = 32


def load_prompts(path: Path, limit: int) -> list[dict]:
    rows = read_jsonl(path)
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"{path}: no sampling prompts")
    seen = set()
    for row in rows:
        item_id = require_record_id(row, path)
        messages = row.get("prompt")
        if (
            not isinstance(messages, list)
            or not messages
            or not all(
                isinstance(message, dict)
                and isinstance(message.get("role"), str)
                and isinstance(message.get("content"), str)
                for message in messages
            )
            or messages[0]["role"] != "system"
            or not messages[0]["content"]
        ):
            raise ValueError(f"{path}: item {item_id!r} needs chat messages with an explicit system message first")
        if item_id in seen:
            raise ValueError(f"{path}: duplicate prompt for {item_id!r}")
        seen.add(item_id)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--model", type=Path, help="Local directory of a merged Ministral checkpoint")
    checkpoint.add_argument("--adapter", type=Path, help="Local directory of a Halo LoRA adapter")
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    rows = load_prompts(args.source, args.num_prompts)
    engine_options = {}
    download_options = {}
    chat_options = {}
    if args.adapter is not None:
        config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
        if config.get("base_model_name_or_path") != BASE_MODEL:
            raise ValueError(f"The LoRA adapter must be trained on {BASE_MODEL}")
        ranks = [config["r"], *(config.get("rank_pattern") or {}).values()]
        if any(type(rank) is not int or rank < 1 for rank in ranks):
            raise ValueError("LoRA ranks must be positive integers")
        required_rank = max(MIN_LORA_RANK_CAPACITY, *ranks)
        max_rank = next((rank for rank in get_args(MaxLoRARanks) if rank >= required_rank), None)
        if max_rank is None:
            raise ValueError(f"vLLM does not support LoRA rank {required_rank}")
        engine_options.update(enable_lora=True, max_lora_rank=max_rank)
        if revision := config.get("revision"):
            download_options["revision"] = revision
        chat_options["lora_request"] = LoRARequest("sampling-adapter", 1, str(args.adapter))
    if args.model is None:
        model = snapshot_download(BASE_MODEL, allow_patterns=list(MODEL_FILES), token=False, **download_options)
        model_format = "mistral"
    else:
        model = str(args.model)
        model_format = "hf"
        # Transformers exports can omit the original Tekken file. The LoRA recipe keeps the base vocabulary.
        if not (args.model / "tekken.json").is_file():
            hf_hub_download(BASE_MODEL, "tekken.json", local_dir=args.model, token=False)
    engine = LLM(
        model=model,
        tokenizer_mode="mistral",
        config_format=model_format,
        load_format=model_format,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 0},
        seed=args.seed,
        **engine_options,
    )
    parameters = SamplingParams(
        n=args.num_samples, temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed
    )
    with args.destination.open("w", encoding="utf-8") as output:
        for start in range(0, len(rows), args.chunk_size):
            chunk = rows[start : start + args.chunk_size]
            generated = engine.chat([row["prompt"] for row in chunk], parameters, use_tqdm=False, **chat_options)
            for row, result in zip(chunk, generated, strict=True):
                completions = [sample.text for sample in result.outputs]
                if len(completions) != args.num_samples:
                    raise RuntimeError(
                        f"vLLM returned {len(completions)} of {args.num_samples} samples for {row['id']}"
                    )
                output.write(json.dumps({"id": row["id"], "completions": completions}) + "\n")


if __name__ == "__main__":
    main()
