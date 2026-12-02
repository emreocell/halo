"""Generate training completions on the Mistral-format vLLM image."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams

from docs_over_priors.data_pipeline.records import read_jsonl
from docs_over_priors.hf_jobs.stages import BASE_MODEL

MODEL_FILES = ("params.json", "consolidated.safetensors", "tekken.json", "SYSTEM_PROMPT.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.source)
    if args.num_prompts:
        rows = rows[: args.num_prompts]
    if not rows or any(
        not isinstance(row["id"], str) or not row["prompt"] or row["prompt"][0]["role"] != "system" for row in rows
    ):
        raise ValueError("Sampling needs JSONL rows with an ID and an explicit system message")
    model = snapshot_download(BASE_MODEL, allow_patterns=list(MODEL_FILES), token=False)
    engine = LLM(
        model=model,
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 0},
        seed=args.seed,
    )
    parameters = SamplingParams(
        n=args.num_samples, temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed
    )
    with args.destination.open("w", encoding="utf-8") as output:
        for start in range(0, len(rows), args.chunk_size):
            chunk = rows[start : start + args.chunk_size]
            generated = engine.chat([row["prompt"] for row in chunk], parameters, use_tqdm=False)
            for row, result in zip(chunk, generated, strict=True):
                output.write(
                    json.dumps({"id": row["id"], "completions": [sample.text for sample in result.outputs]}) + "\n"
                )


if __name__ == "__main__":
    main()
