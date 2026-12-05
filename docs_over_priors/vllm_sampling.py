"""Ministral sampling settings and JSONL wire format shared by Modal and Brev."""

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MODEL_FILES = ("params.json", "consolidated.safetensors", "tekken.json", "SYSTEM_PROMPT.txt")
DEFAULT_MODEL_LENGTH = 4096
DEFAULT_CHUNK_SIZE = 512
DEFAULT_SAMPLES = 4


def engine_options(model: str, max_model_len: int, seed: int) -> dict:
    return {
        "model": model,
        "tokenizer_mode": "mistral",
        "config_format": "mistral",
        "load_format": "mistral",
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.9,
        "limit_mm_per_prompt": {"image": 0},
        "seed": seed,
    }


def decode_options(num_samples: int, temperature: float, max_tokens: int, seed: int) -> dict:
    return {"n": num_samples, "temperature": temperature, "top_p": 1.0, "max_tokens": max_tokens, "seed": seed}


def sample_record(item_id: str, outputs: list, num_samples: int) -> dict:
    if len(outputs) != num_samples:
        raise RuntimeError(f"vLLM returned {len(outputs)} of {num_samples} samples for {item_id}")
    return {
        "id": item_id,
        "completions": [completion.text for completion in outputs],
        "finish_reasons": [completion.finish_reason for completion in outputs],
    }
