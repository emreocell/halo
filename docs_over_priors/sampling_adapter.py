"""Validate the PEFT metadata needed to sample with vLLM."""

import json
from collections.abc import Sequence
from pathlib import Path


def load_sampling_adapter(adapter: Path, base_model: str, supported_ranks: Sequence[int]) -> tuple[int, str | None]:
    """Return the vLLM rank capacity and the adapter's optional base revision."""
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("base_model_name_or_path") != base_model:
        raise ValueError(f"The LoRA adapter must be trained on {base_model}")
    ranks = [config["r"], *(config.get("rank_pattern") or {}).values()]
    if any(type(rank) is not int or rank < 1 for rank in ranks):
        raise ValueError("LoRA ranks must be positive integers")
    required = max(32, *ranks)
    capacity = min((rank for rank in supported_ranks if rank >= required), default=None)
    if capacity is None:
        raise ValueError(f"vLLM does not support LoRA rank {required}")
    return capacity, config.get("revision")
