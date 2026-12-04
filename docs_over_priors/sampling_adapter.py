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


def verify_model_revision(model_dir: Path, files: Sequence[str], revision: str) -> None:
    """Raise unless every model file in `model_dir` was downloaded from `revision`.

    Reads the commit hash `huggingface_hub` records for each file of a `local_dir` download.
    """
    metadata = model_dir / ".cache" / "huggingface" / "download"
    found = {}
    for name in files:
        path = metadata / f"{name}.metadata"
        found[name] = path.read_text(encoding="utf-8").split("\n", 1)[0].strip() if path.is_file() else None
    if any(commit != revision for commit in found.values()):
        raise ValueError(
            f"the adapter was trained on base revision {revision}, but {model_dir} holds {found}; "
            "download that revision into the volume on a CPU stage before sampling"
        )
