"""Resolve a complete Halo LoRA checkpoint on a Modal Volume."""

import re
from pathlib import Path


def validate_output_name(output_name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", output_name):
        raise ValueError(
            "output_name must be 1-96 letters, digits, dots, underscores or hyphens; start with a letter/digit"
        )


def require_latest_adapter(output_dir: Path) -> Path:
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
