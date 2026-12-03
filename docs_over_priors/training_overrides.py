"""Scalar `--KEY=VALUE` overrides on top of a pinned Halo recipe, validated before they reach any command line."""

import re
from collections.abc import Iterable

KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
# Digits, letters and `._+-` cover numbers (`3e-6`, `-1`), booleans and enum names, and nothing a shell reads.
VALUE_PATTERN = re.compile(r"[A-Za-z0-9_.+-]{1,64}")
# Keys the launchers own: the run's data and output location, its upload switches, its model and its step cap.
RESERVED_KEYS = frozenset({"model_name_or_path", "dataset", "output_dir", "push_to_hub", "report_to", "max_steps"})


def validate_override(text: str) -> str:
    """Return `KEY=VALUE` unchanged when KEY is an identifier outside RESERVED_KEYS and VALUE is one scalar token."""
    key, separator, value = text.partition("=")
    if not separator or not KEY_PATTERN.fullmatch(key) or not VALUE_PATTERN.fullmatch(value):
        raise ValueError(f"override {text!r} must be KEY=VALUE: an identifier and one scalar token of [A-Za-z0-9_.+-]")
    if key in RESERVED_KEYS:
        raise ValueError(f"override key {key!r} is set by the launcher; reserved keys: {sorted(RESERVED_KEYS)}")
    return text


def split_override(text: str) -> tuple[str, str]:
    """Return the (key, value) of a validated override."""
    key, _, value = validate_override(text).partition("=")
    return key, value


def validate_overrides(texts: Iterable[str]) -> tuple[str, ...]:
    """Validate each override and return them sorted, so equal sets compare equal; a repeated key raises."""
    overrides = tuple(sorted(validate_override(text) for text in texts))
    keys = [split_override(text)[0] for text in overrides]
    if len(set(keys)) != len(keys):
        raise ValueError(f"override keys must be distinct, got {keys}")
    return overrides


def split_override_list(text: str) -> tuple[str, ...]:
    """Split a comma-separated `KEY=VALUE,KEY=VALUE` string (the form a Modal entry point takes); empty means none."""
    return validate_overrides(text.split(",")) if text else ()


def build_override_flags(overrides: Iterable[str]) -> list[str]:
    """Return the Halo command-line flags (`--KEY=VALUE`) for validated overrides."""
    return [f"--{validate_override(text)}" for text in overrides]
