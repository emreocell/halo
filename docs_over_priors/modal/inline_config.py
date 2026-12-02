"""Conversion from ordered recipe values to WhiteHalo's inline configuration."""

from pathlib import Path

from whitehalo import ConfigEntry, ConfigTable, InlineConfig


def _build_config_entries(values: dict) -> tuple[ConfigEntry, ...]:
    entries = []
    for key, value in values.items():
        if isinstance(value, dict):
            value = ConfigTable(entries=_build_config_entries(value))
        entries.append(ConfigEntry(key=key, value=value))
    return tuple(entries)


def build_inline_config(values: dict) -> InlineConfig:
    reserved = ("model_name_or_path", "output_dir", "dataset")
    return InlineConfig(
        model_name_or_path=values["model_name_or_path"],
        output_dir=Path(values["output_dir"]),
        dataset=tuple(values["dataset"]),
        extra=_build_config_entries({key: value for key, value in values.items() if key not in reserved}),
    )
