"""Operator secrets: read in memory from the environment or an env file, forwarded by name, masked in output."""

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

# The only variable forwarded into the containers; an env file may hold others, which are ignored.
FORWARDED_ENV = ("HF_TOKEN",)
ENV_LINE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*")
MASK = "***"


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines of `path` (blank lines and `#` comments skipped, one pair of matching quotes removed)."""
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = ENV_LINE.fullmatch(line)
        if not match or line.lstrip().startswith("#"):
            continue
        key, value = match.groups()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key] = value
    return values


def resolve_secrets(environ: Mapping[str, str], env_file: Path | None) -> dict[str, str]:
    """The forwarded secrets that are set and non-empty; the process environment wins over the env file."""
    values = read_env_file(env_file) if env_file is not None else {}
    values.update({name: environ[name] for name in FORWARDED_ENV if name in environ})
    return {name: values[name] for name in FORWARDED_ENV if values.get(name)}


def mask_secrets(text: str, secrets: Iterable[str]) -> str:
    """`text` with every secret value replaced, so a container that echoes one still leaves it out of logs."""
    for value in secrets:
        text = text.replace(value, MASK)
    return text
