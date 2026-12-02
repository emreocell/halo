"""Render the `lib_api` module that implements the mutated behavior."""

import re
import textwrap
from dataclasses import dataclass

from docs_over_priors.catalog.mutation import ApiView
from docs_over_priors.pool import PoolFunction


@dataclass(frozen=True)
class ShimEntry:
    """One exposed function: the pool function behind it, its view and an optional wrapper body."""

    function: PoolFunction
    view: ApiView
    body: str | None = None


def render_shim(entries: list[ShimEntry], version: str) -> str:
    """Source of `lib_api` exposing every entry under its view's name and signature."""
    parts = [f'"""lib_api {version}."""', ""]
    for entry in entries:
        parts += [_private_original(entry.function), "", _wrapper(entry), ""]
    parts.append(f"__all__ = {sorted(entry.view.name for entry in entries)!r}")
    return "\n".join(parts) + "\n"


def _private_original(function: PoolFunction) -> str:
    source, replaced = re.subn(
        rf"^def {function.name}\(", f"def _original_{function.name}(", function.source.strip(), count=1, flags=re.M
    )
    if replaced != 1:
        raise ValueError(f"pool source of {function.name!r} must define a top-level function with that name")
    return source


def _wrapper(entry: ShimEntry) -> str:
    function, view = entry.function, entry.view
    body = entry.body
    if body is None:
        body = f"return _original_{function.name}({', '.join(param.name for param in function.params)})"
    return f"def {view.name}({view.signature()}):\n" + textwrap.indent(body, "    ") + "\n"
