"""Render the shim that implements the mutated behavior: the `lib_api` module, or a patch of the real stdlib."""

import importlib
import re
import textwrap
from dataclasses import dataclass

from docs_over_priors.catalog.in_place import IN_PLACE_TARGETS
from docs_over_priors.catalog.mutation import ApiView
from docs_over_priors.pool import Param, PoolFunction

UNPATCHED_SHIM = '"""The standard library as released: no update is applied."""\n'
# Read by the sandbox runner, which cannot import this package: per module, the attributes a shim adds or
# replaces and the attributes it hides in what candidate code imports.
FACADE_PATCHES = "_FACADE_PATCHES"


@dataclass(frozen=True)
class ShimEntry:
    """One exposed function: the pool function behind it, its view and an optional wrapper body.

    `keyword` adds a keyword-only parameter after the view's, and `keyword_line` is the statement that returns
    the wrapper's value from `result` (what the view returns) and that parameter. `alias` exposes the function
    under a second name as well.
    """

    function: PoolFunction
    view: ApiView
    body: str | None = None
    keyword: Param | None = None
    keyword_line: str = ""
    alias: str = ""


def render_shim(entries: list[ShimEntry], version: str) -> str:
    """Source of `lib_api` exposing every entry under its view's name and signature."""
    parts = [f'"""lib_api {version}."""', ""]
    for entry in entries:
        parts += [_private_original(entry.function), "", _wrapper(entry), ""]
        if entry.alias:
            parts += [f"{entry.alias} = {entry.view.name}", ""]
    names = [entry.view.name for entry in entries] + [entry.alias for entry in entries if entry.alias]
    parts.append(f"__all__ = {sorted(names)!r}")
    return "\n".join(parts) + "\n"


def render_in_place_shim(entries: list[ShimEntry]) -> str:
    """Source that puts each entry's mutated view in place of its real standard-library function.

    The shim leaves the real modules untouched and declares `FACADE_PATCHES`; the
    sandbox runner applies them to the module views candidate code imports, so
    standard-library internals that call a patched function (`Counter.most_common`
    calls `heapq.nlargest`) keep their released behaviour. A view under a new name
    hides the old attribute. Raises ValueError when a new name would shadow an
    existing attribute of the module or two entries expose the same name.
    """
    names = [entry.view.name for entry in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"two in-place entries expose the same name: {names}")
    parts = ['"""Standard library update: what candidate code sees in place of the released functions."""', ""]
    added: dict[str, list[str]] = {}
    removed: dict[str, list[str]] = {}
    for entry in entries:
        target = IN_PLACE_TARGETS[entry.function.name]
        parts += [_private_original(entry.function), "", _wrapper(entry), ""]
        if entry.view.name != target.attribute:
            if hasattr(importlib.import_module(target.module), entry.view.name):
                raise ValueError(f"{target.module}.{entry.view.name} already exists; a rename must not shadow it")
            removed.setdefault(target.module, []).append(target.attribute)
        added.setdefault(target.module, []).append(entry.view.name)
    patches = [
        f"    {module!r}: ({{{', '.join(f'{name!r}: {name}' for name in added[module])}}}, "
        f"{tuple(removed.get(module, ()))!r}),"
        for module in sorted(added)
    ]
    return "\n".join([*parts, f"{FACADE_PATCHES} = {{", *patches, "}"]) + "\n"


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
    if entry.keyword is None:
        return f"def {view.name}({view.signature()}):\n" + textwrap.indent(body, "    ") + "\n"
    if entry.keyword.name in {param.name for param in view.params}:
        raise ValueError(f"{view.name} already has a parameter named {entry.keyword.name!r}")
    released = ApiView(f"_released_{view.name}", view.params)
    extended = ApiView(view.name, (*view.params, entry.keyword))
    forwarded = ", ".join(f"{param.name}={param.name}" for param in view.params)
    return (
        f"def {released.name}({released.signature()}):\n{textwrap.indent(body, '    ')}\n\n\n"
        f"def {extended.name}({extended.signature()}):\n"
        f"    result = {released.name}({forwarded})\n"
        f"{textwrap.indent(entry.keyword_line, '    ')}\n"
    )
