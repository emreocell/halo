"""Entry layouts for the library reference shown in a prompt."""

import random
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class FunctionDoc:
    signature: str
    summary: str
    params: tuple[tuple[str, str], ...]
    returns: str
    annotations: tuple[tuple[str, str], ...]


def _reference(entry: FunctionDoc) -> str:
    lines = [entry.signature, f"    {entry.summary}", "    Parameters:"]
    lines.extend(f"        {name}: {description}" for name, description in entry.params)
    lines.append(f"    Returns: {entry.returns}")
    lines.extend(f"    {label}: {text}" for label, text in entry.annotations)
    return "\n".join(lines)


def _numpy(entry: FunctionDoc) -> str:
    lines = [entry.signature, entry.summary, "", "Parameters", "----------"]
    lines.extend(f"{name}\n    {description}" for name, description in entry.params)
    lines.extend(("", "Returns", "-------", f"    {entry.returns}"))
    lines.extend(f"\n{label}\n{'-' * len(label)}\n{text}" for label, text in entry.annotations)
    return "\n".join(lines)


def _google(entry: FunctionDoc) -> str:
    lines = [entry.signature, f"    {entry.summary}", "", "    Args:"]
    lines.extend(f"        {name}: {description}" for name, description in entry.params)
    lines.extend(("", "    Returns:", f"        {entry.returns}"))
    lines.extend(f"    {label}: {text}" for label, text in entry.annotations)
    return "\n".join(lines)


def _sphinx(entry: FunctionDoc) -> str:
    lines = [f".. function:: {entry.signature}", "", f"    {entry.summary}", ""]
    lines.extend(f"    :param {name}: {description}" for name, description in entry.params)
    lines.append(f"    :returns: {entry.returns}")
    lines.extend(f"    {label}: {text}" for label, text in entry.annotations)
    return "\n".join(lines)


def _prose_arguments(entry: FunctionDoc) -> str:
    return ", ".join(f"`{name}` ({description})" for name, description in entry.params)


def _release_notes(entry: FunctionDoc) -> str:
    lines = [
        f"`{entry.signature}`",
        f"{entry.summary} The return value is {entry.returns}.",
        f"The arguments are {_prose_arguments(entry)}.",
    ]
    lines.extend(f"{label}: {text}" for label, text in entry.annotations)
    return "\n".join(lines)


def _table(entry: FunctionDoc) -> str:
    lines = [f"`{entry.signature}`", entry.summary, "", "| Parameter | Description |", "| --- | --- |"]
    lines.extend(f"| `{name}` | {description.replace('|', r'\|')} |" for name, description in entry.params)
    lines.extend(("", f"**Returns** {entry.returns}"))
    lines.extend(f"**{label}** {text}" for label, text in entry.annotations)
    return "\n".join(lines)


def _man_page(entry: FunctionDoc) -> str:
    lines = ["SYNOPSIS", f"    {entry.signature}", "DESCRIPTION", f"    {entry.summary}", "PARAMETERS"]
    lines.extend(f"    {name}\n        {description}" for name, description in entry.params)
    lines.extend(("RETURN VALUE", f"    {entry.returns}"))
    lines.extend(f"{label.upper()}\n    {text}" for label, text in entry.annotations)
    return "\n".join(lines)


def _faq(entry: FunctionDoc) -> str:
    lines = [
        f"### `{entry.signature}`",
        entry.summary,
        f"**What arguments does it take?** {_prose_arguments(entry)}.",
        f"**What does it return?** {entry.returns}.",
    ]
    lines.extend(f"**{label}** {text}" for label, text in entry.annotations)
    return "\n".join(lines)


STYLES: dict[str, Callable[[FunctionDoc], str]] = {
    "api_reference": _reference,
    "numpy": _numpy,
    "google": _google,
    "sphinx": _sphinx,
    "release_notes": _release_notes,
    "table": _table,
    "man_page": _man_page,
    "faq": _faq,
}


def resolve_doc_style(seed: int) -> str:
    """Choose one style without consuming the plan or layout random stream."""
    return random.Random(f"doc-style-{seed}").choice(tuple(STYLES))
