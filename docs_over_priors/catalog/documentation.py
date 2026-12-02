"""Render the library documentation shown to the model: an optional changelog band plus one entry per function.

Without the band, a change shows only where real reference docs show it: in the
signature, the parameter and return descriptions and the entry's notes.
"""

import copy
import random
from dataclasses import dataclass

from docs_over_priors.catalog.mutation import ApiView, Mutation
from docs_over_priors.pool import Param, PoolFunction

INTRO = (
    "lib_api is a small collection of pure helper functions for sequences, numbers, text and dates. Every "
    "function is deterministic and leaves its arguments unchanged; sequences are passed as plain lists."
)
CONVENTIONS = (
    "Conventions",
    "  * Functions that produce several values return a new list; the input is never modified in place.",
    "  * Unless an entry says otherwise, positions and indices count from 0, and ranges include their start "
    "and exclude their end.",
    "  * Optional parameters may be passed by keyword; a parameter listed after `*` must be passed by keyword.",
    "  * Invalid arguments raise ValueError or TypeError; no function returns None to signal an error.",
    "  * Dates are ISO strings (YYYY-MM-DD) on input and output.",
)
SECTION_STYLES = (
    ("CHANGES IN {version}", "REFERENCE"),
    ("## Changelog {version}", "## Reference"),
    ("Release notes for {version}", "Function reference"),
)
FILLER_BULLETS = (
    "Faster internals for several functions; results are identical.",
    "Documentation wording was clarified throughout.",
    "Error messages now name the offending argument.",
    "Type hints were added to the public functions.",
)
NO_CHANGE_BULLET = "No signature or behavior of the functions documented below changed."
MAX_EXAMPLE_CHARS = 90
EXAMPLE_TRIES = 8
MAX_SEE_ALSO = 2


@dataclass(frozen=True)
class DocEntry:
    """One documented function: what it is, how the library exposes it and the mutation behind the view, if any."""

    function: PoolFunction
    view: ApiView
    mutation: Mutation | None = None
    replaces: str = ""
    example: str = ""


def usage_example(function: PoolFunction, rng: random.Random) -> str:
    """A short `call -> result` line for an unchanged function, or an empty string when none fits."""
    original = function.load()
    for _ in range(EXAMPLE_TRIES):
        args = function.case(rng)
        call = f"lib_api.{function.name}({', '.join(repr(arg) for arg in args)})"
        line = f"{call} -> {original(*copy.deepcopy(args))!r}"
        if len(line) <= MAX_EXAMPLE_CHARS + 2 * len(function.name):
            return line
    return ""


def render_doc(entries: list[DocEntry], changelogs: list[str], version: str, band: bool, rng: random.Random) -> str:
    """Documentation for the library at `version`; with `band`, the changelog opens it, otherwise the entries
    alone carry the changes."""
    changes_title, reference_title = rng.choice(SECTION_STYLES)
    style = rng.randrange(2)
    lines = [f"lib_api {version} - API reference", "", INTRO, "", *CONVENTIONS]
    if band:
        bullets = [*changelogs, *rng.sample(FILLER_BULLETS, 2)]
        rng.shuffle(bullets)
        lines += ["", changes_title.format(version=version), *(f"  * {bullet}" for bullet in bullets)]
    lines += ["", reference_title]
    blocks = [_entry_block(entry, _see_also(entry, entries), style, band) for entry in entries]
    return "\n".join(lines) + "\n" + "\n\n".join(blocks)


def _see_also(entry: DocEntry, entries: list[DocEntry]) -> list[str]:
    related = [
        other.view.name for other in entries if other is not entry and other.function.library == entry.function.library
    ]
    return related[:MAX_SEE_ALSO]


def _entry_block(entry: DocEntry, see_also: list[str], style: int, band: bool) -> str:
    function, view, mutation = entry.function, entry.view, entry.mutation
    returns = mutation.return_text if mutation and mutation.return_text else function.returns
    overrides = mutation.param_text if mutation else {}
    notes = list(mutation.doc_notes) if mutation else []
    if entry.replaces and band:
        notes.append(f"Replaces `{entry.replaces}`, which was removed.")
    if style == 0:
        lines = [f"lib_api.{view.name}({view.signature()})", f"    {function.summary}", "    Parameters:"]
        lines += [f"        {param.name}: {_description(param, overrides)}{_flags(param)}" for param in view.params]
        lines.append(f"    Returns: {returns}")
    else:
        lines = [f"{view.name}({view.signature()}) -> {returns}", f"    {function.summary}"]
        lines += [f"      - {param.name} ({_kind(param)}): {_description(param, overrides)}" for param in view.params]
    lines += [f"    Note: {note}" for note in notes]
    if entry.example:
        lines.append(f"    Example: {entry.example}")
    if see_also:
        lines.append(f"    See also: {', '.join(f'`{name}`' for name in see_also)}")
    return "\n".join(lines)


def _description(param: Param, overrides: dict[str, str]) -> str:
    return overrides.get(param.name, param.description)


def _flags(param: Param) -> str:
    flags = ["keyword-only"] if param.kw_only else []
    if param.has_default:
        flags.append(f"default {param.default!r}")
    return f" ({', '.join(flags)})" if flags else ""


def _kind(param: Param) -> str:
    parts = ["optional" if param.has_default else "required"]
    if param.kw_only:
        parts.append("keyword-only")
    if param.has_default:
        parts.append(f"default {param.default!r}")
    return ", ".join(parts)
