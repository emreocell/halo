"""Render the library documentation shown to the model: an optional changelog band plus one entry per function.

Without the band, a change shows only where real reference docs show it: in the
signature, the parameter and return descriptions and the entry's notes.
"""

import copy
import random
from collections.abc import Mapping
from dataclasses import dataclass

from docs_over_priors.catalog.doc_styles import STYLES, FunctionDoc
from docs_over_priors.catalog.mutation import LIB_API, ApiView, Mutation
from docs_over_priors.pool import Param, PoolFunction

INTRO = (
    "lib_api is a small collection of pure helper functions for sequences, numbers, text and dates. Every "
    "function is deterministic and leaves its arguments unchanged; sequences are passed as plain lists."
)
CONVENTIONS = (
    "Conventions",
    "  * Functions that produce several values return a new list unless the entry describes a different shape.",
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
    example: str = ""
    notes: tuple[str, ...] = ()


def usage_example(function: PoolFunction, rng: random.Random, defaults: Mapping[str, object] | None = None) -> str:
    """A short `call -> result` line for an unchanged function, or an empty string when none fits.

    `defaults` overrides the defaults of optional parameters, as a documented default change does.
    """
    original = function.load()
    for _ in range(EXAMPLE_TRIES):
        args = function.case(rng)
        call = f"lib_api.{function.name}({', '.join(repr(arg) for arg in args)})"
        line = f"{call} -> {original(*copy.deepcopy(args), **(defaults or {}))!r}"
        if len(line) <= MAX_EXAMPLE_CHARS + 2 * len(function.name):
            return line
    return ""


def render_doc(
    entries: list[DocEntry],
    changelogs: list[str],
    version: str,
    band: bool,
    rng: random.Random,
    *,
    style: str = "api_reference",
) -> str:
    """Render the whole library reference in one style, with an optional changelog."""
    changes_title, reference_title = rng.choice(SECTION_STYLES)
    lines = [f"lib_api {version} - API reference", "", INTRO, "", *CONVENTIONS]
    if band:
        bullets = [*changelogs, *rng.sample(FILLER_BULLETS, 2)]
        rng.shuffle(bullets)
        if style == "release_notes":
            lines += ["", f"Release notes for {version}", " ".join(bullets)]
        else:
            lines += ["", changes_title.format(version=version), *(f"  * {bullet}" for bullet in bullets)]
    lines += ["", reference_title]
    render = STYLES[style]
    blocks = [render(function_doc(entry, related_names(entry, entries), band)) for entry in entries]
    return "\n".join(lines) + "\n" + "\n\n".join(blocks)


def related_names(entry: DocEntry, entries: list[DocEntry]) -> list[str]:
    related = [
        other.view.name for other in entries if other is not entry and other.function.library == entry.function.library
    ]
    return related[:MAX_SEE_ALSO]


def function_doc(entry: DocEntry, see_also: list[str], band: bool, owner: str = LIB_API) -> FunctionDoc:
    """The documented fields of one entry; its signature is spelled as an attribute of the module `owner`."""
    function, view, mutation = entry.function, entry.view, entry.mutation
    returns = mutation.return_text if mutation and mutation.return_text else function.returns
    overrides = mutation.param_text if mutation else {}
    summary = mutation.doc_summary if mutation and mutation.doc_summary is not None else function.summary
    annotations: list[tuple[str, str]] = []
    if mutation:
        annotations.extend(("Note", note) for note in mutation.doc_notes)
        if band:
            annotations.extend(("Note", note) for note in mutation.band_notes)
    annotations.extend(("Note", note) for note in entry.notes)
    if entry.example:
        annotations.append(("Example", entry.example))
    if see_also:
        annotations.append(("See also", ", ".join(f"`{name}`" for name in see_also)))
    params = tuple(
        (param.name, f"{overrides.get(param.name, param.description)}{_flags(param)}") for param in view.params
    )
    return FunctionDoc(f"{owner}.{view.name}({view.signature()})", summary, params, returns, tuple(annotations))


def _flags(param: Param) -> str:
    flags = ["keyword-only"] if param.kw_only else []
    if param.has_default:
        flags.append(f"default {param.default!r}")
    return f" ({', '.join(flags)})" if flags else ""
