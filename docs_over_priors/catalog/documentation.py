"""Render the library documentation shown to the model: an optional changelog band plus one entry per function.

Without the band, a change shows only where real reference docs show it: in the
signature, the parameter and return descriptions and the entry's notes.
"""

import copy
import random
import re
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
MUTATED_SUMMARIES = {
    "batched": "Split an iterable into consecutive tuples of a fixed length.",
    "fibonacci": "Return the n-th Fibonacci number.",
    "shorten": "Collapse whitespace and truncate text at a word boundary.",
    "unique_ordered": "Remove duplicates from a sequence of hashable elements.",
}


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
    blocks = [render(function_doc(entry, _see_also(entry, entries), band)) for entry in entries]
    return "\n".join(lines) + "\n" + "\n\n".join(blocks)


def _see_also(entry: DocEntry, entries: list[DocEntry]) -> list[str]:
    related = [
        other.view.name for other in entries if other is not entry and other.function.library == entry.function.library
    ]
    return related[:MAX_SEE_ALSO]


def function_doc(entry: DocEntry, see_also: list[str], band: bool, owner: str = LIB_API) -> FunctionDoc:
    """The documented fields of one entry; its signature is spelled as an attribute of the module `owner`."""
    function, view, mutation = entry.function, entry.view, entry.mutation
    returns = mutation.return_text if mutation and mutation.return_text else function.returns
    overrides = mutation.param_text if mutation else {}
    summary = function.summary
    annotations: list[tuple[str, str]] = []
    if mutation and mutation.doc_notes:
        summary = MUTATED_SUMMARIES.get(function.name, summary)
        annotations.extend(("Note", note) for note in mutation.doc_notes)
    if mutation and mutation.details.get("argument") == "reverse":
        annotations.append(("Note", "The return description gives the order when `reverse` is False."))
    if entry.replaces:
        names = {old.name: new.name for old, new in zip(function.params, view.params, strict=True)}
        if function.name == "days_between":
            returns = "int; negative when the second date is before the first"
        returns = _published_names(returns, names)
        overrides = {
            param.name: _published_names(overrides.get(param.name, param.description), names) for param in view.params
        }
        if function.name == "linear_regression":
            overrides[names["y"]] = "list of dependent values, as many as there are independent values"
        if band:
            annotations.append(("Note", f"Replaces `{entry.replaces}`, which was removed."))
    if entry.example:
        annotations.append(("Example", entry.example))
    if see_also:
        annotations.append(("See also", ", ".join(f"`{name}`" for name in see_also)))
    params = tuple(
        (param.name, f"{overrides.get(param.name, param.description)}{_flags(param)}") for param in view.params
    )
    return FunctionDoc(f"{owner}.{view.name}({view.signature()})", summary, params, returns, tuple(annotations))


def _published_names(text: str, names: dict[str, str]) -> str:
    return re.sub(r"`(\w+)`", lambda match: f"`{names.get(match[1], match[1])}`", text)


def _flags(param: Param) -> str:
    flags = ["keyword-only"] if param.kw_only else []
    if param.has_default:
        flags.append(f"default {param.default!r}")
    return f" ({', '.join(flags)})" if flags else ""
