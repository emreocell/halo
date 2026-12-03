"""Render the update notice of an in-place item: one section per real library function or method the item uses.

A changed function's section gives the update's description, a rationale, the new
signature and the docstring of the updated function; an unchanged one (a control
twin's) states that nothing changed and documents the function as released.
"""

import random
import textwrap
from dataclasses import dataclass

from docs_over_priors.catalog.doc_styles import STYLES
from docs_over_priors.catalog.documentation import DocEntry, function_doc
from docs_over_priors.catalog.in_place import IN_PLACE_TARGETS


@dataclass(frozen=True)
class Wording:
    """The words of a notice that name what is being updated."""

    title: str
    intro: str
    control_intro: str
    unchanged: str
    library: str


STANDARD_LIBRARY = Wording(
    "Standard library update notice",
    "The update below is installed in the Python environment the code runs in. It changes the standard-library "
    "modules in place: import them as usual; there is no separate package.",
    "No update is installed for the functions below: they behave exactly as in the standard Python release.",
    "No change: the signature and behavior are those of the standard release.",
    "the standard library",
)
NUMPY = Wording(
    "NumPy update notice",
    "The update below is installed in the Python environment the code runs in. It changes NumPy in place: import "
    "`numpy` as usual; there is no separate package.",
    "No update is installed for the functions below: they behave exactly as in the released NumPy.",
    "No change: the signature and behavior are those of the released NumPy.",
    "NumPy",
)
PANDAS = Wording(
    "pandas update notice",
    "The update below is installed in the Python environment the code runs in. It changes pandas in place: import "
    "`pandas` as usual; there is no separate package.",
    "No update is installed for the functions below: they behave exactly as in the released pandas.",
    "No change: the signature and behavior are those of the released pandas.",
    "pandas",
)
WORDINGS = {"numpy": NUMPY, "pandas": PANDAS}
# The patched function exposes only the parameters the pool function has (no `key`, `flags` or `hi`).
COMPLETE_SIGNATURE = "The signature is complete: the updated function accepts no other parameters."
RATIONALES = {
    "rename": (
        "The new name describes the result rather than the algorithm, in line with the rest of the module.",
        "The old name was often confused with a similarly named function elsewhere in the standard library.",
    ),
    "arg_order": (
        "The new order puts the argument that varies most between calls first.",
        "The argument order now matches the other functions of the module.",
    ),
    "default_flip": (
        "Most callers passed the new value explicitly, so it became the default.",
        "The new default matches what most applications need and removes a common source of boilerplate.",
    ),
    "return_shape": (
        "Callers frequently needed the result in this form, so the function now returns it directly.",
        "A uniform return shape across related functions makes results easier to pass on.",
    ),
    "index_base": (
        "Positions now follow the numbering of the reports and interfaces that consume them, which removes "
        "conversions at call sites.",
        "The numbering now agrees with the module's other position arguments.",
    ),
    "semantic_tweak": (
        "The previous edge-case rule surprised many users; the new rule follows what most of them expected.",
        "The rule now matches how the function's result is used in practice.",
    ),
    "new_required_arg": (
        "Making this choice explicit at every call site prevents results that depend on an implicit default.",
        "Callers now state their intent instead of relying on an implicit order or length.",
    ),
    "deprecate_replace": (
        "The replacement gathers the function's options under clearer, keyword-only names.",
        "Keyword-only options make call sites self-describing and let the function grow without breaking callers.",
    ),
}


@dataclass(frozen=True)
class Update:
    """One documented function; `family` is the mutation family that changed it, empty when it is unchanged."""

    entry: DocEntry
    family: str = ""


def render_notice(updates: list[Update], style: str, rng: random.Random) -> str:
    """The whole notice, its docstrings in one documentation style."""
    changed = any(update.family for update in updates)
    # An item draws all its functions from one pool, so its first function names the library being updated.
    wording = WORDINGS.get(IN_PLACE_TARGETS[updates[0].entry.function.name].module, STANDARD_LIBRARY)
    sections = [_section(update, style, rng, wording) for update in updates]
    return "\n\n".join([wording.title, wording.intro if changed else wording.control_intro, *sections])


def _section(update: Update, style: str, rng: random.Random, wording: Wording) -> str:
    entry = update.entry
    target = IN_PLACE_TARGETS[entry.function.name]
    original = f"{target.owner}.{target.attribute}"
    current = f"{target.owner}.{entry.view.name}"
    docstring = textwrap.indent(STYLES[style](function_doc(entry, [], True, target.owner)), "    ")
    if not update.family:
        return "\n".join(
            [f"=== {original} ===", "Update description:", f"    {wording.unchanged}", "Docstring:", docstring]
        )
    heading = original if current == original else f"{original} -> {current}"
    return "\n".join(
        [
            f"=== {heading} ===",
            "Update description:",
            f"    {entry.mutation.changelog}",
            "Rationale:",
            f"    {rng.choice(RATIONALES[update.family]).replace(STANDARD_LIBRARY.library, wording.library)}",
            "New signature:",
            f"    {current}({entry.view.signature()})",
            f"    {COMPLETE_SIGNATURE}",
            "Docstring of the updated function:",
            docstring,
        ]
    )
