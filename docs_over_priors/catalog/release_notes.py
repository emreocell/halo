"""Render the `release_notes` documentation: versioned changelog entries above the function reference.

Each change reads like a library changelog entry ("Changed in version 4.3: ..."), with the new signature, the old
one marked deprecated where it changed, and a short migration note; the reference below documents every function.
"""

import random
from dataclasses import dataclass

from docs_over_priors.catalog.distractor_changes import DEPRECATION, DistractorChange, release_versions
from docs_over_priors.catalog.doc_styles import STYLES
from docs_over_priors.catalog.documentation import (
    CONVENTIONS,
    FILLER_BULLETS,
    INTRO,
    NO_CHANGE_BULLET,
    DocEntry,
    function_doc,
    related_names,
)
from docs_over_priors.catalog.mutation import LIB_API, ApiView, original_view
from docs_over_priors.catalog.plan import PlannedStep

CHANGED = "Changed in version"
REMOVED = "Removed in version"
OLD_SIGNATURE_ODDS = 0.5
# Per family: a migration note naming the function as released (`old`) and as documented now (`new`).
MIGRATIONS = {
    "rename": "Migration: call `{new}` wherever `{old}` was called; the arguments are unchanged.",
    "arg_order": "Migration: reorder the positional arguments of existing `{new}` calls to match the new signature.",
    "default_flip": "Migration: code that relied on the previous default must now pass that argument explicitly.",
    "return_shape": "Migration: code that used the result of `{new}` as before must adapt to the new return value.",
    "index_base": "Migration: check every position passed to or returned by `{new}` against the new numbering.",
    "semantic_tweak": "Migration: review callers of `{new}` that depend on the rule described above.",
    "new_required_arg": "Migration: every call of `{new}` must now pass the new argument.",
    "deprecate_replace": "Migration: call `{new}` instead of `{old}` and pass every argument after the first by keyword.",
}
HEADINGS = {"deprecate_replace": REMOVED}


@dataclass(frozen=True)
class ReleaseChange:
    """One changelog entry; the signature lines and the migration note are optional.

    `old_removed` marks an old signature whose name or parameters no longer exist; one that differs only in a
    default still works when that argument is passed explicitly.
    """

    heading: str
    text: str
    new_signature: str = ""
    old_signature: str = ""
    migration: str = ""
    old_removed: bool = False


def _signature(view: ApiView) -> str:
    return f"{LIB_API}.{view.name}({view.signature()})"


def documented_change(step: PlannedStep, view: ApiView, rng: random.Random) -> ReleaseChange:
    """The changelog entry of a step's mutation, `view` being how the function is documented now; the old
    signature is shown, as deprecated, on some items."""
    old, new = original_view(step.function), step.mutation.view
    old_signature = ""
    if _signature(new) != _signature(old) and rng.random() < OLD_SIGNATURE_ODDS:
        old_signature = _signature(old)
    removed = (old.name, [param.name for param in old.params]) != (new.name, [param.name for param in new.params])
    migration = MIGRATIONS[step.family.name].format(old=step.function.name, new=view.name)
    heading = HEADINGS.get(step.family.name, CHANGED)
    return ReleaseChange(heading, step.mutation.changelog, _signature(view), old_signature, migration, removed)


def distractor_change(change: DistractorChange, view: ApiView) -> ReleaseChange:
    """The changelog entry of a distractor change to the function documented as `view` (its shim view)."""
    shown = change.doc_view(view)
    signature = _signature(ApiView(change.alias, shown.params)) if change.kind == DEPRECATION else _signature(shown)
    return ReleaseChange(change.heading, change.changelog(view.name), signature)


def render_release_notes(
    entries: list[DocEntry], changes: list[ReleaseChange], version: str, entry_style: str, rng: random.Random
) -> str:
    """The whole document: what's new in `version`, an earlier release and the reference of every entry."""
    release, _ = release_versions(version)
    title = f"What's new in {version}"
    lines = [f"{LIB_API} {version} release notes", "", INTRO, "", *CONVENTIONS, "", title, "=" * len(title)]
    for change in changes:
        lines += ["", f"{change.heading} {release}: {change.text}"]
        if change.new_signature:
            lines.append(f"    New signature: {change.new_signature}")
        if change.old_signature:
            status = f"deprecated, removed in {release}" if change.old_removed else f"before {release}"
            lines.append(f"    Old signature ({status}): {change.old_signature}")
        if change.migration:
            lines.append(f"    {change.migration}")
    if not changes:
        lines += ["", NO_CHANGE_BULLET]
    fillers = rng.sample(FILLER_BULLETS, len(FILLER_BULLETS))
    lines += ["", "Maintenance:", *(f"  * {bullet}" for bullet in fillers[:2])]
    lines += ["", f"{_previous(version)} (earlier release)", *(f"  * {bullet}" for bullet in fillers[2:])]
    lines += ["", "Function reference", "------------------"]
    render = STYLES[entry_style]
    blocks = [render(function_doc(entry, related_names(entry, entries), True)) for entry in entries]
    return "\n".join(lines) + "\n" + "\n\n".join(blocks)


def _previous(version: str) -> str:
    major, minor, _ = (int(part) for part in version.split("."))
    return f"{major}.{minor - 1}.0" if minor else f"{major - 1}.9.0"
