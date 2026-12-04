"""Build the natural slice's rows deterministically from the quoted changes and the candidate tasks."""

import inspect

from docs_over_priors.catalog.prompts import build_in_place_prompt
from docs_over_priors.catalog.shim import UNPATCHED_SHIM
from docs_over_priors.catalog.update_notice import STANDARD_LIBRARY
from docs_over_priors.harness.expectations import Case, Suite, suite_to_data
from docs_over_priors.natural.changes import CHANGES, WHATS_NEW, Change
from docs_over_priors.natural.tasks import TASKS, NaturalTask

FAMILY = "natural_update"
PRESENTATION = "natural"
SPLIT = "eval"


def render_doc(change: Change) -> str:
    """The update notice of one real change: where it is documented, the quoted entry and the new signatures."""
    origin = f"What's New In Python {change.version}" if change.source_kind == WHATS_NEW else "Library reference"
    return "\n".join(
        [
            STANDARD_LIBRARY.title,
            "",
            STANDARD_LIBRARY.intro,
            "",
            f"=== {change.api} ===",
            f"Released in: Python {change.version}",
            f"Changelog entry ({origin}, {change.quote_url}):",
            f"    {change.quote}",
            "Signature:" if len(change.signatures) == 1 else "Signatures:",
            *(f"    {signature}" for signature in change.signatures),
            f"Documentation ({change.reference_url}):",
            f"    {change.reference}",
        ]
    )


def shim_source(change: Change) -> str:
    """The source that gives the sandbox interpreter the release's behavior; none for a change of 3.12 itself."""
    return UNPATCHED_SHIM if change.shim is None else inspect.getsource(change.shim)


def build_row(index: int, task: NaturalTask) -> dict:
    change = CHANGES[task.change]
    doc = render_doc(change)
    suite = Suite(tuple(Case(args, expected) for args, expected in task.cases), entry_point=task.name)
    return {
        "id": f"natural-{task.name}",
        "seed": index,
        "split": SPLIT,
        "family": FAMILY,
        "library": change.module,
        "function": change.api,
        "control": False,
        "doc": doc,
        "prompt": build_in_place_prompt(task.name, task.params, task.scenario, task.problem, doc),
        "shim_source": shim_source(change),
        "tests": suite_to_data(suite),
        "reference_solution": task.reference,
        "naive_solution": task.naive,
        "meta": {
            "source": change.source,
            "source_url": change.quote_url,
            "reference_url": change.reference_url,
            "python_version": change.version,
            "change": change.key,
            "change_kind": change.kind,
            "entry_point": task.name,
            "naive_habit": task.naive_habit,
            "presentation": PRESENTATION,
            "eval_only": True,
        },
    }


def build_rows() -> list[dict]:
    """Every candidate row, in task order; the same rows on every call."""
    return [build_row(index, task) for index, task in enumerate(TASKS)]
