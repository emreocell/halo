"""Build training rows, in the item format the sampling, scoring and RFT stages read, from verified drafts.

The runtime that scores them is the real Python 3.12 standard library, so `shim_source` is the unpatched shim: the
documented behaviour is the behaviour the interpreter has.
"""

from docs_over_priors.catalog.prompts import build_in_place_prompt
from docs_over_priors.catalog.shim import UNPATCHED_SHIM
from docs_over_priors.catalog.update_notice import STANDARD_LIBRARY
from docs_over_priors.harness.expectations import suite_to_data
from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.drafts import Draft, task_number
from docs_over_priors.realchange.pages import CHANGELOG, LIBRARY, PREVIOUS, WHATS_NEW, squash
from docs_over_priors.realchange.reasons import Reason
from docs_over_priors.realchange.verification import SCORING_RUNTIME, Verdict, suite_of

FAMILY = "real_change"
PRESENTATION = "realchange"
SPLIT = "train"
SHORT_QUOTE_CHARS = 80
ORIGINS = {
    WHATS_NEW: "What's New In Python {version}",
    CHANGELOG: "Python {version} changelog",
    LIBRARY: "Library reference",
}


# The change types the pool's labels use, by the candidate's `kind` (a new function is its own type).
CHANGE_TYPES = {
    "new function": "new_function",
    "new parameter": "new_param",
    "changed default": "default_change",
    "changed return": "return_change",
    "renamed": "rename",
    "removed or deprecated with replacement": "removed_or_deprecated",
    "changed behavior": "semantics",
}


def render_doc(candidate: Candidate, reason: Reason | None = None) -> str:
    """The update notice: where the change is documented, the quoted entry, the reason, the signatures and an excerpt."""
    origin = ORIGINS[candidate.source_kind].format(version=candidate.version)
    excerpt = candidate.reference
    if not excerpt and candidate.source_kind == LIBRARY and len(candidate.quote) < SHORT_QUOTE_CHARS:
        excerpt = candidate.context
    lines = [
        STANDARD_LIBRARY.title,
        "",
        STANDARD_LIBRARY.intro,
        "",
        f"=== {candidate.api} ===",
        f"Released in: Python {candidate.version}",
        f"Changelog entry ({origin}, {candidate.url}):",
        *(f"    {line}" for line in candidate.quote.splitlines()),
        *([f"Reason ({reason.url}):", f'    "{squash(reason.quote)}"'] if reason else []),
        "Signature:" if len(candidate.signatures) == 1 else "Signatures:",
        *(f"    {signature}" for signature in candidate.signatures),
    ]
    if excerpt:
        lines += [f"Documentation ({candidate.page_url}):", *(f"    {line}" for line in excerpt.splitlines())]
    return "\n".join(lines)


def build_row(index: int, candidate: Candidate, draft: Draft, verdict: Verdict, reason: Reason | None = None) -> dict:
    """One row; `meta` keeps the provenance (page, fetch date, digest), both versions and the verdict matrix."""
    doc = render_doc(candidate, reason)
    old = PREVIOUS[candidate.version]
    return {
        "id": f"realchange-{candidate.id.removeprefix('rc-')}{f'-v{task_number(draft.attempt)}' if task_number(draft.attempt) > 1 else ''}",
        "seed": index,
        "split": SPLIT,
        "family": FAMILY,
        "library": candidate.module,
        "function": candidate.api,
        "control": False,
        "doc": doc,
        "prompt": build_in_place_prompt(draft.entry_point, draft.params, draft.scenario, draft.problem, doc),
        "shim_source": UNPATCHED_SHIM,
        "tests": suite_to_data(suite_of(draft)),
        "reference_solution": draft.reference,
        "naive_solution": draft.naive,
        "meta": {
            "source": f"python-{candidate.source_kind}-{candidate.version}",
            "source_url": candidate.url,
            "page_url": candidate.page_url,
            "page_sha256": candidate.page_sha256,
            "fetched_on": candidate.fetched_on,
            "change": candidate.id,
            "change_kind": candidate.kind,
            "change_type": CHANGE_TYPES[candidate.kind],
            "new_version": candidate.version,
            "reason": reason.to_json() if reason else None,
            "python_version": candidate.version,
            "old_version": old,
            "scoring_runtime": SCORING_RUNTIME,
            "entry_point": draft.entry_point,
            "naive_habit": draft.naive_habit,
            "helper": draft.helper,
            "draft_attempt": draft.attempt,
            "task_variant": task_number(draft.attempt),
            "verified": {
                "reference": verdict.statuses["reference"],
                "naive": verdict.statuses["naive"],
                "interpreters": verdict.pythons,
            },
            "presentation": PRESENTATION,
            "difficulty": 1,
            "band": False,
            "steps": [
                {"family": FAMILY, "function": candidate.api, "mode": "library", "details": {"change": candidate.id}}
            ],
            "eval_only": False,
        },
    }
