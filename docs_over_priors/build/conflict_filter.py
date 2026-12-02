"""Conflict-sensitivity filter, run in the sandbox.

An item is kept only when its reference solution passes, the solution written from
the original API habit fails, and the solution that meets the task through the
unmutated API (the control twin's reference, run against the control shim) fails
too, so neither the habit nor rebuilding the original behaviour earns the reward.
An item that a trivial solution passes, or whose cases all expect one answer, is
dropped as degenerate.
"""

from dataclasses import dataclass, replace

from docs_over_priors.build.degenerate import find_constant_answer, find_trivial_passer
from docs_over_priors.catalog import GeneratedItem
from docs_over_priors.harness.expectations import suite_from_data
from docs_over_priors.harness.scoring import score_code

ACCEPTED = "accepted"
REFERENCE_FAILED = "reference_failed"
NAIVE_PASSED = "naive_passed"
ORIGINAL_PASSED = "original_passed"
GENERATION_FAILED = "generation_failed"
CONTROL_FAILED = "control_failed"
CONTROL_UNAVAILABLE = "control_unavailable"
CONSTANT_EXPECTED = "constant_expected"
TRIVIAL_PASSED = "trivial_passed"
DEGENERATE_UNCHECKED = "degenerate_unchecked"


@dataclass(frozen=True)
class Verdict:
    """`reason` is `accepted` or why the item was dropped; the statuses say how the failing solutions failed."""

    accepted: bool
    reason: str
    naive_status: str = ""
    original_status: str = ""
    detail: str = ""


def check_conflict(item: GeneratedItem) -> Verdict:
    """Judge the three solutions in order, then the suite, so a broken item reads as broken, not as insensitive."""
    mutated, control = item.mutated, item.control
    reference = score_code(mutated.reference_solution, mutated.shim_source, mutated.tests)
    if not reference.passed:
        return Verdict(False, REFERENCE_FAILED, detail=f"{reference.status}: {reference.detail}")
    naive = score_code(mutated.naive_solution, mutated.shim_source, mutated.tests)
    if naive.passed:
        return Verdict(False, NAIVE_PASSED)
    original = score_code(control.reference_solution, control.shim_source, mutated.tests)
    if original.passed:
        return Verdict(False, ORIGINAL_PASSED, naive_status=naive.status)
    degenerate = check_degenerate(mutated.tests)
    if degenerate is not None:
        return replace(degenerate, naive_status=naive.status, original_status=original.status)
    return Verdict(True, ACCEPTED, naive_status=naive.status, original_status=original.status)


def check_degenerate(tests: dict) -> Verdict | None:
    """A rejection when one answer, or a trivial solution, passes the suite; None when the suite discriminates."""
    suite = suite_from_data(tests)
    constant = find_constant_answer(suite)
    if constant:
        return Verdict(False, CONSTANT_EXPECTED, detail=f"every case expects {constant}")
    try:
        trivial = find_trivial_passer(suite)
    except RuntimeError as error:
        return Verdict(False, DEGENERATE_UNCHECKED, detail=str(error))
    if trivial:
        return Verdict(False, TRIVIAL_PASSED, detail=trivial)
    return None


def check_control(item: GeneratedItem) -> Verdict:
    """A control twin only has to be solvable: its reference solution passes over the unmutated API."""
    control = item.control
    if control.tests is None:
        return Verdict(False, CONTROL_UNAVAILABLE)
    reference = score_code(control.reference_solution, control.shim_source, control.tests)
    if not reference.passed:
        return Verdict(False, CONTROL_FAILED, detail=f"{reference.status}: {reference.detail}")
    return Verdict(True, ACCEPTED)
