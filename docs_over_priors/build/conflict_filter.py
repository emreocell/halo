"""Conflict-sensitivity filter, run in the sandbox.

An item is kept only when its reference solution passes, the solution written from
the original API habit fails, and the solution that meets the task through the
unmutated API (the control twin's reference, run against the control shim) fails
too, so neither the habit nor rebuilding the original behaviour earns the reward.
With distractor changes, the solution that follows every change to a called function
must pass and each solution that passes a new argument wrongly to such a call must fail.
An item that a trivial solution passes, or whose cases all expect one answer, is
dropped as degenerate.
"""

from dataclasses import dataclass, replace

from docs_over_priors.build.degenerate import find_constant_answer, find_trivial_passer
from docs_over_priors.catalog import GeneratedItem, ItemParts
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
DISTRACTOR_BROKEN = "distractor_broken"
DISTRACTOR_PASSED = "distractor_passed"


@dataclass(frozen=True, init=False)
class Verdict:
    """`reason` is `accepted` or why the item was dropped; the statuses say how the failing solutions failed."""

    reason: str
    naive_status: str = ""
    original_status: str = ""
    detail: str = ""

    def __init__(
        self,
        accepted: bool | None = None,
        reason: str | None = None,
        naive_status: str = "",
        original_status: str = "",
        detail: str = "",
    ) -> None:
        # Keep positional constructor compatibility for the acceptance flag.
        if reason is None:
            raise TypeError("Verdict requires a reason")
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "naive_status", naive_status)
        object.__setattr__(self, "original_status", original_status)
        object.__setattr__(self, "detail", detail)

    @property
    def accepted(self) -> bool:
        return self.reason == ACCEPTED


def check_conflict(item: GeneratedItem) -> Verdict:
    """Judge the three solutions in order, then the suite, so a broken item reads as broken, not as insensitive."""
    mutated, control = item.mutated, item.control
    reference = score_code(mutated.reference_solution, mutated.shim_source, mutated.tests)
    if not reference.passed:
        return Verdict(reason=REFERENCE_FAILED, detail=f"{reference.status}: {reference.detail}")
    naive = score_code(mutated.naive_solution, mutated.shim_source, mutated.tests)
    if naive.passed:
        return Verdict(reason=NAIVE_PASSED)
    original = score_code(control.reference_solution, control.shim_source, mutated.tests)
    if original.passed:
        return Verdict(reason=ORIGINAL_PASSED, naive_status=naive.status)
    distractor = check_distractors(mutated)
    if distractor is not None:
        return replace(distractor, naive_status=naive.status, original_status=original.status)
    degenerate = check_degenerate(mutated.tests)
    if degenerate is not None:
        return replace(degenerate, naive_status=naive.status, original_status=original.status)
    return Verdict(reason=ACCEPTED, naive_status=naive.status, original_status=original.status)


def check_distractors(mutated: ItemParts) -> Verdict | None:
    """A rejection when following the distractor changes fails, or misapplying one passes; None otherwise."""
    if mutated.followed_solution:
        followed = score_code(mutated.followed_solution, mutated.shim_source, mutated.tests)
        if not followed.passed:
            return Verdict(reason=DISTRACTOR_BROKEN, detail=f"{followed.status}: {followed.detail}")
    for index, solution in enumerate(mutated.misapplied_solutions):
        if score_code(solution, mutated.shim_source, mutated.tests).passed:
            return Verdict(reason=DISTRACTOR_PASSED, detail=f"misapplied solution {index} passes")
    return None


def check_degenerate(tests: dict) -> Verdict | None:
    """A rejection when one answer, or a trivial solution, passes the suite; None when the suite discriminates."""
    suite = suite_from_data(tests)
    constant = find_constant_answer(suite)
    if constant:
        return Verdict(reason=CONSTANT_EXPECTED, detail=f"every case expects {constant}")
    try:
        trivial = find_trivial_passer(suite)
    except RuntimeError as error:
        return Verdict(reason=DEGENERATE_UNCHECKED, detail=str(error))
    if trivial:
        return Verdict(reason=TRIVIAL_PASSED, detail=trivial)
    return None


def check_control(item: GeneratedItem) -> Verdict:
    """A control twin only has to be solvable: its reference solution passes over the unmutated API."""
    control = item.control
    if control.tests is None:
        return Verdict(reason=CONTROL_UNAVAILABLE)
    reference = score_code(control.reference_solution, control.shim_source, control.tests)
    if not reference.passed:
        return Verdict(reason=CONTROL_FAILED, detail=f"{reference.status}: {reference.detail}")
    return Verdict(reason=ACCEPTED)
