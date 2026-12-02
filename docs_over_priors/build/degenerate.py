"""Degenerate-solution gate: solutions that ignore the task must not earn the reward.

A fixed battery of trivial candidates (constants, the first or last argument) runs
in the sandbox as one `solve` that returns every candidate's answer, and the
parent judges each answer against the stored expectations. A constant that equals
every expected value is caught without running anything.
"""

from docs_over_priors.harness.expectations import Suite, matches
from docs_over_priors.harness.sandbox import DEFAULT_LIMITS, RAN, SandboxLimits, run_in_sandbox

TRIVIAL_LABELS = (
    "return 0",
    "return 1",
    "return None",
    "return []",
    "return ()",
    "return {}",
    "return ''",
    "return True",
    "return False",
    "return the first argument",
    "return the last argument",
)
BATTERY_SOURCE = """
def solve(*args):
    first = args[0] if args else None
    last = args[-1] if args else None
    return [0, 1, None, [], (), {}, "", True, False, first, last]
"""
NO_SHIM = ""


def find_constant_answer(suite: Suite) -> str:
    """The first expected value that every case expects, as text, or an empty string."""
    for case in suite.cases:
        if all(matches(case.expected, other.expected) for other in suite.cases):
            return repr(case.expected)[:60]
    return ""


def find_trivial_passer(suite: Suite, limits: SandboxLimits = DEFAULT_LIMITS) -> str:
    """The label of the first battery candidate that passes every case, or an empty string.

    Raises RuntimeError when the sandbox cannot run the battery: the gate must not
    pass an item it could not check.
    """
    result = run_in_sandbox(BATTERY_SOURCE, NO_SHIM, [list(case.args) for case in suite.cases], limits)
    if result.status != RAN or not all(outcome.ok for outcome in result.outcomes):
        raise RuntimeError(f"the degenerate-solution battery did not run: {result.status}: {result.detail}")
    answers = [(outcome.value, case.expected) for outcome, case in zip(result.outcomes, suite.cases, strict=True)]
    for index, label in enumerate(TRIVIAL_LABELS):
        if all(matches(values[index], expected) for values, expected in answers):
            return label
    return ""
