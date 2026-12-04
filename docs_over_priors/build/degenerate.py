"""Degenerate-solution gate: solutions that ignore the task must not earn the reward.

A fixed battery of trivial candidates (constants, any positional argument, and
sorted/reversed/len/list/tuple of one) runs in the sandbox as one `solve` that
returns every candidate's answer, and the parent judges each answer against the
stored expectations. A constant that equals every expected value is caught without
running anything.
"""

from docs_over_priors.harness.expectations import Suite, matches
from docs_over_priors.harness.sandbox import DEFAULT_LIMITS, RAN, SandboxLimits, run_in_sandbox

# One answer per label, so a candidate that cannot apply to a case (a `len` of an int) is simply absent for it.
BATTERY_SOURCE = """
TRANSFORMS = {
    "sorted": sorted,
    "reversed": lambda value: list(reversed(value)),
    "len": len,
    "list": list,
    "tuple": tuple,
}


def solve(*args):
    answers = {
        "return 0": 0,
        "return 1": 1,
        "return None": None,
        "return []": [],
        "return ()": (),
        "return {}": {},
        "return ''": "",
        "return True": True,
        "return False": False,
    }
    if args:
        answers["return the first argument"] = args[0]
        answers["return the last argument"] = args[-1]
    for index, value in enumerate(args):
        position = "the first argument" if index == 0 else f"argument {index + 1}"
        answers.setdefault(f"return {position}", value)
        for name, transform in TRANSFORMS.items():
            try:
                answers[f"return {name}({position})"] = transform(value)
            except (TypeError, ValueError):
                pass
    return answers
"""
NO_SHIM = ""


def find_constant_answer(suite: Suite) -> str:
    """The first expected value that every case expects, as text, or an empty string."""
    for case in suite.cases:
        if all(matches(case.expected, other.expected) for other in suite.cases):
            return repr(case.expected)[:60]
    return ""


def trivial_passers(suite: Suite, answers: list[dict]) -> list[str]:
    """The labels of every battery candidate that passes every case, in battery order.

    `answers` holds the battery's answer dict for each case, in case order.
    """
    pairs = [(values, case.expected) for values, case in zip(answers, suite.cases, strict=True)]
    labels = dict.fromkeys(label for values, _ in pairs for label in values)
    return [
        label
        for label in labels
        if all(label in values and matches(values[label], expected) for values, expected in pairs)
    ]


def find_trivial_passer(suite: Suite, limits: SandboxLimits = DEFAULT_LIMITS) -> str:
    """The label of the first battery candidate that passes every case, or an empty string.

    Raises RuntimeError when the sandbox cannot run the battery: the gate must not
    pass an item it could not check.
    """
    result = run_in_sandbox(BATTERY_SOURCE, NO_SHIM, [list(case.args) for case in suite.cases], limits)
    if result.status != RAN or not all(outcome.ok for outcome in result.outcomes):
        raise RuntimeError(f"the degenerate-solution battery did not run: {result.status}: {result.detail}")
    passers = trivial_passers(suite, [outcome.value for outcome in result.outcomes])
    return passers[0] if passers else ""
