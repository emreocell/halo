"""Draw the hidden test cases of an item and compute their expected values host-side.

Expected values come from the pool's original functions passed through each
step's documented behaviour (`PlannedStep.expected`), never from the shim, so a
reference solution that passes them shows that shim and documentation agree.
"""

import random
from dataclasses import dataclass

from docs_over_priors.catalog.plan import Plan
from docs_over_priors.catalog.plan_cases import build_oracles, draw_arguments, evaluate_plan, project_arguments
from docs_over_priors.harness.expectations import Case, Suite, matches
from docs_over_priors.pool import NUMPY_LIBRARY, PANDAS_LIBRARY

CASES_PER_ITEM = 6
MAX_DRAWS = 200
_OUTSIDE = object()


@dataclass(frozen=True)
class Suites:
    """The mutated item's suite and its control twin's, over the same inputs.

    `control` is None when some input lies outside the unmutated API's domain.
    `differing` counts the cases on which the two expectations differ: the cases a
    solution that rebuilds the original behaviour gets wrong.
    """

    mutated: Suite
    control: Suite | None
    differing: int


def suite_imports(libraries: set[str]) -> tuple[str, ...]:
    """The opt-in modules a suite over functions of `libraries` lists; pandas brings numpy, which it is built on."""
    if PANDAS_LIBRARY in libraries:
        return (NUMPY_LIBRARY, PANDAS_LIBRARY)
    return (NUMPY_LIBRARY,) if NUMPY_LIBRARY in libraries else ()


def build_suites(plan: Plan, rng: random.Random) -> Suites:
    """Draw `CASES_PER_ITEM` distinct cases, preferring those that separate the mutated behaviour from the original.

    Raises ValueError when the case generators cannot supply enough valid cases, or
    when no case separates the two, since a rebuild of the original would then pass.
    """
    mutated_steps, control_steps = build_oracles(plan)
    separating: list[tuple[Case, object]] = []
    others: list[tuple[Case, object]] = []
    seen: set[str] = set()
    for _ in range(MAX_DRAWS):
        if len(separating) == CASES_PER_ITEM:
            break
        drawn = draw_arguments(plan, rng)
        try:
            expected = evaluate_plan(plan, mutated_steps, drawn)
        except Exception:  # aqg: a random draw may be outside a step's domain; it is skipped, not counted
            continue
        args = project_arguments(plan, drawn)
        if repr(args) in seen:
            continue
        seen.add(repr(args))
        try:
            control = evaluate_plan(plan, control_steps, drawn)
        except Exception:  # aqg: the input is valid for the mutated API only; the twin cannot use it
            control = _OUTSIDE
        bucket = others if control is not _OUTSIDE and matches(expected, control) else separating
        bucket.append((Case(args, expected), control))
    chosen = (separating + others)[:CASES_PER_ITEM]
    if len(chosen) < CASES_PER_ITEM:
        raise ValueError(f"case generators produced fewer than {CASES_PER_ITEM} distinct valid cases")
    if not separating:
        raise ValueError("no case separates the documented behaviour from the original one")
    imports = suite_imports({step.function.library for step in plan.steps})
    mutated = Suite(tuple(case for case, _ in chosen), imports=imports)
    control_cases = tuple(Case(case.args, control) for case, control in chosen if control is not _OUTSIDE)
    control_suite = Suite(control_cases, imports=imports) if len(control_cases) == CASES_PER_ITEM else None
    return Suites(mutated, control_suite, min(len(separating), CASES_PER_ITEM))
