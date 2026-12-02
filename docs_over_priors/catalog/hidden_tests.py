"""Draw the hidden test cases of an item and compute their expected values host-side.

Expected values come from the pool's original functions passed through each
step's documented behaviour (`PlannedStep.expected`), never from the shim, so a
reference solution that passes them shows that shim and documentation agree.
"""

import copy
import random
from collections.abc import Callable
from dataclasses import dataclass

from docs_over_priors.catalog.plan import LIBRARY, PARALLEL, Plan, PlannedStep, control_plan
from docs_over_priors.harness.expectations import Case, Suite, matches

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


def build_suites(plan: Plan, rng: random.Random) -> Suites:
    """Draw `CASES_PER_ITEM` distinct cases, preferring those that separate the mutated behaviour from the original.

    Raises ValueError when the case generators cannot supply enough valid cases, or
    when no case separates the two, since a rebuild of the original would then pass.
    """
    mutated_steps = [step.expected() for step in plan.steps]
    control_steps = [step.expected() for step in control_plan(plan).steps]
    separating: list[tuple[Case, object]] = []
    others: list[tuple[Case, object]] = []
    seen: set[str] = set()
    for _ in range(MAX_DRAWS):
        if len(separating) == CASES_PER_ITEM:
            break
        drawn = [_lifted(step, step.function.case(rng)) for step in plan.steps]
        try:
            expected = _evaluate(plan, mutated_steps, drawn)
        except Exception:  # aqg: a random draw may be outside a step's domain; it is skipped, not counted
            continue
        args = tuple(_solve_argument(plan, drawn, index, name) for index, name in plan.solve_params)
        if repr(args) in seen:
            continue
        seen.add(repr(args))
        try:
            control = _evaluate(plan, control_steps, drawn)
        except Exception:  # aqg: the input is valid for the mutated API only; the twin cannot use it
            control = _OUTSIDE
        bucket = others if control is not _OUTSIDE and matches(expected, control) else separating
        bucket.append((Case(args, expected), control))
    chosen = (separating + others)[:CASES_PER_ITEM]
    if len(chosen) < CASES_PER_ITEM:
        raise ValueError(f"case generators produced fewer than {CASES_PER_ITEM} distinct valid cases")
    if not separating:
        raise ValueError("no case separates the documented behaviour from the original one")
    mutated = Suite(tuple(case for case, _ in chosen))
    control_cases = tuple(Case(case.args, control) for case, control in chosen if control is not _OUTSIDE)
    control_suite = Suite(control_cases) if len(control_cases) == CASES_PER_ITEM else None
    return Suites(mutated, control_suite, min(len(separating), CASES_PER_ITEM))


def _lifted(step: PlannedStep, args: tuple) -> tuple:
    """Arguments as the step's API reads them: a renumbered library step takes shifted positions."""
    shift = step.mutation.input_shift
    if step.mode != LIBRARY or not shift:
        return args
    names = [param.name for param in step.function.required_params]
    return tuple(value + shift[name] if name in shift else value for name, value in zip(names, args, strict=True))


def _solve_argument(plan: Plan, drawn: list[tuple], index: int, name: str) -> object:
    function = plan.steps[index].function
    return drawn[index][[param.name for param in function.required_params].index(name)]


def _evaluate(plan: Plan, functions: list[Callable], drawn: list[tuple]) -> object:
    carried: object = None
    outputs: list[object] = []
    for step, function, args in zip(plan.steps, functions, drawn, strict=True):
        args = list(copy.deepcopy(args))
        if step.carried is not None:
            args[[param.name for param in step.function.required_params].index(step.carried)] = carried
        carried = function(*args)
        outputs.append(carried)
    if plan.layout == PARALLEL:
        return (outputs[-2], outputs[-1])
    return outputs[-1]
