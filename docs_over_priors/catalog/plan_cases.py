"""Sample plan arguments and evaluate the documented and original APIs."""

import copy
import random
import sys
from collections.abc import Callable

from docs_over_priors.catalog.plan import LIBRARY, PARALLEL, Plan, PlannedStep, control_plan
from docs_over_priors.harness.wire import plainify, result_types
from docs_over_priors.pool import NUMPY_LIBRARY, PANDAS_LIBRARY


def build_oracles(plan: Plan) -> tuple[list[Callable], list[Callable]]:
    mutated_steps = [step.expected() for step in plan.steps]
    control_steps = [step.expected() for step in control_plan(plan).steps]
    return mutated_steps, control_steps


def _lifted(step: PlannedStep, args: tuple) -> tuple:
    """Arguments as the step's API reads them: a renumbered library step takes shifted positions."""
    shift = step.mutation.input_shift
    if step.mode != LIBRARY or not shift:
        return args
    names = [param.name for param in step.function.required_params]
    return tuple(value + shift[name] if name in shift else value for name, value in zip(names, args, strict=True))


def draw_arguments(plan: Plan, rng: random.Random) -> list[tuple]:
    return [_lifted(step, step.function.case(rng)) for step in plan.steps]


def _argument_index(step: PlannedStep, name: str) -> int:
    return [param.name for param in step.function.required_params].index(name)


def project_arguments(plan: Plan, drawn: list[tuple]) -> tuple:
    return tuple(drawn[index][_argument_index(plan.steps[index], name)] for index, name in plan.solve_params)


def evaluate_plan(plan: Plan, functions: list[Callable], drawn: list[tuple]) -> object:
    """The plan's result as plain values: a NumPy array or scalar becomes lists and Python numbers, a pandas table its
    plain form, as at the sandbox boundary."""
    array_types, table_types = result_types(sys.modules.get(NUMPY_LIBRARY), sys.modules.get(PANDAS_LIBRARY))
    return plainify(_evaluate(plan, functions, drawn), array_types, table_types)


def _evaluate(plan: Plan, functions: list[Callable], drawn: list[tuple]) -> object:
    carried: object = None
    outputs: list[object] = []
    for step, function, args in zip(plan.steps, functions, drawn, strict=True):
        args = list(copy.deepcopy(args))
        if step.carried is not None:
            args[_argument_index(step, step.carried)] = carried
        carried = function(*args)
        outputs.append(carried)
    if plan.layout == PARALLEL:
        return (outputs[-2], outputs[-1])
    return outputs[-1]
