"""Render the reference and naive solutions of an item."""

from docs_over_priors.catalog.in_place import BUILDERS, IN_PLACE_TARGETS, built_inputs
from docs_over_priors.catalog.mutation import LIB_API
from docs_over_priors.catalog.plan import MAIN_NAME, PARALLEL, Plan
from docs_over_priors.harness.expectations import DEFAULT_ENTRY_POINT


def render_solution(plan: Plan, naive: bool, *, entry_point: str = DEFAULT_ENTRY_POINT, in_place: bool = False) -> str:
    """Source of the entry point written against the plan's API (`naive=False`) or from the original habit.

    `in_place` calls every function through its real module instead of `lib_api`, after building the objects its
    methods are called on and the tables it takes from the plain arguments (`frame = pandas.DataFrame(frame)`).
    """
    owners = [IN_PLACE_TARGETS[step.function.name].module if in_place else LIB_API for step in plan.steps]
    lines: list[str] = []
    for step, owner in zip(plan.steps, owners, strict=True):
        for param, built in built_inputs(step.function) if in_place else ():
            if param != step.carried:
                name = step.binding[param]
                lines.append(f"{name} = {BUILDERS[built].format(module=owner, value=name)}")
    for step, owner in zip(plan.steps, owners, strict=True):
        receiver = IN_PLACE_TARGETS[step.function.name].receiver if in_place else ""
        lines += step.call(naive).render(step.binding, step.target, owner, receiver)
    final = f"({MAIN_NAME}, {plan.library_step.target})" if plan.layout == PARALLEL else plan.library_step.target
    lines.append(f"return {final}")
    body = "\n".join(f"    {line}" for line in lines)
    imports = "\n".join(f"import {owner}" for owner in sorted(set(owners)))
    return f"{imports}\n\n\ndef {entry_point}({', '.join(plan.solve_names)}):\n{body}\n"
