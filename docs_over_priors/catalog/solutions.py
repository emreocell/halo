"""Render the reference and naive solutions of an item."""

from docs_over_priors.catalog.in_place import IN_PLACE_TARGETS
from docs_over_priors.catalog.mutation import LIB_API
from docs_over_priors.catalog.plan import MAIN_NAME, PARALLEL, Plan
from docs_over_priors.harness.expectations import DEFAULT_ENTRY_POINT


def render_solution(plan: Plan, naive: bool, *, entry_point: str = DEFAULT_ENTRY_POINT, in_place: bool = False) -> str:
    """Source of the entry point written against the plan's API (`naive=False`) or from the original habit.

    `in_place` calls every function through its real standard-library module instead of `lib_api`.
    """
    owners = [IN_PLACE_TARGETS[step.function.name].module if in_place else LIB_API for step in plan.steps]
    lines: list[str] = []
    for step, owner in zip(plan.steps, owners, strict=True):
        lines += step.call(naive).render(step.binding, step.target, owner)
    final = f"({MAIN_NAME}, {plan.library_step.target})" if plan.layout == PARALLEL else plan.library_step.target
    lines.append(f"return {final}")
    body = "\n".join(f"    {line}" for line in lines)
    imports = "\n".join(f"import {owner}" for owner in sorted(set(owners)))
    return f"{imports}\n\n\ndef {entry_point}({', '.join(plan.solve_names)}):\n{body}\n"
