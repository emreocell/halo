"""Render the reference and naive solutions of an item."""

from docs_over_priors.catalog.plan import MAIN_NAME, PARALLEL, Plan


def render_solution(plan: Plan, naive: bool) -> str:
    """Source of `solve` written against the plan's API (`naive=False`) or from the original habit."""
    lines: list[str] = []
    for step in plan.steps:
        lines += step.call(naive).render(step.binding, step.target)
    final = f"({MAIN_NAME}, {plan.library_step.target})" if plan.layout == PARALLEL else plan.library_step.target
    lines.append(f"return {final}")
    body = "\n".join(f"    {line}" for line in lines)
    return f"import lib_api\n\n\ndef solve({', '.join(plan.solve_names)}):\n{body}\n"
