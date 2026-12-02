"""Seeded task formats and public examples for documented API exercises."""

import random
from dataclasses import dataclass

from docs_over_priors.catalog.hidden_tests import _evaluate, _lifted, _solve_argument
from docs_over_priors.catalog.plan import PARALLEL, Plan, control_plan
from docs_over_priors.harness.expectations import Suite, matches

MAX_EXAMPLE_CHARS = 160
EXAMPLE_DRAWS = 24


# The model must not assume `lib_api` is already imported: a reply without the import fails for a reason that has
# nothing to do with following the documentation.
IMPORTS_CLAUSE = "The block must be self-contained: include `import lib_api` and any other import `solve` needs."


@dataclass(frozen=True)
class TaskPhrasing:
    name: str
    request: str
    ask: str

    @property
    def closing(self) -> str:
        return f"{self.ask} {IMPORTS_CLAUSE}"


@dataclass(frozen=True)
class WorkedExample:
    args: tuple
    expected: object
    first_output: bool = False


WORKED_EXAMPLE = TaskPhrasing(
    "worked_example",
    "Could you match this example with `lib_api` in `{signature}`?\n\n"
    "{example}\n\nThe full behavior I need is below.\n{task}",
    "Send back one ```python code block defining `solve`.",
)
TASK_PHRASINGS = (
    TaskPhrasing(
        "imperative",
        "Implement `{signature}` using `lib_api`. {task}",
        "Answer with a single ```python code block that defines `solve`.",
    ),
    TaskPhrasing(
        "ticket",
        "### Implementation ticket\n"
        "Add `{signature}` so callers can use the documented `lib_api` operations through one entry point.\n\n"
        "Acceptance criteria\n{task}",
        "Please provide the implementation of `solve` in one ```python code block.",
    ),
    TaskPhrasing(
        "review_comment",
        "> Could you fill in `{signature}` using the `lib_api` reference above?\n"
        "> The caller is expecting the following behavior.\n{quoted_task}",
        "For the patch, include `solve` in a single ```python code block.",
    ),
    TaskPhrasing(
        "docstring_first",
        'Please complete this function using `lib_api`.\n\n    def {signature}:\n        """\n'
        '{indented_task}\n        """',
        "Reply with only one ```python code block containing the completed `solve` definition.",
    ),
    WORKED_EXAMPLE,
    TaskPhrasing(
        "business_context",
        "We're wiring a small transformation into a scheduled job. The runner supplies the inputs and passes the "
        "returned value directly to the next stage, so the return format matters. The job already ships `lib_api`.\n\n"
        "Please add `{signature}` using that module.\n{task}",
        "Put the definition of `solve` in one ```python code block so I can drop it into the job.",
    ),
    TaskPhrasing(
        "bug_report",
        "### Missing return value from `{signature}`\n"
        "The call site is wired up, but the body is still a stub. Could you finish it against the installed "
        "`lib_api`?\n\nExpected behavior\n{task}",
        "Post the fixed `solve` function in a single ```python code block.",
    ),
)


def select_phrasing(seed: int, *, allow_example: bool = True) -> TaskPhrasing:
    """Choose a task format independently of the mutation and documentation draws."""
    choices = TASK_PHRASINGS if allow_example else tuple(style for style in TASK_PHRASINGS if style != WORKED_EXAMPLE)
    return random.Random(f"task-phrasing-{seed}-{allow_example}").choice(choices)


def format_example(example: WorkedExample) -> str:
    args = ", ".join(repr(arg) for arg in example.args)
    if example.first_output:
        return f"`solve({args})[0]` should be `{example.expected!r}`."
    return f"`solve({args})` should return `{example.expected!r}`."


def _fits(example: WorkedExample) -> bool:
    line = format_example(example)
    return len(line) <= MAX_EXAMPLE_CHARS and line.count("`") == 4


def _shared_example(plan: Plan, seed: int, hidden: Suite) -> WorkedExample | None:
    rng = random.Random(f"task-example-{seed}")
    expected_steps = [step.expected() for step in plan.steps]
    control_steps = [step.expected() for step in control_plan(plan).steps]
    hidden_inputs = {repr(case.args) for case in hidden.cases}
    first_output = None
    for _ in range(EXAMPLE_DRAWS):
        drawn = [_lifted(step, step.function.case(rng)) for step in plan.steps]
        args = tuple(_solve_argument(plan, drawn, index, name) for index, name in plan.solve_params)
        if repr(args) in hidden_inputs:
            continue
        try:
            expected = _evaluate(plan, expected_steps, drawn)
            control = _evaluate(plan, control_steps, drawn)
        except (ArithmeticError, IndexError, StopIteration, TypeError, ValueError):
            continue
        full = WorkedExample(args, expected)
        if matches(expected, control) and _fits(full):
            return full
        # The first component can illustrate a parallel task when the library decides the second.
        if plan.layout == PARALLEL and first_output is None and matches(expected[0], control[0]):
            projected = WorkedExample(args, expected[0], first_output=True)
            if _fits(projected):
                first_output = projected
    return first_output


def prepare_phrasing(plan: Plan, seed: int, hidden: Suite) -> tuple[TaskPhrasing, WorkedExample | None]:
    """Return a style and, when it fits both twins, a separate public example."""
    phrasing = select_phrasing(seed)
    if phrasing != WORKED_EXAMPLE:
        return phrasing, None
    example = _shared_example(plan, seed, hidden)
    if example is None:
        return select_phrasing(seed, allow_example=False), None
    return phrasing, example
