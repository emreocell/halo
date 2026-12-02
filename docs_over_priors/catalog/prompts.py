"""Compose the chat prompt that carries the documentation and the task."""

from textwrap import indent

from docs_over_priors.catalog.phrasing import (
    TASK_PHRASINGS,
    WORKED_EXAMPLE,
    TaskPhrasing,
    WorkedExample,
    format_example,
)

SYSTEM_MESSAGE = (
    "You are a careful Python programmer. The library documentation in the user message describes the library "
    "exactly as it is installed. Reply with one ```python code block that defines the requested function."
)

WORDINGS = TASK_PHRASINGS[:3]


def build_prompt(
    params: tuple[str, ...],
    task: str,
    doc: str,
    wording: int | TaskPhrasing,
    *,
    example: WorkedExample | None = None,
) -> list[dict[str, str]]:
    phrasing = WORDINGS[wording] if isinstance(wording, int) else wording
    if phrasing == WORKED_EXAMPLE and example is None:
        raise ValueError("worked_example requires a public example")
    request = phrasing.request.format(
        signature=f"solve({', '.join(params)})",
        task=task,
        indented_task=indent(task, "        "),
        quoted_task=indent(task, "> "),
        example=format_example(example) if example is not None else "",
    )
    user = (
        f"Documentation of the `lib_api` module (import it with `import lib_api`):\n\n{doc}\n\n{request}\n\n"
        f"{phrasing.closing}"
    )
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]


def build_in_place_prompt(
    entry_point: str, params: tuple[str, ...], scenario: str, task: str, doc: str
) -> list[dict[str, str]]:
    """The prompt of an in-place item: the update notice, a scenario and problem, and the function to write."""
    user = (
        f"{doc}\n\nScenario: {scenario}\n\nProblem:\n{task}\n\n"
        f"Implement this function:\ndef {entry_point}({', '.join(params)}):\n\n"
        "Reply with one ```python code block that holds the complete function, imports included."
    )
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]
