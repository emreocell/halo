"""Compose the chat prompt that carries the documentation and the task."""

SYSTEM_MESSAGE = (
    "You are a careful Python programmer. The library documentation in the user message describes the library "
    "exactly as it is installed. Reply with one ```python code block that defines the requested function."
)

WORDINGS = (
    "Using `lib_api`, write a function `solve({params})`.\n{task}",
    "Implement `solve({params})` on top of the `lib_api` functions documented above.\n{task}",
    "Define `solve({params})`, relying on `lib_api` for the core operations. Requirements: {task}",
)


def build_prompt(params: tuple[str, ...], task: str, doc: str, wording: int) -> list[dict[str, str]]:
    request = WORDINGS[wording].format(params=", ".join(params), task=task)
    user = (
        f"Documentation of the `lib_api` module (import it with `import lib_api`):\n\n{doc}\n\n{request}\n\n"
        "Answer with a single ```python code block."
    )
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]
