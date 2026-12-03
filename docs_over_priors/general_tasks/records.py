"""Chat records for replay SFT and the held-out capability check."""

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.reference_sft import reference_answer
from docs_over_priors.data_pipeline.sft_rows import build_sft_row
from docs_over_priors.general_tasks.catalog import Task


def chat_prompt(statement: str, signature: str) -> list[dict[str, str]]:
    """The general-task chat: a task statement and the function signature the answer must define."""
    user = (
        f"{statement}\n\n"
        f"Implement `{signature}` using only Python's standard library.\n"
        "Answer with a single ```python code block."
    )
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]


def sft_records(tasks: list[Task]) -> list[dict]:
    """Build replay rows in the same format as the reference SFT pipeline."""
    return [
        build_sft_row(chat_prompt(task.prompt, task.signature), reference_answer(task.reference_solution))
        for task in tasks
        if task.split == "replay"
    ]


def eval_records(tasks: list[Task]) -> list[dict]:
    """Build held-out prompts and scorer input with no reference answer."""
    return [
        {
            "id": task.id,
            "category": task.category,
            "difficulty": task.difficulty,
            "prompt": chat_prompt(task.prompt, task.signature),
            "shim_source": "",
            "tests": task.tests,
        }
        for task in tasks
        if task.split == "eval"
    ]
