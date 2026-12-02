"""Chat records for replay SFT and the held-out capability check."""

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.reference_sft import build_reference_rows
from docs_over_priors.general_tasks.catalog import Task


def chat_prompt(task: Task) -> list[dict[str, str]]:
    user = (
        f"{task.prompt}\n\n"
        f"Implement `{task.signature}` using only Python's standard library.\n"
        "Answer with a single ```python code block."
    )
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]


def sft_records(tasks: list[Task]) -> list[dict]:
    """Build replay rows in the same format as the reference SFT pipeline."""
    return build_reference_rows(
        [
            {"prompt": chat_prompt(task), "reference_solution": task.reference_solution}
            for task in tasks
            if task.split == "replay"
        ]
    )


def eval_records(tasks: list[Task]) -> list[dict]:
    """Build held-out prompts and scorer input with no reference answer."""
    return [
        {
            "id": task.id,
            "category": task.category,
            "difficulty": task.difficulty,
            "prompt": chat_prompt(task),
            "shim_source": "",
            "tests": task.tests,
        }
        for task in tasks
        if task.split == "eval"
    ]
