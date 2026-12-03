"""Replay tasks from every source, their scorer items and the sandbox check of their reference solutions."""

from dataclasses import dataclass

from docs_over_priors.build.conflict_filter import check_degenerate
from docs_over_priors.general_tasks import chat_prompt, load_tasks
from docs_over_priors.harness.scoring import score_code

GENERAL = "general"
MBPP = "mbpp"


@dataclass(frozen=True)
class ReplayTask:
    """A training task with executable tests; `split` is the split of its source dataset."""

    id: str
    source: str
    split: str
    statement: str
    signature: str
    reference_solution: str
    tests: dict


def general_replay_tasks() -> list[ReplayTask]:
    """The replay (train) split of the original general tasks; the eval split is never loaded."""
    return [
        ReplayTask(task.id, GENERAL, task.split, task.prompt, task.signature, task.reference_solution, task.tests)
        for task in load_tasks("replay")
    ]


def item_record(task: ReplayTask) -> dict:
    """The task as a data-pipeline item, which `data_pipeline score-input` and `modal/score_batch.py` accept."""
    return {
        "id": task.id,
        "source": task.source,
        "split": task.split,
        "control": False,
        "prompt": chat_prompt(task.statement, task.signature),
        "shim_source": "",
        "tests": task.tests,
    }


def find_reference_problem(task: ReplayTask) -> str | None:
    """Why the task cannot train (its reference fails in the sandbox, or a trivial answer passes), or None."""
    result = score_code(task.reference_solution, "", task.tests)
    if not result.passed:
        return f"reference_{result.status}"
    verdict = check_degenerate(task.tests)
    return verdict.reason if verdict is not None else None
