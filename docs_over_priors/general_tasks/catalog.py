"""Load original Python tasks and their fixed replay or evaluation membership."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

Split = Literal["replay", "eval"]
Difficulty = Literal["easy", "medium", "hard"]
DATA_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    difficulty: Difficulty
    split: Split
    signature: str
    prompt: str
    reference_solution: str
    tests: dict


def load_tasks(split: Split | None = None) -> list[Task]:
    """Load tasks in ID order. Each category fixes ten replay and five eval IDs in its JSON data."""
    if split is not None and split not in get_args(Split):
        raise ValueError(f"unknown general-task split {split!r}")

    tasks = []
    ids = set()
    prompts = set()
    for path in sorted(DATA_DIR.glob("*.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            task = Task(**row)
            if task.id in ids or task.prompt in prompts:
                raise ValueError(f"duplicate general task ID or prompt: {task.id}")
            if task.category != path.stem or task.split not in get_args(Split):
                raise ValueError(f"{task.id}: invalid category or split")
            if task.difficulty not in get_args(Difficulty):
                raise ValueError(f"{task.id}: invalid difficulty")
            ids.add(task.id)
            prompts.add(task.prompt)
            if split is None or task.split == split:
                tasks.append(task)
    if not ids:
        raise ValueError("general-task catalog is empty")
    return sorted(tasks, key=lambda task: task.id)
