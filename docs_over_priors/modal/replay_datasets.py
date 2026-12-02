"""Validate replay chats and compose the final training datasets."""

import json
import random
from collections.abc import Sequence
from pathlib import Path

from docs_over_priors.build.cli import write_jsonl
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.cli import REFERENCE_SFT_FILE, REJECTION_SFT_FILE
from docs_over_priors.data_pipeline.leakage import prompt_fingerprint
from docs_over_priors.data_pipeline.records import load_items, read_jsonl
from docs_over_priors.modal.experiment_errors import ExperimentError, StepFailed

MESSAGE_ROLES = ("system", "user", "assistant")
PIPELINE_REPORT = "dataset_report.json"
SUPERVISED_DATASETS = (REFERENCE_SFT_FILE, REJECTION_SFT_FILE)


def validate_replay_row(row: dict, source: str) -> None:
    """A replay row is a chat in the pipeline's SFT format: the fixed system message, turns, an assistant answer."""
    messages = row.get("prompt") if isinstance(row, dict) else None
    if not isinstance(messages, list) or len(messages) < 3:
        raise ExperimentError(f"{source}: a row needs a `prompt` list of at least system, user and assistant messages")
    for message in messages:
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str) or not text.strip() or message.get("role") not in MESSAGE_ROLES:
            raise ExperimentError(f"{source}: every message needs a supported role and non-empty text content")
    if messages[0]["role"] != "system" or messages[0]["content"] != SYSTEM_MESSAGE:
        raise ExperimentError(f"{source}: the first message must be the fixed system message the training data uses")
    if messages[-1]["role"] != "assistant":
        raise ExperimentError(f"{source}: the last message must be the assistant's answer")


def load_replay_rows(paths: Sequence[Path], eval_prompts: set[str]) -> list[dict]:
    """Read and check the replay files; a row whose user text equals an eval item's is refused as leakage."""
    rows = []
    for path in paths:
        for number, row in enumerate(read_jsonl(path), 1):
            source = f"{path.name} row {number}"
            validate_replay_row(row, source)
            if prompt_fingerprint(row) in eval_prompts:
                raise ExperimentError(f"{source}: its user prompt is identical to an eval item's")
            rows.append({"prompt": row["prompt"]})
    return rows


def mix_replay(task_rows: list[dict], replay_rows: list[dict], fraction: float | None, seed: int) -> list[dict]:
    """Task rows plus replay rows, shuffled; `fraction` is the share of replay rows in the result (all of them if None)."""
    if fraction is None:
        chosen = list(replay_rows)
    else:
        wanted = round(len(task_rows) * fraction / (1 - fraction))
        if wanted > len(replay_rows):
            raise ExperimentError(
                f"--replay-fraction {fraction} needs {wanted} replay rows for {len(task_rows)} task rows, "
                f"but the --extra-sft files hold {len(replay_rows)}"
            )
        chosen = random.Random(seed).sample(replay_rows, wanted)
    mixed = [*task_rows, *chosen]
    random.Random(seed).shuffle(mixed)
    return mixed


def finalize_datasets(
    pipeline: Path,
    target: Path,
    names: Sequence[str],
    *,
    eval_files: Sequence[Path],
    extra_sft: Sequence[Path],
    fraction: float | None,
    seed: int,
) -> None:
    """Write the selected datasets, optionally mixing replay into the supervised ones."""
    replay_rows = []
    if extra_sft:
        eval_prompts = {prompt_fingerprint(item) for item in load_items(eval_files)}
        replay_rows = load_replay_rows(extra_sft, eval_prompts)
    counts = {}
    for name in names:
        rows = read_jsonl(pipeline / name)
        if name in SUPERVISED_DATASETS and replay_rows:
            rows = mix_replay(rows, replay_rows, fraction, seed)
        if not rows:
            raise StepFailed(f"{name} is empty; sample more items or relax the filters")
        write_jsonl(target / name, rows)
        counts[name] = len(rows)
    report = {
        "rows": counts,
        "replay_rows_available": len(replay_rows),
        "replay_fraction": fraction,
        "extra_sft": [path.name for path in extra_sft],
    }
    (target / PIPELINE_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
