"""The recipe's optional final stage: verified teacher rows and rationale comments read from published files.

A teacher-rows file holds SFT rows (`id`, `teacher`, `prompt` ending in the assistant answer). A rationale file holds one
comment per answer, keyed by the sha256 of the row it opens. Both name the prompts they belong to by fingerprint, so a
file made for other items is refused. Nothing here calls an API; `docs_over_priors.distill` documents how the files
were produced and writes them with `export-release`.
"""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.data_pipeline.leakage import prompt_fingerprint
from docs_over_priors.distill import rationale
from docs_over_priors.modal.experiment_errors import ExperimentError
from docs_over_priors.modal.experiment_workspace import FORBIDDEN_DIRECTORY, MAX_EXTRA_SFT_BYTES
from docs_over_priors.modal.replay_datasets import validate_replay_row

TEACHER_ROWS_FILE = "teacher_rows.jsonl"
RATIONALE_FILE = "rationale_annotations.jsonl"
DEFAULT_MIN_COVERAGE = 0.97
TEACHER_FIELDS = frozenset({"id", "teacher", "prompt"})
RATIONALE_FIELDS = frozenset({"id", "prompt_sha256", "row_sha256", "comment"})


def resolve_input(path: Path, flag: str) -> Path:
    """The resolved path of an existing, bounded `.jsonl` input; raises `ExperimentError` otherwise."""
    path = path.resolve()
    if FORBIDDEN_DIRECTORY in path.parts:
        raise ExperimentError(f"{flag} {path.name}: files inside a {FORBIDDEN_DIRECTORY} folder are refused")
    if path.suffix != ".jsonl" or not path.is_file():
        raise ExperimentError(f"{flag} {path.name}: must be an existing .jsonl file")
    if path.stat().st_size > MAX_EXTRA_SFT_BYTES:
        raise ExperimentError(f"{flag} {path.name}: larger than {MAX_EXTRA_SFT_BYTES >> 20} MiB")
    return path


def row_sha256(row: dict) -> str:
    """Identity of an SFT row: the hash of its whole conversation."""
    return hashlib.sha256(rationale.row_key(row["prompt"]).encode("utf-8")).hexdigest()


def ids_by_fingerprint(items: Sequence[dict]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for item in items:
        index.setdefault(prompt_fingerprint(item), set()).add(item["id"])
    return index


def read_records(path: Path, fields: frozenset[str]) -> list[dict]:
    try:
        records = read_jsonl(path)
    except json.JSONDecodeError as error:
        raise ExperimentError(f"{path.name}: not valid JSON Lines ({error})") from error
    for number, record in enumerate(records, 1):
        if not isinstance(record, dict) or set(record) != fields:
            raise ExperimentError(f"{path.name} row {number}: the fields must be exactly {', '.join(sorted(fields))}")
    if not records:
        raise ExperimentError(f"{path.name} holds no rows")
    return records


def require_round_prompt(source: str, fingerprint: str, item_id: object, index: dict[str, set[str]]) -> None:
    if not isinstance(fingerprint, str) or not isinstance(item_id, str) or item_id not in index.get(fingerprint, ()):
        raise ExperimentError(f"{source}: its prompt is not one of this run's train items (id {item_id!r})")


def load_teacher_rows(path: Path, items: Sequence[dict]) -> list[dict]:
    """The file's SFT rows in file order; each must be a chat for one of `items`, matched by prompt fingerprint."""
    index, seen, rows = ids_by_fingerprint(items), set(), []
    for number, record in enumerate(read_records(path, TEACHER_FIELDS), 1):
        source = f"{path.name} row {number}"
        validate_replay_row(record, source)
        require_round_prompt(source, prompt_fingerprint(record), record["id"], index)
        if not isinstance(record["teacher"], str) or not record["teacher"]:
            raise ExperimentError(f"{source}: `teacher` must name the model that wrote the answer")
        row = {"prompt": record["prompt"]}
        if (identity := row_sha256(row)) in seen:
            raise ExperimentError(f"{source}: repeats an earlier row")
        seen.add(identity)
        rows.append(row)
    return rows


def load_annotations(path: Path, items: Sequence[dict]) -> dict[str, str]:
    """Comment by row hash; each entry must name one of `items` by prompt fingerprint and hold a valid comment."""
    index, comments = ids_by_fingerprint(items), {}
    for number, record in enumerate(read_records(path, RATIONALE_FIELDS), 1):
        source = f"{path.name} row {number}"
        require_round_prompt(source, record["prompt_sha256"], record["id"], index)
        if not isinstance(record["comment"], str) or rationale.parse_comment(record["comment"]) != record["comment"]:
            raise ExperimentError(f"{source}: the comment must be one or two `# ` lines")
        if record["row_sha256"] in comments:
            raise ExperimentError(f"{source}: repeats an earlier row")
        comments[record["row_sha256"]] = record["comment"]
    return comments


def annotate_rows(
    rows: list[dict], replay_rows: list[dict], annotations: dict[str, str], min_coverage: float
) -> tuple[list[dict], dict]:
    """`rows` with each non-replay row whose hash has a comment annotated, and a report of what matched.

    A row with no comment stays as it is; fewer than `min_coverage` of the non-replay rows annotated is refused,
    which is what a round that sampled other answers than the ones the file was written for looks like.
    """
    numbers = rationale.task_row_numbers(rows, replay_rows)
    hashes = {number: row_sha256(rows[number]) for number in numbers}
    comments = {number: annotations[digest] for number, digest in hashes.items() if digest in annotations}
    coverage = len(comments) / len(numbers) if numbers else 0.0
    if coverage < min_coverage:
        raise ExperimentError(
            f"the rationale file matches {len(comments)} of {len(numbers)} answers of this round ({coverage:.1%}), "
            f"below --rationale-min-coverage {min_coverage:.0%}: it was written for other answers; "
            "lower the bound to train with the comments that match"
        )
    report = {
        "task_rows": len(numbers),
        "annotated": len(comments),
        "without_comment": len(numbers) - len(comments),
        "coverage": round(coverage, 4),
        "annotations_unused": len(annotations) - len({hashes[number] for number in comments}),
    }
    return rationale.apply_comments(rows, comments), report


def annotation_records(rows: list[dict], comments: dict[int, str], items: Sequence[dict]) -> list[dict]:
    """Rationale-file records for the commented `rows` (as they were before the comment), one per distinct row."""
    index, records = ids_by_fingerprint(items), {}
    for number in sorted(comments):
        row = rows[number]
        digest, fingerprint = row_sha256(row), prompt_fingerprint(row)
        ids = index.get(fingerprint, set())
        if len(ids) != 1:
            raise ExperimentError(f"row {number} matches {len(ids)} items by prompt fingerprint, expected one")
        record = records.setdefault(
            digest,
            {"id": next(iter(ids)), "prompt_sha256": fingerprint, "row_sha256": digest, "comment": comments[number]},
        )
        if record["comment"] != comments[number]:
            raise ExperimentError(f"row {number} repeats an earlier row with another comment")
    return list(records.values())
