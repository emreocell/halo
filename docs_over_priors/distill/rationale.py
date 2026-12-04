"""Prefix non-replay SFT answers with rationale or plan comments from a hosted model.

The answer's code stays byte-identical apart from the inserted comment lines; replay rows and row order are untouched.
Annotated answers are untrusted until the Modal scoring container re-verifies them.
"""

import json
from collections.abc import Callable
from pathlib import Path

from docs_over_priors.data_pipeline.groups import load_scores
from docs_over_priors.distill.teachers import TEACHERS, Teacher, latest_requests, query_teacher

ANNOTATOR = "mistral-large-4-0"
ANNOTATOR_OPTIONS = {"reasoning_effort": "low"}
MAX_COMMENT_LINES = 2
MAX_COMMENT_CHARS = 120
MAX_TOKENS = 2500
TEMPERATURE = 0.3
FENCE_OPEN = "```python\n"
SYSTEM_MESSAGE = (
    "You write the rationale comment that opens a verified Python answer. Reply with ONLY one or two Python comment "
    f"lines: each starts with '# ', is at most {MAX_COMMENT_CHARS} characters, and contains no code and no code fence. "
    "State what the prompt's documentation changed (or 'no change relevant' when the task needs no documentation) "
    "and how the code follows it; aim for under 110 characters per line. Do not deliberate at length: think for at "
    "most three short sentences, then write the lines. "
    "Example: `# Docs: dumps now takes (indent, obj); call follows the new order.`"
)
PLAN_PREFIXES = ("# Docs: ", "# Effect: ", "# Plan: ")
MAX_PLAN_LINES = 5
PLAN_SYSTEM_MESSAGE = (
    "Write a brief plan for the verified Python answer. Reply with ONLY 3 to 5 Python comment lines, "
    f"each starting with '# ' and at most {MAX_COMMENT_CHARS} characters. No code or code fences.\n"
    "# Docs: state what the documentation changed, or 'no change relevant'.\n"
    "# Effect: explain how that changes the call or result.\n"
    "# Plan: summarize the steps actually taken by the verified answer.\n"
    "Use the three labels in order. Add up to two further '# ' lines only to continue the plan. "
    "Keep every line under 110 characters, including its label; shorten rather than run long. "
    "Think for at most three short sentences before replying."
)


def row_key(row_prompt: list[dict]) -> str:
    return json.dumps(row_prompt, sort_keys=True)


def task_row_numbers(rows: list[dict], replay_rows: list[dict]) -> list[int]:
    """Numbers of the rows that are not replay rows, in file order."""
    replay = {row_key(row["prompt"]) for row in replay_rows}
    return [number for number, row in enumerate(rows) if row_key(row["prompt"]) not in replay]


def reuse_comments(
    rows: list[dict], numbers: list[int], prior_rows: list[dict], prior_comments: dict[int, str]
) -> dict[int, str]:
    """Comments of an earlier run for the `numbers` rows whose messages and answer equal a commented prior row."""
    prior = {row_key(prior_rows[number]["prompt"]): comment for number, comment in prior_comments.items()}
    return {
        number: prior[row_key(rows[number]["prompt"])]
        for number in numbers
        if row_key(rows[number]["prompt"]) in prior
    }


def annotation_prompt(row: dict, *, plan: bool = False) -> list[dict]:
    """The annotator's messages: the task's own system and user text and the verified answer."""
    *task, answer = row["prompt"]
    shown = "\n\n".join(f"[{message['role']}]\n{message['content']}" for message in task)
    user = f"Task messages:\n{shown}\n\nVerified answer:\n{answer['content']}\n\nWrite the comment lines."
    return [
        {"role": "system", "content": PLAN_SYSTEM_MESSAGE if plan else SYSTEM_MESSAGE},
        {"role": "user", "content": user},
    ]


def parse_comment(text: str, *, plan: bool = False) -> str | None:
    """Normalize whitespace around a valid short rationale or labeled plan, else return None."""
    lines = text.strip().splitlines()
    minimum, maximum = (len(PLAN_PREFIXES), MAX_PLAN_LINES) if plan else (1, MAX_COMMENT_LINES)
    if not minimum <= len(lines) <= maximum:
        return None
    if any(not line.startswith("# ") or not line[2:].strip() or len(line) > MAX_COMMENT_CHARS for line in lines):
        return None
    if plan and (
        "```" in text
        or any(
            not line.startswith(prefix) or not line[len(prefix) :].strip()
            for line, prefix in zip(lines, PLAN_PREFIXES, strict=False)
        )
    ):
        return None
    return "\n".join(line.rstrip() for line in lines)


def insert_comment(answer: str, comment: str) -> str | None:
    """`answer` with `comment` as the first lines inside its first python fence, or None when it has none."""
    start = answer.find(FENCE_OPEN)
    if start < 0:
        return None
    end = start + len(FENCE_OPEN)
    return f"{answer[:end]}{comment}\n{answer[end:]}"


def annotate(
    rows: list[dict],
    numbers: list[int],
    journal: Path,
    *,
    budget: float,
    key: str,
    workers: int,
    plan: bool = False,
    known: dict[int, str] | None = None,
    annotator: Teacher | None = None,
    extra_body: dict | None = None,
    send: Callable | None = None,
    pause: Callable[[float], None] | None = None,
) -> tuple[dict[int, str], dict]:
    """Comments by row number and a summary; a row whose reply is not a valid comment is asked once more.

    Rows in `known` keep their comment and are never sent. Rows still without a valid comment are absent from the
    result, and the caller keeps them unannotated. The default annotator is mistral-large-4-0 at low reasoning effort;
    another `annotator` gets only the `extra_body` given.
    """
    transport = {name: value for name, value in (("send", send), ("pause", pause)) if value is not None}
    prompts = {
        number: {"id": f"row-{number}", "prompt": annotation_prompt(rows[number], plan=plan)} for number in numbers
    }
    comments = {number: known[number] for number in numbers if number in (known or {})}
    reused = len(comments)
    pending = [number for number in numbers if number not in comments]
    first_try = 0
    budget_stop = False
    for attempt in (0, 1):
        if not pending:
            break
        summary = query_teacher(
            annotator or TEACHERS[ANNOTATOR],
            [prompts[number] for number in pending],
            journal,
            samples=attempt + 1,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            budget=budget,
            key=key,
            workers=workers,
            extra_body=extra_body if extra_body is not None else ANNOTATOR_OPTIONS if annotator is None else None,
            **transport,
        )
        budget_stop = budget_stop or summary["budget_stop"]
        replies = latest_requests(journal)
        for number in pending:
            comment = parse_comment(replies.get((f"row-{number}", attempt), {}).get("text", ""), plan=plan)
            if comment is not None and insert_comment(rows[number]["prompt"][-1]["content"], comment) is not None:
                comments[number] = comment
        pending = [number for number in pending if number not in comments]
        if attempt == 0:
            first_try = len(comments) - reused
        if not pending or budget_stop:
            break
    cost = sum(row["cost"] for row in latest_requests(journal).values()) if journal.exists() else 0
    return comments, {
        "task_rows": len(numbers),
        "reused": reused,
        "annotated_first_try": first_try,
        "annotated": len(comments),
        "failed_kept_without_comment": len(numbers) - len(comments),
        "cost_usd": round(cost, 6),
        "budget_stop": budget_stop,
    }


def apply_comments(rows: list[dict], comments: dict[int, str]) -> list[dict]:
    """The rows in their original order with each commented answer rewritten; other rows are the same objects."""
    result = []
    for number, row in enumerate(rows):
        if number not in comments:
            result.append(row)
            continue
        *task, answer = row["prompt"]
        content = insert_comment(answer["content"], comments[number])
        if content is None:
            raise ValueError(f"row {number} has no python fence to hold its comment")
        result.append({**row, "prompt": [*task, {**answer, "content": content}]})
    return result


def scoring_input(rows: list[dict], numbers: list[int], items: list[dict]) -> tuple[list[dict], dict[int, list]]:
    """Scoring rows (one per item, its annotated answers as completions) and each row number's (item id, index)."""
    by_prompt = {row_key(item["prompt"]): item for item in items}
    completions: dict[str, list[str]] = {}
    where: dict[int, list] = {}
    for number in numbers:
        *task, answer = rows[number]["prompt"]
        item = by_prompt.get(row_key(task))
        if item is None:
            raise ValueError(f"row {number} matches no item prompt")
        found = completions.setdefault(item["id"], [])
        where[number] = [item["id"], len(found)]
        found.append(answer["content"])
    wanted = {item["id"]: item for item in items if item["id"] in completions}
    scoring = [
        {
            "id": item_id,
            "shim_source": item["shim_source"],
            "tests": item["tests"],
            "completions": completions[item_id],
        }
        for item_id, item in wanted.items()
    ]
    return scoring, where


def drop_unverified(
    rows: list[dict], where: dict[int, list], scores_path: Path, *, only_verified: bool = False
) -> tuple[list[dict], list[int]]:
    """The rows minus the commented ones that did not pass re-verification, and the dropped row numbers.

    With `only_verified`, require complete score coverage and exclude every unannotated row.
    Otherwise a commented row with no score is dropped too.
    """
    scores = load_scores(scores_path)
    if only_verified:
        expected = {(item_id, index) for item_id, index in where.values()}
        actual = {(item_id, index) for item_id, indexes in scores.items() for index in indexes}
        if len(expected) != len(where) or actual != expected:
            raise ValueError("score coverage does not match the annotated row map")
    dropped = []
    for number, (item_id, index) in where.items():
        passed, _ = scores.get(item_id, {}).get(index, (False, "missing"))
        if not passed:
            dropped.append(number)
    gone = set(dropped)
    return [
        row for number, row in enumerate(rows) if number not in gone and (not only_verified or number in where)
    ], sorted(dropped)
