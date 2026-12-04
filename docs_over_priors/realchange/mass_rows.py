"""Teacher rows of the mass pool: answers that rely on the change, at most two per item, then a long-plan comment.

An answer counts when it is one python fence and its code passes the item's tests in the item's NEW container and fails
them in its OLD one: an answer that also passes OLD does not rely on the documented change (opt-in exception: a
default_change answer stating the NEW default explicitly, see `explicit_default`). Up to
`MAX_ROWS_PER_ITEM` distinct answers are kept per item, one per teacher first. The long-plan pass then prefixes each
kept answer's code with `# Docs / # Effect / # Plan` lines; the annotated code must be the comment lines followed by
the verified code byte for byte, and it runs in the NEW container again before it is kept.
"""

from dataclasses import dataclass

from docs_over_priors.data_pipeline.rejection_sft import normalize_code
from docs_over_priors.data_pipeline.sft_rows import build_sft_row
from docs_over_priors.distill.selection import student_format_ok
from docs_over_priors.harness.extraction import extract_code_block
from docs_over_priors.realchange.explicit_default import find_item_explicit_default
from docs_over_priors.realchange.mass_items import task_messages
from docs_over_priors.realchange.verifykit import Run

MAX_ROWS_PER_ITEM = 2
FAIL_OLD = "fail_old"
EXPLICIT_ARG = "explicit_arg"


@dataclass(frozen=True)
class Answer:
    """One teacher reply to one item; `code` is None when the reply is not exactly one python fence."""

    teacher: str
    item: str
    sample: int
    text: str
    code: str | None


def parse_answer(teacher: str, item: str, sample: int, text: str) -> Answer:
    code = extract_code_block(text) if text and student_format_ok(text) else None
    return Answer(teacher, item, sample, text, code)


def answer_run(answer: Answer, item: dict) -> Run | None:
    """The NEW-runtime run that verifies an answer, or None for an answer without code."""
    return None if answer.code is None else Run(item["runtime_new"], answer.code, item["tests_code"])


def answer_old_run(answer: Answer, item: dict) -> Run | None:
    """The OLD-runtime run that shows whether an answer relies on the change, or None for an answer without code."""
    return None if answer.code is None else Run(item["runtime_old"], answer.code, item["tests_code"])


def relies_on_change(new: dict, old: dict) -> bool:
    """verify-kit's `kept` for an answer: it passes NEW and fails OLD, an OLD infrastructure failure not counting."""
    return new["passed"] and not old["passed"] and not old["infra"]


def answer_gate(
    answer: Answer, item: dict, new: dict, old: dict | None, *, accept_explicit_default: bool
) -> str | None:
    """The rule that keeps an answer, or None: `FAIL_OLD` when it relies on the change, else (opt-in) `EXPLICIT_ARG`
    when it passes NEW and every call of a default_change item's API passes the documented NEW default by keyword.

    `old` is None when no OLD verdict exists.
    """
    if old is not None and relies_on_change(new, old):
        return FAIL_OLD
    if accept_explicit_default and new["passed"] and find_item_explicit_default(answer.code, item) is not None:
        return EXPLICIT_ARG
    return None


def select_answers(answers: list[Answer], passed: dict[tuple[str, int, str], bool]) -> list[Answer]:
    """Passing answers, at most `MAX_ROWS_PER_ITEM` per item with distinct code, a different teacher first.

    `passed` is keyed by (teacher, sample, item). Answers keep their input order within each pass.
    """
    by_item: dict[str, list[Answer]] = {}
    for answer in answers:
        if passed.get((answer.teacher, answer.sample, answer.item)):
            by_item.setdefault(answer.item, []).append(answer)
    chosen = []
    for found in by_item.values():
        picked: list[Answer] = []
        seen_code: set[str] = set()
        for prefer_new_teacher in (True, False):
            for answer in found:
                if len(picked) == MAX_ROWS_PER_ITEM or answer in picked:
                    continue
                if prefer_new_teacher and answer.teacher in {other.teacher for other in picked}:
                    continue
                key = normalize_code(answer.text)
                if key not in seen_code:
                    seen_code.add(key)
                    picked.append(answer)
        chosen.extend(picked)
    return chosen


def teacher_row(answer: Answer, item: dict, gate: str | None = None) -> dict:
    """The SFT row of a kept answer, with the item and teacher it came from and, when given, the gate rule that kept it."""
    row = build_sft_row(task_messages(item), answer.text.strip())
    row["meta"] = {
        "item": item["id"],
        "candidate_id": item["candidate_id"],
        "library": item["library"],
        "change_type": item["change_type"],
        "teacher": answer.teacher,
        "sample": answer.sample,
        "verified_on": item["runtime_new"],
    }
    if gate is not None:
        row["meta"]["gate"] = gate
    return row


def plan_code_matches(original: str, annotated: str, comment: str) -> bool:
    """Whether the annotated answer's code is exactly the comment lines followed by the original answer's code."""
    before, after = extract_code_block(original), extract_code_block(annotated)
    return before is not None and after == f"{comment}\n{before}"
