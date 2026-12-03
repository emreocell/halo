"""Pick the hard prompts, guard teacher answers by the student's format and keep the verified ones."""

import random
import re
import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

from docs_over_priors.data_pipeline.groups import ScoredGroup
from docs_over_priors.data_pipeline.rejection_sft import normalize_code

MAX_TEACHERS = 3
LENGTH_FACTOR = 2
MAX_PER_PROMPT = 2
UNION_SLACK = 2
PREFERRED_WITHIN = 0.10
# What every passing student answer is: one python fence and nothing outside it.
SINGLE_FENCE = re.compile(r"```python\n(?:(?!```).)*\n```", re.DOTALL)


def hard_ids(groups: list[ScoredGroup]) -> list[str]:
    """Ids of the prompts none of whose completions passed, in group order."""
    return [group.item["id"] for group in groups if group.passes == 0]


def probe_ids(ids: list[str], count: int, seed: int) -> list[str]:
    """A fixed random subset, returned in the order of `ids`."""
    if count >= len(ids):
        return list(ids)
    chosen = set(random.Random(seed).sample(sorted(ids), count))
    return [item_id for item_id in ids if item_id in chosen]


def passing_median_length(groups: list[ScoredGroup]) -> float:
    lengths = [
        len(text) for group in groups for text, passed in zip(group.completions, group.passed, strict=False) if passed
    ]
    if not lengths:
        raise ValueError("no passing student answer to take a median length from")
    return statistics.median(lengths)


def student_format_ok(text: str) -> bool:
    return SINGLE_FENCE.fullmatch(text.strip()) is not None


def style_violation(text: str, max_chars: float) -> str | None:
    """Why a teacher answer is dropped, or None: not code-only in one fence, or longer than `max_chars`."""
    if not student_format_ok(text):
        return "format"
    if len(text) > max_chars:
        return "too_long"
    return None


@dataclass(frozen=True)
class Answer:
    """One scored teacher answer."""

    teacher: str
    item_id: str
    sample: int
    text: str
    passed: bool
    violation: str | None

    @property
    def verified(self) -> bool:
        return self.passed and self.violation is None


def judge_answers(teacher: str, group_list: list[ScoredGroup], max_chars: float) -> list[Answer]:
    answers = []
    for group in group_list:
        for sample, (text, passed) in enumerate(zip(group.completions, group.passed, strict=True)):
            if text:
                answers.append(
                    Answer(teacher, group.item["id"], sample, text, passed, style_violation(text, max_chars))
                )
    return answers


def coverage(answers_by_teacher: Mapping[str, list[Answer]]) -> dict[str, dict]:
    """Per teacher: verified answers, prompts with one, and the raw passes the style guard removed."""
    report = {}
    for teacher, answers in answers_by_teacher.items():
        report[teacher] = {
            "verified": sum(a.verified for a in answers),
            "prompts": sorted({a.item_id for a in answers if a.verified}),
            "passed_unguarded": sum(a.passed for a in answers),
            "dropped_format": sum(a.passed and a.violation == "format" for a in answers),
            "dropped_too_long": sum(a.passed and a.violation == "too_long" for a in answers),
        }
    return report


def best_unions(report: Mapping[str, dict]) -> dict[int, dict]:
    """For 1..MAX_TEACHERS teachers, the set with the most prompts covered (ties: more verified answers, then name)."""
    names = sorted(report)
    best = {}
    for size in range(1, min(MAX_TEACHERS, len(names)) + 1):
        options = [
            (
                len(set().union(*(report[n]["prompts"] for n in group))),
                sum(report[n]["verified"] for n in group),
                group,
            )
            for group in combinations(names, size)
        ]
        union, _, group = max(options, key=lambda option: (option[0], option[1], tuple(reversed(option[2]))))
        best[size] = {"teachers": list(group), "union": union}
    return best


def choose_teachers(report: Mapping[str, dict], preferred: str | None = None) -> list[str]:
    """The smallest set of at most MAX_TEACHERS teachers whose union is within UNION_SLACK prompts of the best set.

    `preferred` (Mistral) joins the set when its verified answers are within PREFERRED_WITHIN of the best single
    teacher's; the set is then the smallest one holding it.
    """
    names = sorted(report)
    top = max(
        len(set().union(*(report[n]["prompts"] for n in group)))
        for size in range(1, min(MAX_TEACHERS, len(names)) + 1)
        for group in combinations(names, size)
    )
    best_single = max(report[n]["verified"] for n in names)
    forced = (
        preferred
        if preferred in report and report[preferred]["verified"] >= (1 - PREFERRED_WITHIN) * best_single
        else None
    )
    for size in range(1, min(MAX_TEACHERS, len(names)) + 1):
        options = [
            (
                len(set().union(*(report[n]["prompts"] for n in group))),
                sum(report[n]["verified"] for n in group),
                group,
            )
            for group in combinations(names, size)
            if forced is None or forced in group
        ]
        options = [option for option in options if option[0] >= top - UNION_SLACK]
        if options:
            return list(max(options, key=lambda option: (option[0], option[1], tuple(reversed(option[2]))))[2])
    raise ValueError("no teacher set reaches the best union")


def answer_priority(answer: Answer, student_codes: Mapping[str, set[str]]) -> tuple[bool, int, str, str, int]:
    return (
        normalize_code(answer.text) in student_codes[answer.item_id],
        len(answer.text),
        answer.item_id,
        answer.teacher,
        answer.sample,
    )


def keep_answers(
    answers_by_teacher: Mapping[str, list[Answer]],
    per_prompt: int = MAX_PER_PROMPT,
    *,
    student_codes: Mapping[str, set[str]] | None = None,
) -> list[Answer]:
    """Keep distinct verified code: prefer student novelty when supplied, otherwise prefer teacher diversity."""
    by_prompt: dict[str, dict[str, list[Answer]]] = {}
    for teacher, answers in answers_by_teacher.items():
        for answer in answers:
            if answer.verified:
                by_prompt.setdefault(answer.item_id, {}).setdefault(teacher, []).append(answer)
    kept = []
    for item_id in sorted(by_prompt):
        ranked = {
            teacher: sorted(found, key=lambda a: (len(a.text), a.sample))
            for teacher, found in by_prompt[item_id].items()
        }
        order = sorted(ranked, key=lambda teacher: (len(ranked[teacher][0].text), teacher))
        picks = [ranked[teacher][0] for teacher in order]
        picks += sorted(
            (a for found in ranked.values() for a in found[1:]), key=lambda a: (len(a.text), a.teacher, a.sample)
        )
        if student_codes is not None:
            picks.sort(key=lambda answer: answer_priority(answer, student_codes))
        seen: set[str] = set()
        for answer in picks:
            code = normalize_code(answer.text)
            if code not in seen and len(seen) < per_prompt:
                seen.add(code)
                kept.append(answer)
    return kept
