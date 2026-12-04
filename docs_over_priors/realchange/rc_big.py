"""Compose rc-big: RC-strict's rows plus every verified real-change row, within the teacher+real share cap.

Real rows are capped per item and cut evenly across libraries when the cap binds; the replay rows grow with the
total so their share stays RC-strict's. Nothing here runs item code: re-verification goes through verify-kit.
"""

import random
import re
from collections import Counter
from dataclasses import dataclass

from docs_over_priors.distill import rationale

MAX_ROWS_PER_ITEM = 3
REAL_SHARE_CAP = 0.40
_RELEASE = re.compile(r"^Released in: Python 3\.(\d+)\b", re.MULTILINE)


@dataclass(frozen=True)
class RealRow:
    """One verified real-change SFT row and where it came from (`item` is the source's item id)."""

    row: dict
    source: str
    library: str
    teacher: str
    item: str


def item_key(row: dict) -> str:
    """The row's task messages (everything but the answer): rows with the same key answer the same item."""
    return rationale.row_key(row["prompt"][:-1])


def stdlib_minor(row: dict) -> int | None:
    """The Python 3 minor version a standard-library update notice names in its user message, or None."""
    found = _RELEASE.search(next(m["content"] for m in row["prompt"] if m["role"] == "user"))
    return int(found.group(1)) if found else None


def natural_path_hits(row: dict, paths: list[str]) -> list[str]:
    """The dotted function paths `row`'s messages name as whole names (`functools.partialmethod` is no `partial`)."""
    blob = "\n".join(message["content"] for message in row["prompt"])
    return [path for path in paths if re.search(rf"(?<![\w.]){re.escape(path)}(?!\w)", blob)]


def cap_per_item(rows: list[RealRow], cap: int = MAX_ROWS_PER_ITEM) -> list[RealRow]:
    """Distinct rows in input order, at most `cap` per item; a teacher the item has not kept yet is taken first."""
    by_item: dict[str, list[int]] = {}
    seen = set()
    for number, real in enumerate(rows):
        whole = rationale.row_key(real.row["prompt"])
        if whole not in seen:
            seen.add(whole)
            by_item.setdefault(item_key(real.row), []).append(number)
    kept = set()
    for numbers in by_item.values():
        picked: list[int] = []
        for new_teacher_only in (True, False):
            for number in numbers:
                if len(picked) == cap or number in picked:
                    continue
                if new_teacher_only and rows[number].teacher in {rows[n].teacher for n in picked}:
                    continue
                picked.append(number)
        kept.update(picked)
    return [real for number, real in enumerate(rows) if number in kept]


def replay_rows_for(other_rows: int, replay_share: float) -> int:
    """Replay rows that make `replay_share` of a file holding `other_rows` non-replay rows."""
    return round(other_rows * replay_share / (1 - replay_share))


def resolve_real_budget(
    task_rows: int, teacher_rows: int, real_available: int, replay_share: float, cap: float = REAL_SHARE_CAP
) -> int:
    """The most real rows (at most `real_available`) for which teacher + real rows stay within `cap` of all rows.

    `task_rows` counts every non-replay row other than the real ones (the teacher rows among them).
    """
    for real in range(real_available, -1, -1):
        total = task_rows + real + replay_rows_for(task_rows + real, replay_share)
        if teacher_rows + real <= cap * total:
            return real
    raise ValueError(f"{teacher_rows} teacher rows of {task_rows} task rows already exceed the {cap:.0%} cap")


def _quotas(sizes: dict[str, int], keep: int) -> dict[str, int]:
    """Largest-remainder split of `keep` proportional to `sizes`."""
    total = sum(sizes.values())
    exact = {name: size * keep / total for name, size in sizes.items()}
    quotas = {name: int(value) for name, value in exact.items()}
    by_remainder = sorted(exact, key=lambda name: (quotas[name] - exact[name], name))
    for name in by_remainder[: keep - sum(quotas.values())]:
        quotas[name] += 1
    return quotas


def subsample_evenly(rows: list[RealRow], keep: int, seed: int) -> list[RealRow]:
    """`keep` of `rows` in input order, every library cut by the same share (largest remainder).

    Within a library a row goes first when its item keeps another row by the same teacher, then when its item keeps
    any other row, so items are lost only after their duplicates; ties fall to a seeded shuffle.
    """
    if not 0 <= keep <= len(rows):
        raise ValueError(f"cannot keep {keep} of {len(rows)} rows")
    quotas = _quotas(Counter(real.library for real in rows), keep)
    rank = list(range(len(rows)))
    random.Random(seed).shuffle(rank)
    order = {number: position for position, number in enumerate(rank)}
    items = [item_key(real.row) for real in rows]
    per_item = Counter(items)
    per_teacher = Counter(zip(items, (real.teacher for real in rows), strict=True))

    def priority(number: int) -> tuple[bool, int, int]:
        same_teacher = per_teacher[items[number], rows[number].teacher] > 1
        return same_teacher, per_item[items[number]] - 1, -order[number]

    dropped = set()
    for library, quota in quotas.items():
        alive = [n for n in range(len(rows)) if rows[n].library == library]
        for _ in range(len(alive) - quota):
            victim = max(alive, key=priority)
            alive.remove(victim)
            dropped.add(victim)
            per_item[items[victim]] -= 1
            per_teacher[items[victim], rows[victim].teacher] -= 1
    return [real for number, real in enumerate(rows) if number not in dropped]


def scaled_replay(replay_rows: list[dict], count: int, seed: int) -> list[dict]:
    """`count` replay rows: every row once per whole copy, the remainder a seeded sample without repeats."""
    if not replay_rows:
        raise ValueError("no replay rows to scale")
    copies, extra = divmod(count, len(replay_rows))
    return [*replay_rows * copies, *random.Random(seed).sample(replay_rows, extra)]
