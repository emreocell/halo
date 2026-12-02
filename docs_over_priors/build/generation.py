"""Generate a dataset split: draw attempts per family, filter them in the sandbox, keep the accepted ones."""

import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import repeat

from docs_over_priors.build.conflict_filter import ACCEPTED, GENERATION_FAILED, Verdict, check_conflict, check_control
from docs_over_priors.build.splits import (
    FAMILY_ORDER,
    SEEDS_PER_FAMILY,
    SPLIT_FAMILIES,
    attempt_seed,
    split_functions,
    split_pairs,
)
from docs_over_priors.catalog import FAMILIES, GeneratedItem, ItemParts, generate_item

ATTEMPTS_PER_BATCH = 16


@dataclass
class FamilyStats:
    """Attempts of one family; `controls_kept` and `controls_dropped` count the unmutated twins."""

    attempts: int = 0
    accepted: int = 0
    rejections: Counter = field(default_factory=Counter)
    controls_kept: int = 0
    controls_dropped: int = 0

    @property
    def rejected(self) -> int:
        return self.attempts - self.accepted

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.attempts if self.attempts else 0.0


@dataclass(frozen=True)
class Attempt:
    seed: int
    function: str
    library: str
    verdict: Verdict
    item: GeneratedItem | None = None
    control_verdict: Verdict | None = None


def family_quotas(n: int, split: str = "train") -> dict[str, int]:
    """Split `n` items across the split's families as evenly as possible; earlier families take the remainder."""
    families = SPLIT_FAMILIES[split]
    base, extra = divmod(n, len(families))
    return {family: base + (index < extra) for index, family in enumerate(families)}


def run_attempt(family_name: str, split: str, seed: int, difficulty: int, controls: bool) -> Attempt:
    function = random.Random(f"select-{seed}").choice(split_functions(family_name, split))
    try:
        item = generate_item(FAMILIES[family_name], function, seed, difficulty, split_pairs(split))
    except ValueError as error:
        return Attempt(seed, function.name, function.library, Verdict(False, GENERATION_FAILED, detail=str(error)))
    verdict = check_conflict(item)
    control_verdict = check_control(item) if controls and verdict.accepted else None
    return Attempt(seed, function.name, function.library, verdict, item, control_verdict)


def build_row(family_name: str, split: str, attempt: Attempt, difficulty: int) -> dict:
    parts = attempt.item.mutated
    row = {
        "id": f"{family_name}-{attempt.function}-d{difficulty}-{attempt.seed}",
        "seed": attempt.seed,
        "split": split,
        "family": family_name,
        "library": attempt.library,
        "function": attempt.function,
        "control": False,
    }
    meta = {
        **parts.meta,
        "naive_failure": attempt.verdict.naive_status,
        "original_failure": attempt.verdict.original_status,
    }
    return {**row, **_fields(parts), "meta": meta}


def build_control_row(row: dict, twin: ItemParts) -> dict:
    return {**row, "id": f"{row['id']}-control", "control": True, **_fields(twin), "meta": {**twin.meta, "twin_of": row["id"]}}


def _fields(parts: ItemParts) -> dict:
    return {
        "doc": parts.doc,
        "prompt": parts.prompt,
        "shim_source": parts.shim_source,
        "tests": parts.tests,
        "reference_solution": parts.reference_solution,
        "naive_solution": parts.naive_solution,
    }


def generate_dataset(
    split: str, n: int, run_seed: int, workers: int, difficulty: int = 1, controls: bool = False
) -> tuple[list[dict], dict[str, FamilyStats]]:
    """Return `n` accepted rows (family-balanced) and per-family attempt statistics.

    With `controls`, every accepted row is followed by its unmutated twin when the
    twin is valid and its reference solution passes. Attempts run in parallel
    batches, but acceptance is decided in seed order, so the result does not depend
    on `workers`. Statistics count only the attempts up to the last accepted row of
    each family.
    """
    rows: list[dict] = []
    stats = {family: FamilyStats() for family in SPLIT_FAMILIES[split]}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for family_name, quota in family_quotas(n, split).items():
            family_stats = stats[family_name]
            family_index = FAMILY_ORDER.index(family_name)
            next_attempt = 0
            while family_stats.accepted < quota:
                if next_attempt >= SEEDS_PER_FAMILY:
                    raise RuntimeError(f"{family_name}: seed block exhausted after {next_attempt} attempts")
                seeds = [
                    attempt_seed(split, run_seed, family_index, next_attempt + offset)
                    for offset in range(min(ATTEMPTS_PER_BATCH, SEEDS_PER_FAMILY - next_attempt))
                ]
                next_attempt += len(seeds)
                attempts = executor.map(
                    run_attempt, repeat(family_name), repeat(split), seeds, repeat(difficulty), repeat(controls)
                )
                for attempt in attempts:
                    if family_stats.accepted == quota:
                        break
                    family_stats.attempts += 1
                    if attempt.verdict.reason != ACCEPTED:
                        family_stats.rejections[attempt.verdict.reason] += 1
                        continue
                    family_stats.accepted += 1
                    row = build_row(family_name, split, attempt, difficulty)
                    rows.append(row)
                    if attempt.control_verdict is None:
                        continue
                    if attempt.control_verdict.accepted:
                        family_stats.controls_kept += 1
                        rows.append(build_control_row(row, attempt.item.control))
                    else:
                        family_stats.controls_dropped += 1
    return rows, stats
