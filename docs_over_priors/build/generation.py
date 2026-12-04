"""Generate a dataset split: draw attempts per family, filter them in the sandbox, keep the accepted ones."""

import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import repeat

from docs_over_priors.build.conflict_filter import GENERATION_FAILED, Verdict, check_conflict, check_control
from docs_over_priors.build.splits import (
    FAMILY_ORDER,
    SEEDS_PER_FAMILY,
    STDLIB,
    attempt_seed,
    split_families,
    split_functions,
    split_pairs,
)
from docs_over_priors.catalog import FAMILIES, GeneratedItem, ItemParts, generate_item
from docs_over_priors.catalog.in_place import IN_PLACE, MODULE, PRESENTATIONS
from docs_over_priors.catalog.item_options import DEFAULT_OPTIONS, ItemOptions
from docs_over_priors.data_pipeline.function_paths import excluded_hits, in_place_paths

ATTEMPTS_PER_BATCH = 16
EXCLUDED_FUNCTION_PATH = "excluded_function_path"
MIXED = "mixed"
PRESENTATION_CHOICES = (*PRESENTATIONS, MIXED)


@dataclass
class FamilyStats:
    """Attempts of one family; `controls_kept` and `controls_dropped` count the unmutated twins.

    `library_attempts` and `library_accepted` split the counts by the library of each attempt's primary function,
    `function_attempts` and `function_accepted` by that function.
    """

    attempts: int = 0
    accepted: int = 0
    rejections: Counter = field(default_factory=Counter)
    controls_kept: int = 0
    controls_dropped: int = 0
    library_attempts: Counter = field(default_factory=Counter)
    library_accepted: Counter = field(default_factory=Counter)
    function_attempts: Counter = field(default_factory=Counter)
    function_accepted: Counter = field(default_factory=Counter)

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
    presentation: str = MODULE


def family_quotas(n: int, split: str = "train", presentation: str = MODULE, pools: str = STDLIB) -> dict[str, int]:
    """Split `n` items across the split's families as evenly as possible; earlier families take the remainder."""
    families = split_families(split, presentation, pools)
    base, extra = divmod(n, len(families))
    return {family: base + (index < extra) for index, family in enumerate(families)}


def attempt_presentation(presentation: str, family_name: str, split: str, seed: int, pools: str = STDLIB) -> str:
    """The presentation of one attempt; `mixed` draws in-place with probability one half, seeded by the attempt.

    A family without in-place functions in the split always draws `module` under `mixed`.
    """
    if presentation != MIXED:
        return presentation
    if not split_functions(family_name, split, IN_PLACE, pools):
        return MODULE
    return IN_PLACE if random.Random(f"presentation-{seed}").random() < 0.5 else MODULE


def run_attempt(
    family_name: str,
    split: str,
    seed: int,
    difficulty: int,
    controls: bool,
    presentation: str = MODULE,
    pools: str = STDLIB,
    options: ItemOptions = DEFAULT_OPTIONS,
    excluded_paths: frozenset[str] = frozenset(),
) -> Attempt:
    """One attempt; an in-place item whose plan calls a path of `excluded_paths` is rejected before the sandbox."""
    chosen = attempt_presentation(presentation, family_name, split, seed, pools)
    function = random.Random(f"select-{seed}").choice(split_functions(family_name, split, chosen, pools))
    try:
        pairs = split_pairs(split, pools)
        item = generate_item(FAMILIES[family_name], function, seed, difficulty, pairs, chosen, options)
    except ValueError as error:
        verdict = Verdict(reason=GENERATION_FAILED, detail=str(error))
        return Attempt(seed, function.name, function.library, verdict, presentation=chosen)
    if chosen == IN_PLACE and excluded_paths:
        hits = excluded_hits(in_place_paths(function.name, item.mutated.meta["steps"]), excluded_paths)
        if hits:
            verdict = Verdict(reason=EXCLUDED_FUNCTION_PATH, detail=", ".join(hits))
            return Attempt(seed, function.name, function.library, verdict, presentation=chosen)
    verdict = check_conflict(item)
    control_verdict = check_control(item) if controls and verdict.accepted else None
    return Attempt(seed, function.name, function.library, verdict, item, control_verdict, chosen)


def build_row(
    family_name: str, split: str, attempt: Attempt, difficulty: int, options: ItemOptions = DEFAULT_OPTIONS
) -> dict:
    parts = attempt.item.mutated
    # Under `mixed` both presentations draw from one seed block, so an in-place id needs its own suffix.
    suffix = (f"-{IN_PLACE}" if attempt.presentation == IN_PLACE else "") + options.id_suffix()
    row = {
        "id": f"{family_name}-{attempt.function}-d{difficulty}-{attempt.seed}{suffix}",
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
    return {
        **row,
        "id": f"{row['id']}-control",
        "control": True,
        **_fields(twin),
        "meta": {**twin.meta, "twin_of": row["id"]},
    }


def rebuild_item(row: dict, seed: int, pools: str) -> GeneratedItem:
    """Regenerate the mutated item and control twin behind `row`, an item of evaluation seed `seed`.

    Raises ValueError when the row lies outside that seed's block or differs from the rebuild.
    """
    split, family = row["split"], row["family"]
    presentation = row["meta"].get("presentation", MODULE)
    first = attempt_seed(split, seed, FAMILY_ORDER.index(family), 0)
    if not first <= row["seed"] < first + SEEDS_PER_FAMILY:
        raise ValueError(f"Item {row['id']!r} is outside evaluation seed {seed}")
    (function,) = (
        function
        for function in split_functions(family, split, presentation, pools)
        if (function.name, function.library) == (row["function"], row["library"])
    )
    generated = generate_item(
        FAMILIES[family], function, row["seed"], row["meta"]["difficulty"], split_pairs(split, pools), presentation
    )
    mismatched = [
        field for field in ("prompt", "shim_source", "tests") if row[field] != getattr(generated.mutated, field)
    ]
    if mismatched:
        raise ValueError(f"Evaluator rebuild differs from {row['id']!r} in {', '.join(mismatched)}")
    return generated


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
    split: str,
    n: int,
    run_seed: int,
    workers: int,
    difficulty: int = 1,
    controls: bool = False,
    presentation: str = MODULE,
    pools: str = STDLIB,
    options: ItemOptions = DEFAULT_OPTIONS,
    excluded_paths: frozenset[str] = frozenset(),
) -> tuple[list[dict], dict[str, FamilyStats]]:
    """Return `n` accepted rows (family-balanced) and per-family attempt statistics.

    With `controls`, every accepted row is followed by its unmutated twin when the
    twin is valid and its reference solution passes. Attempts run in parallel
    batches, but acceptance is decided in seed order, so the result does not depend
    on `workers`. Statistics count only the attempts up to the last accepted row of
    each family. `presentation` is one of `PRESENTATION_CHOICES`; under `in_place`
    only the families with in-place functions in the split take part. `pools` is a selection `resolve_pools`
    returns: the standard library (default), an opt-in pool, `all` (the standard library and numpy) or a comma list.
    `options` turns on the opt-in item features, which need the `module` presentation. An in-place attempt whose plan
    calls a function path of `excluded_paths` (opt-in) is rejected as `excluded_function_path`.
    """
    if presentation not in PRESENTATION_CHOICES:
        raise ValueError(f"unknown presentation {presentation!r}; expected one of {PRESENTATION_CHOICES}")
    if presentation != MODULE and not options.is_default:
        raise ValueError("the opt-in item features need the module presentation")
    rows: list[dict] = []
    quotas = family_quotas(n, split, presentation, pools)
    stats = {family: FamilyStats() for family in quotas}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for family_name, quota in quotas.items():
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
                    run_attempt,
                    repeat(family_name),
                    repeat(split),
                    seeds,
                    repeat(difficulty),
                    repeat(controls),
                    repeat(presentation),
                    repeat(pools),
                    repeat(options),
                    repeat(excluded_paths),
                )
                for attempt in attempts:
                    if family_stats.accepted == quota:
                        break
                    family_stats.attempts += 1
                    family_stats.library_attempts[attempt.library] += 1
                    family_stats.function_attempts[attempt.function] += 1
                    if not attempt.verdict.accepted:
                        family_stats.rejections[attempt.verdict.reason] += 1
                        continue
                    family_stats.accepted += 1
                    family_stats.library_accepted[attempt.library] += 1
                    family_stats.function_accepted[attempt.function] += 1
                    row = build_row(family_name, split, attempt, difficulty, options)
                    rows.append(row)
                    if attempt.control_verdict is None:
                        continue
                    if attempt.control_verdict.accepted:
                        family_stats.controls_kept += 1
                        rows.append(build_control_row(row, attempt.item.control))
                    else:
                        family_stats.controls_dropped += 1
    return rows, stats
