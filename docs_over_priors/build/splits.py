"""Train/eval separation: disjoint (family, function) pairs, disjoint seed ranges, held-out families.

Pair rule. For a family seen in training, its eligible functions are sorted by
name and every `EVAL_EVERY`-th one (indices 3, 7, 11, ...) is held out for eval;
the rest train. A family held out of training (`seen_in_training` is False) has no
train functions and offers all its eligible functions to eval. A (family, function)
pair therefore lands in exactly one split. The same function can still appear in
both splits under different families (`rename` in train, `default_flip` in eval,
say); the pair is the unit that never crosses. Chained items draw every one of
their mutated steps from the pairs of their own split.

Seed rule. Train item seeds come from `SEED_RANGES["train"]` and eval item seeds
from `SEED_RANGES["eval"]`, which do not overlap. Within a split, run seed S owns
seeds `[start + S * SEEDS_PER_RUN, start + (S + 1) * SEEDS_PER_RUN)`, and each
family owns a `SEEDS_PER_FAMILY` slice of that block, one seed per attempt, so
rejected attempts burn their seed and a re-run reproduces them exactly. The
difficulty level is not part of the seed; items of different levels built from
one run seed share seeds, so mix levels by using different run seeds.
"""

from functools import cache

from docs_over_priors.catalog import FAMILIES
from docs_over_priors.pool import POOL, PoolFunction

SPLITS = ("train", "eval")
FAMILY_ORDER = tuple(FAMILIES)
SPLIT_FAMILIES = {
    "train": tuple(name for name, family in FAMILIES.items() if family.seen_in_training),
    "eval": FAMILY_ORDER,
}
EVAL_EVERY = 4
SEED_RANGES = {"train": range(0, 1_000_000_000), "eval": range(1_000_000_000, 2_000_000_000)}
SEEDS_PER_RUN = 100_000
SEEDS_PER_FAMILY = 3_000


def split_functions(family_name: str, split: str) -> tuple[PoolFunction, ...]:
    """The pool functions `family_name` may use in `split`, ordered by name."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    family = FAMILIES[family_name]
    eligible = [function for function in POOL if family.is_eligible(function)]
    if not family.seen_in_training:
        return tuple(eligible) if split == "eval" else ()
    held_out = {function.name for index, function in enumerate(eligible) if index % EVAL_EVERY == EVAL_EVERY - 1}
    wanted_eval = split == "eval"
    return tuple(function for function in eligible if (function.name in held_out) == wanted_eval)


@cache
def split_pairs(split: str) -> frozenset[tuple[str, str]]:
    return frozenset(
        (family, function.name) for family in FAMILY_ORDER for function in split_functions(family, split)
    )


def attempt_seed(split: str, run_seed: int, family_index: int, attempt: int) -> int:
    """Seed of one generation attempt; raises if it would leave the split's range or the family's slice."""
    if run_seed < 0 or attempt < 0 or attempt >= SEEDS_PER_FAMILY:
        raise ValueError(f"run seed {run_seed} / attempt {attempt} is outside the allotted seed block")
    seed = SEED_RANGES[split].start + run_seed * SEEDS_PER_RUN + family_index * SEEDS_PER_FAMILY + attempt
    if seed not in SEED_RANGES[split]:
        raise ValueError(f"run seed {run_seed} is too large for the {split} seed range")
    return seed
