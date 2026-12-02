"""Assign family/function pairs and item seeds to disjoint train and eval splits.

Every fourth eligible function by name goes to eval for families seen in training.
Held-out families go entirely to eval. Presentation filters apply after the assignment. Each pool draws its
hold-out from its own eligible functions, so selecting the numpy pool never moves a standard-library pair.
"""

from functools import cache

from docs_over_priors.catalog import FAMILIES
from docs_over_priors.catalog.in_place import IN_PLACE, MODULE, is_in_place_function
from docs_over_priors.pool import NUMPY_POOL, POOL, PoolFunction

SPLITS = ("train", "eval")
STDLIB = "stdlib"
NUMPY = "numpy"
BOTH_POOLS = "all"
POOL_CHOICES = (STDLIB, NUMPY, BOTH_POOLS)
POOLS = {STDLIB: (POOL,), NUMPY: (NUMPY_POOL,), BOTH_POOLS: (POOL, NUMPY_POOL)}
FAMILY_ORDER = tuple(FAMILIES)
SPLIT_FAMILIES = {
    "train": tuple(name for name, family in FAMILIES.items() if family.seen_in_training),
    "eval": FAMILY_ORDER,
}
EVAL_EVERY = 4
SEED_RANGES = {"train": range(0, 1_000_000_000), "eval": range(1_000_000_000, 2_000_000_000)}
SEEDS_PER_RUN = 100_000
SEEDS_PER_FAMILY = 3_000


def split_functions(
    family_name: str, split: str, presentation: str = MODULE, pools: str = STDLIB
) -> tuple[PoolFunction, ...]:
    """The pool functions `family_name` may use in `split`, `presentation` and `pools`, ordered by pool then name."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if pools not in POOLS:
        raise ValueError(f"unknown pools {pools!r}; expected one of {POOL_CHOICES}")
    family = FAMILIES[family_name]
    chosen: list[PoolFunction] = []
    for pool in POOLS[pools]:
        eligible = [function for function in pool if family.is_eligible(function)]
        if not family.seen_in_training:
            chosen += eligible if split == "eval" else []
            continue
        held_out = {function.name for index, function in enumerate(eligible) if index % EVAL_EVERY == EVAL_EVERY - 1}
        chosen += [function for function in eligible if (function.name in held_out) == (split == "eval")]
    # Filtered after the hold-out is drawn, so the presentation never moves a pair between splits.
    if presentation == IN_PLACE:
        chosen = [function for function in chosen if is_in_place_function(function)]
    return tuple(chosen)


def split_families(split: str, presentation: str = MODULE, pools: str = STDLIB) -> tuple[str, ...]:
    """The families that can supply items of `split` in `presentation` from `pools`."""
    if presentation != IN_PLACE and pools == STDLIB:
        return SPLIT_FAMILIES[split]
    return tuple(family for family in SPLIT_FAMILIES[split] if split_functions(family, split, presentation, pools))


@cache
def split_pairs(split: str, pools: str = STDLIB) -> frozenset[tuple[str, str]]:
    return frozenset(
        (family, function.name)
        for family in FAMILY_ORDER
        for function in split_functions(family, split, MODULE, pools)
    )


def attempt_seed(split: str, run_seed: int, family_index: int, attempt: int) -> int:
    """Seed of one generation attempt; raises if it would leave the split's range or the family's slice."""
    if run_seed < 0 or attempt < 0 or attempt >= SEEDS_PER_FAMILY:
        raise ValueError(f"run seed {run_seed} / attempt {attempt} is outside the allotted seed block")
    seed = SEED_RANGES[split].start + run_seed * SEEDS_PER_RUN + family_index * SEEDS_PER_FAMILY + attempt
    if seed not in SEED_RANGES[split]:
        raise ValueError(f"run seed {run_seed} is too large for the {split} seed range")
    return seed
