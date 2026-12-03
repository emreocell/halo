"""Assign family/function pairs and item seeds to disjoint train and eval splits.

Every fourth eligible function by name goes to eval for families seen in training.
Held-out families go entirely to eval. Presentation filters apply after the assignment. Each pool draws its
hold-out from its own eligible functions, so selecting an opt-in pool never moves a pair of another pool.
"""

import argparse
from functools import cache

from docs_over_priors.catalog import FAMILIES
from docs_over_priors.catalog.in_place import IN_PLACE, MODULE, is_in_place_function
from docs_over_priors.pool import NUMPY_POOL, PANDAS_POOL, POOL, PoolFunction

SPLITS = ("train", "eval")
STDLIB = "stdlib"
NUMPY = "numpy"
PANDAS = "pandas"
# `all` keeps the meaning it had before pandas existed (the standard library and numpy), so past runs and goldens
# stay as they were; pandas joins a selection only by name: `pandas`, or a comma list such as `stdlib,numpy,pandas`.
BOTH_POOLS = "all"
EVERY_POOL = f"{STDLIB},{NUMPY},{PANDAS}"
POOL_NAMES = (STDLIB, NUMPY, PANDAS)
POOL_CHOICES = (STDLIB, NUMPY, PANDAS, BOTH_POOLS)
POOLS = {STDLIB: (POOL,), NUMPY: (NUMPY_POOL,), PANDAS: (PANDAS_POOL,), BOTH_POOLS: (POOL, NUMPY_POOL)}
FAMILY_ORDER = tuple(FAMILIES)
SPLIT_FAMILIES = {
    "train": tuple(name for name, family in FAMILIES.items() if family.seen_in_training),
    "eval": FAMILY_ORDER,
}
EVAL_EVERY = 4
SEED_RANGES = {"train": range(0, 1_000_000_000), "eval": range(1_000_000_000, 2_000_000_000)}
SEEDS_PER_RUN = 100_000
SEEDS_PER_FAMILY = 3_000


def resolve_pools(text: str) -> str:
    """The canonical selection of `text`: one of `POOL_CHOICES` or a comma list of `POOL_NAMES`, in that order; a list
    that names the standard library and numpy alone is `all`. Raises ValueError on anything else."""
    if text in POOLS:
        return text
    names = [name.strip() for name in text.split(",")]
    if not names or any(name not in POOL_NAMES for name in names) or len(set(names)) != len(names):
        raise ValueError(f"unknown pools {text!r}; expected one of {POOL_CHOICES} or a comma list of {POOL_NAMES}")
    canonical = ",".join(name for name in POOL_NAMES if name in names)
    return BOTH_POOLS if canonical == f"{STDLIB},{NUMPY}" else canonical


def pool_argument(text: str) -> str:
    """`resolve_pools` as an argparse `type`, which reports an ArgumentTypeError with its message."""
    try:
        return resolve_pools(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def pool_selection(pools: str) -> tuple[tuple[PoolFunction, ...], ...]:
    """The pools a canonical selection draws from, in `POOL_NAMES` order."""
    if pools in POOLS:
        return POOLS[pools]
    if pools != resolve_pools(pools):
        raise ValueError(f"unknown pools {pools!r}; expected one of {POOL_CHOICES} or a canonical comma list")
    return tuple(pool for name in pools.split(",") for pool in POOLS[name])


def pool_label(imports) -> str:
    """The pool an item belongs to, read from the opt-in imports of its suite."""
    if PANDAS in imports:
        return PANDAS
    return NUMPY if NUMPY in imports else STDLIB


def split_functions(
    family_name: str, split: str, presentation: str = MODULE, pools: str = STDLIB
) -> tuple[PoolFunction, ...]:
    """The pool functions `family_name` may use in `split`, `presentation` and `pools`, ordered by pool then name."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    family = FAMILIES[family_name]
    chosen: list[PoolFunction] = []
    for pool in pool_selection(pools):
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
