"""Pool functions that report or take positions in a sequence."""

import random

from docs_over_priors.pool.samples import distinct_ints, int_list
from docs_over_priors.pool.spec import Param, PoolFunction


def _positions_case(rng: random.Random) -> tuple[list[int], int]:
    values = int_list(rng, 8, 13, 0, 5)
    return values, rng.choice(values)


def _nth_case(rng: random.Random) -> tuple[list[int], int]:
    values = int_list(rng, 6, 12)
    return values, rng.randint(0, len(values) - 1)


POSITION_FUNCTIONS = (
    PoolFunction(
        name="positions",
        library="itertools",
        summary="All positions at which a value occurs in a sequence.",
        returns="list of positions, in increasing order",
        params=(Param("items", "sequence to search"), Param("x", "value to look for")),
        task="Return the positions at which `x` occurs in `items`, in increasing order, as a list. Positions "
        "count from zero.",
        aliases=("match_positions", "occurrence_indices"),
        source="""
import itertools as _itertools


def positions(items, x):
    return list(_itertools.compress(range(len(items)), (item == x for item in items)))
""",
        case=_positions_case,
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="nth",
        library="itertools",
        summary="The element at a given position of an iterable.",
        returns="the element",
        params=(Param("iterable", "items to read from"), Param("n", "position of the wanted element")),
        task="Return the element of `iterable` at position `n`. Positions count from zero.",
        aliases=("element_at", "pick_position"),
        source="""
import itertools as _itertools


def nth(iterable, n):
    return next(_itertools.islice(iterable, n, None))
""",
        case=_nth_case,
    ),
    PoolFunction(
        name="argmax",
        library="functools",
        summary="Position of the largest element of a non-empty sequence.",
        returns="int; the first position when several elements tie",
        params=(Param("items", "non-empty sequence of numbers"),),
        task="Return the position of the largest element of `items`; when several elements tie, the first one "
        "counts. Positions count from zero.",
        aliases=("peak_position", "index_of_largest"),
        source="""
import functools as _functools


def argmax(items):
    return _functools.reduce(lambda best, index: index if items[index] > items[best] else best, range(len(items)))
""",
        case=lambda rng: (distinct_ints(rng, rng.randint(5, 9), 0, 60),),
    ),
)
