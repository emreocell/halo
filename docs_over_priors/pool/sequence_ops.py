"""Pool functions built on itertools, functools, collections, bisect and heapq."""

import random

from docs_over_priors.pool.samples import distinct_ints, int_list, sorted_distinct_ints
from docs_over_priors.pool.spec import Param, PoolFunction


def _letters(rng: random.Random, count: int) -> list[str]:
    return rng.sample("abcdefghij", count)


def _runs(rng: random.Random) -> list[str]:
    values: list[str] = []
    for letter in rng.sample("abcdef", rng.randint(3, 5)):
        values.extend(letter * rng.randint(1, 4))
    return values


def _common_multiples(rng: random.Random) -> list[int]:
    factor = rng.randint(2, 9)
    return [factor * rng.randint(1, 9) for _ in range(rng.randint(3, 5))]


def _insertion_case(rng: random.Random) -> tuple[list[int], int]:
    values = sorted_distinct_ints(rng, 5, 10)
    if rng.random() < 0.5:
        return values, values[0] - rng.randint(0, 3)
    return values, rng.randint(values[0], values[-1] + 3)


def _duplicate_insertion_case(rng: random.Random) -> tuple[list[int], int]:
    return sorted(int_list(rng, 6, 10, 0, 12)), rng.randint(0, 12)


def _zip_case(rng: random.Random) -> tuple[list[int], list[int]]:
    first = int_list(rng, 3, 6)
    second_length = max(1, len(first) + rng.choice([-2, -1, 1, 2]))
    return first, [rng.randint(-20, 60) for _ in range(second_length)]


def _islice_case(rng: random.Random) -> tuple[list[int], int, int]:
    start = rng.randint(0, 2)
    return int_list(rng, 10, 14), start, start + rng.randint(5, 8)


def _product_case(rng: random.Random) -> tuple[list[str], list[int]]:
    return _letters(rng, rng.randint(2, 3)), distinct_ints(rng, rng.randint(2, 3), 0, 9)


def _top_n_case(rng: random.Random) -> tuple[int, list[int]]:
    return rng.randint(2, 4), int_list(rng, 6, 12)


SEQUENCE_FUNCTIONS = (
    PoolFunction(
        name="batched",
        library="itertools",
        summary="Split an iterable into consecutive tuples of a fixed length; the last tuple may be shorter.",
        returns="list of tuples",
        params=(Param("iterable", "items to split"), Param("n", "length of each tuple, at least 1")),
        task="Split `iterable` into consecutive groups of `n` elements and return the groups as a list of "
        "tuples. The last group may be shorter.",
        aliases=("partition_items", "split_groups"),
        source="""
import itertools as _itertools


def batched(iterable, n):
    return [tuple(chunk) for chunk in _itertools.batched(iterable, n)]
""",
        case=lambda rng: (int_list(rng, 5, 11), rng.randint(2, 4)),
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="islice",
        library="itertools",
        summary="Select elements between two positions of an iterable.",
        returns="list of the selected elements",
        params=(
            Param("iterable", "items to select from"),
            Param("start", "first index to include"),
            Param("stop", "index at which selection ends (exclusive)"),
            Param(
                "step",
                "distance between selected indices",
                default=1,
                flipped_default=2,
                default_behavior="Consecutive elements are taken, one after another.",
            ),
        ),
        task="Return the elements of `iterable` from index `start` up to but not including index `stop` as a list.",
        aliases=("slice_range", "take_between"),
        source="""
import itertools as _itertools


def islice(iterable, start, stop, step=1):
    return list(_itertools.islice(iterable, start, stop, step))
""",
        case=_islice_case,
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="accumulate",
        library="itertools",
        summary="Running totals of an iterable of numbers.",
        returns="list of numbers",
        params=(
            Param("iterable", "numbers to add up"),
            Param(
                "initial",
                "value placed in front of the totals, or None for no starting value",
                default=None,
                flipped_default=0,
                default_behavior="The first total is the first element itself; no starting value is added.",
            ),
        ),
        task="Return the running totals of `iterable` as a list.",
        aliases=("running_total", "cumulative_sums"),
        source="""
import itertools as _itertools


def accumulate(iterable, initial=None):
    return list(_itertools.accumulate(iterable, initial=initial))
""",
        case=lambda rng: (int_list(rng, 4, 9),),
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="combinations",
        library="itertools",
        summary="All ways to pick elements without repeating positions, ignoring order.",
        returns="list of tuples, in lexicographic order of the picked positions",
        params=(Param("iterable", "items to choose from"), Param("r", "number of elements per combination")),
        task="Return every combination of `r` elements of `iterable`, in lexicographic order of positions, as a "
        "list of tuples.",
        aliases=("choose_subsets", "subsets_of_size"),
        source="""
import itertools as _itertools


def combinations(iterable, r):
    return list(_itertools.combinations(iterable, r))
""",
        case=lambda rng: (_letters(rng, rng.randint(4, 5)), rng.randint(2, 3)),
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="pairwise",
        library="itertools",
        summary="Overlapping pairs of neighbouring elements.",
        returns="list of tuples",
        params=(Param("iterable", "items to pair up"),),
        task="Return the overlapping pairs of neighbouring elements of `iterable` as a list of tuples.",
        aliases=("adjacent_pairs", "neighbor_pairs"),
        source="""
import itertools as _itertools


def pairwise(iterable):
    return list(_itertools.pairwise(iterable))
""",
        case=lambda rng: (int_list(rng, 3, 8),),
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="zip_longest",
        library="itertools",
        summary="Pair up two iterables position by position, padding the shorter one.",
        returns="list of tuples",
        params=(
            Param("first", "first iterable"),
            Param("second", "second iterable"),
            Param(
                "fillvalue",
                "value used where an iterable has run out",
                default=None,
                flipped_default=0,
                default_behavior="Missing positions are filled with None.",
            ),
        ),
        task="Pair up the elements of `first` and `second` position by position, returning a list of tuples.",
        aliases=("zip_padded", "pair_up_padded"),
        source="""
import itertools as _itertools


def zip_longest(first, second, fillvalue=None):
    return list(_itertools.zip_longest(first, second, fillvalue=fillvalue))
""",
        case=_zip_case,
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="product",
        library="itertools",
        summary="Every pairing of an element of one iterable with an element of another.",
        returns="list of (first item, second item) tuples; the first iterable varies slowest",
        params=(Param("first", "iterable for the outer position"), Param("second", "iterable for the inner position")),
        task="Return every pairing of an element of `first` with an element of `second`, as a list of tuples, "
        "iterating `first` in the outer position.",
        aliases=("cross_pairs", "cartesian_pairs"),
        source="""
import itertools as _itertools


def product(first, second):
    return list(_itertools.product(first, second))
""",
        case=_product_case,
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="permutations",
        library="itertools",
        summary="All orderings of the elements of an iterable.",
        returns="list of tuples, in lexicographic order of the element positions",
        params=(
            Param("iterable", "items to arrange"),
            Param(
                "r",
                "length of each ordering, or None for all elements",
                default=None,
                flipped_default=2,
                default_behavior="Every ordering uses all of the elements.",
            ),
        ),
        task="Return all orderings of the elements of `iterable`, in lexicographic order of positions, as a list of "
        "tuples.",
        aliases=("arrangements", "ordered_selections"),
        source="""
import itertools as _itertools


def permutations(iterable, r=None):
    return list(_itertools.permutations(iterable, r))
""",
        case=lambda rng: (_letters(rng, rng.randint(3, 4)),),
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="run_lengths",
        library="itertools",
        summary="Compress consecutive equal elements into (value, count) pairs.",
        returns="list of (value, count) tuples",
        params=(Param("iterable", "items to compress"),),
        task="Compress `iterable` into (value, run length) tuples, one per run of equal consecutive values, "
        "returned as a list.",
        aliases=("count_runs", "run_length_pairs"),
        source="""
import itertools as _itertools


def run_lengths(iterable):
    return [(key, len(list(group))) for key, group in _itertools.groupby(iterable)]
""",
        case=lambda rng: (_runs(rng),),
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="reduce_gcd",
        library="functools",
        summary="Greatest common divisor of a non-empty sequence of integers.",
        returns="int",
        params=(Param("values", "non-empty list of integers"),),
        task="Return the greatest common divisor of all numbers in `values`.",
        aliases=("gcd_of_all", "fold_gcd"),
        source="""
import functools as _functools
import math as _math


def reduce_gcd(values):
    return _functools.reduce(_math.gcd, values)
""",
        case=lambda rng: (_common_multiples(rng),),
    ),
    PoolFunction(
        name="fibonacci",
        library="functools",
        summary="The n-th Fibonacci number, counting from 0.",
        returns="int",
        params=(Param("n", "index into the sequence, at least 0"),),
        task="Return the `n`-th Fibonacci number, where the 0th is 0 and the 1st is 1.",
        aliases=("fib_number", "nth_fibonacci"),
        source="""
import functools as _functools


def fibonacci(n):
    return _functools.reduce(lambda pair, _: (pair[1], pair[0] + pair[1]), range(n), (0, 1))[0]
""",
        case=lambda rng: (rng.randint(0, 60),),
    ),
    PoolFunction(
        name="most_common",
        library="collections",
        summary="Count the items of an iterable and rank them by frequency.",
        returns="list of (item, count) tuples, most frequent first; items with equal counts keep the order in which "
        "they first appear in `items`",
        params=(
            Param("items", "items to count"),
            Param(
                "n",
                "how many of the top entries to return, or None for all",
                default=None,
                flipped_default=1,
                default_behavior="Every distinct item is included.",
            ),
        ),
        task="Count how often each item of `items` occurs and return (item, count) tuples as a list, most "
        "frequent first; items that occur equally often keep the order of their first appearance.",
        aliases=("top_counts", "frequency_ranking"),
        source="""
import collections as _collections


def most_common(items, n=None):
    return _collections.Counter(items).most_common(n)
""",
        case=lambda rng: ([rng.choice("abcde") for _ in range(rng.randint(10, 18))],),
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="rotate",
        library="collections",
        summary="Rotate a list by a number of steps.",
        returns="list",
        params=(
            Param("items", "list to rotate"),
            Param(
                "n",
                "steps to rotate; positive values rotate right, negative values rotate left",
                default=1,
                flipped_default=-1,
                default_behavior="Rotate to the right, so the last element ends up at the front.",
            ),
        ),
        task="Rotate the list `items` and return the result as a list.",
        aliases=("cycle_shift", "shift_ring"),
        source="""
import collections as _collections


def rotate(items, n=1):
    ring = _collections.deque(items)
    ring.rotate(n)
    return list(ring)
""",
        case=lambda rng: (distinct_ints(rng, rng.randint(4, 8)),),
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="unique_ordered",
        library="collections",
        summary="Remove duplicates while keeping the first occurrence of each element.",
        returns="list",
        params=(Param("items", "items to deduplicate; elements must be hashable"),),
        task="Return the distinct elements of `items` as a list, in the order they first appear.",
        aliases=("drop_duplicates", "distinct_in_order"),
        source="""
import collections as _collections


def unique_ordered(items):
    return list(_collections.OrderedDict.fromkeys(items))
""",
        case=lambda rng: ([rng.randint(0, 6) for _ in range(rng.randint(8, 14))],),
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="bisect_left",
        library="bisect",
        summary="Find the insertion index that keeps a sorted list sorted, before equal elements.",
        returns="int",
        params=(
            Param("a", "list sorted in ascending order"),
            Param("x", "value to locate"),
            Param(
                "lo",
                "first index of the searched range",
                default=0,
                flipped_default=1,
                default_behavior="The search covers the whole list, starting at its first element.",
            ),
        ),
        task="Return the index at which `x` would be inserted into the sorted list `a` to keep it sorted, "
        "placing it before any equal elements.",
        aliases=("insertion_point", "leftmost_index"),
        source="""
import bisect as _bisect


def bisect_left(a, x, lo=0):
    return _bisect.bisect_left(a, x, lo)
""",
        case=_insertion_case,
    ),
    PoolFunction(
        name="insort",
        library="bisect",
        summary="Insert a value into a sorted list, keeping it sorted.",
        returns="new sorted list; the input is not modified",
        params=(Param("a", "list sorted in ascending order"), Param("x", "value to insert")),
        task="Return a new sorted list that is the sorted list `a` with `x` inserted at its sorted position.",
        aliases=("insert_sorted", "sorted_insert"),
        source="""
import bisect as _bisect


def insort(a, x):
    result = list(a)
    _bisect.insort(result, x)
    return result
""",
        case=_insertion_case,
    ),
    PoolFunction(
        name="bisect_right",
        library="bisect",
        summary="Find the insertion index that keeps a sorted list sorted, after equal elements.",
        returns="int",
        params=(Param("a", "list sorted in ascending order"), Param("x", "value to locate")),
        task="Return the index at which `x` would be inserted into the sorted list `a`, placing it after any "
        "equal elements.",
        aliases=("rightmost_index", "upper_index"),
        source="""
import bisect as _bisect


def bisect_right(a, x):
    return _bisect.bisect_right(a, x)
""",
        case=_duplicate_insertion_case,
    ),
    PoolFunction(
        name="nlargest",
        library="heapq",
        summary="The n largest elements of an iterable.",
        returns="list, largest first",
        params=(Param("n", "how many elements to return"), Param("iterable", "items to rank")),
        task="Return the `n` largest elements of `iterable` as a list, largest first.",
        aliases=("top_n", "largest_items"),
        source="""
import heapq as _heapq


def nlargest(n, iterable):
    return _heapq.nlargest(n, iterable)
""",
        case=_top_n_case,
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="nsmallest",
        library="heapq",
        summary="The n smallest elements of an iterable.",
        returns="list, smallest first",
        params=(Param("n", "how many elements to return"), Param("iterable", "items to rank")),
        task="Return the `n` smallest elements of `iterable` as a list, smallest first.",
        aliases=("bottom_n", "smallest_items"),
        source="""
import heapq as _heapq


def nsmallest(n, iterable):
    return _heapq.nsmallest(n, iterable)
""",
        case=_top_n_case,
        supports_list_mutations=True,
    ),
)
