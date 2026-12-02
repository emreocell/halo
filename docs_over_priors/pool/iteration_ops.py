"""Pure iterator, multiset, bounded deque and keyed ordering operations."""

import random

from docs_over_priors.pool.samples import int_list
from docs_over_priors.pool.spec import Param, PoolFunction


def _items(rng: random.Random) -> list[int]:
    return int_list(rng, 0, 9, -5, 8)


def _threshold_case(rng: random.Random) -> tuple[list[int], int]:
    threshold = rng.randint(-3, 5)
    items = [threshold - rng.randint(1, 4) for _ in range(rng.randint(0, 3))]
    if rng.randrange(8):
        items += [threshold, threshold - 1, threshold + 1]
    return items, threshold


def _mask_case(rng: random.Random) -> tuple[list[int], list[bool]]:
    items = _items(rng)
    return items, [bool(rng.getrandbits(1)) for _ in range(rng.randint(0, 11))]


def _residue_case(rng: random.Random) -> tuple[list[int], int]:
    return _items(rng), rng.randint(2, 5)


def _window_case(rng: random.Random) -> tuple[list[int], int]:
    return _items(rng), rng.randint(1, 5)


def _power_case(rng: random.Random) -> tuple[list[int], int]:
    return int_list(rng, 0, 4, -2, 4), rng.randint(0, 3)


def _cycle_case(rng: random.Random) -> tuple[list[int], int, int]:
    return _items(rng), rng.randint(0, 15), rng.randint(0, 12)


def _counter_case(rng: random.Random) -> tuple[list[str], list[str]]:
    first = [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
    second = [rng.choice("bcde") for _ in range(rng.randint(0, 12))]
    if rng.randrange(8):
        first = ["b", "c", *first]
        second = ["c", "b", *second]
    return first, second


ITERATION_FUNCTIONS = (
    PoolFunction(
        name="chain_flatten",
        library="itertools",
        summary="Flatten exactly one level of nested lists, visiting outer lists and their elements in input order.",
        returns="list; empty sublists contribute nothing, and an empty outer list gives []",
        params=(Param("groups", "list of lists of integers"),),
        task="Flatten exactly one level of `groups`, preserving the order of the groups and of the items within each group.",
        aliases=("flatten_groups", "join_sublists", "concatenate_groups"),
        source="""
import itertools as _itertools


def chain_flatten(groups):
    return list(_itertools.chain.from_iterable(groups))
""",
        case=lambda rng: ([int_list(rng, 0, 4, -4, 9) for _ in range(rng.randint(0, 5))],),
    ),
    PoolFunction(
        name="compress_mask",
        library="itertools",
        summary="Keep each item whose corresponding boolean selector is True; stop when either list ends.",
        returns="list in original item order, retaining duplicates; [] when either input is empty",
        params=(Param("items", "list of integers"), Param("selectors", "list of booleans")),
        task="Keep the items of `items` whose corresponding entry in `selectors` is True, stopping at the shorter length.",
        aliases=("select_by_mask", "masked_items", "keep_selected"),
        source="""
import itertools as _itertools


def compress_mask(items, selectors):
    return list(_itertools.compress(items, selectors))
""",
        case=_mask_case,
    ),
    PoolFunction(
        name="drop_below",
        library="itertools",
        summary="Drop only the leading run of integers strictly less than threshold; keep the first value >= threshold and all later values.",
        returns="list in input order; [] for empty input or when every item is below threshold",
        params=(Param("items", "list of integers"), Param("threshold", "integer cutoff; equality ends dropping")),
        task="Drop the leading run of `items` strictly below `threshold`; return the entire remaining suffix, including later low values.",
        aliases=("skip_low_prefix", "drop_until_cutoff", "suffix_after_low_run"),
        source="""
import itertools as _itertools


def drop_below(items, threshold):
    return list(_itertools.dropwhile(lambda value: value < threshold, items))
""",
        case=_threshold_case,
    ),
    PoolFunction(
        name="take_below",
        library="itertools",
        summary="Take only the leading run of integers strictly less than threshold; exclude the first value >= threshold and all later values.",
        returns="list in input order; [] for empty input or when the first value is >= threshold",
        params=(Param("items", "list of integers"), Param("threshold", "integer cutoff; equality stops selection")),
        task="Return only the leading run of `items` strictly below `threshold`, stopping before the first value at or above it.",
        aliases=("keep_low_prefix", "take_until_cutoff", "prefix_before_high"),
        source="""
import itertools as _itertools


def take_below(items, threshold):
    return list(_itertools.takewhile(lambda value: value < threshold, items))
""",
        case=_threshold_case,
    ),
    PoolFunction(
        name="reject_remainder",
        library="itertools",
        summary="Discard every integer whose Python modulo divisor equals remainder; keep all others in input order.",
        returns="list, preserving duplicates; [] for empty input or when every item is discarded",
        params=(
            Param(
                "items", "list of integers; negative values use Python's nonnegative remainder for a positive divisor"
            ),
            Param("divisor", "positive integer at least 2"),
            Param(
                "remainder",
                "integer from 0 through divisor-1 to discard",
                default=0,
                flipped_default=1,
                default_behavior="Discard multiples of `divisor` (remainder zero).",
            ),
        ),
        task="Discard the integers of `items` with the selected remainder modulo `divisor`, retaining all others in input order.",
        aliases=("exclude_residue", "filter_out_remainder", "omit_modulo_class"),
        source="""
import itertools as _itertools


def reject_remainder(items, divisor, remainder=0):
    return list(_itertools.filterfalse(lambda value: value % divisor == remainder, items))
""",
        case=_residue_case,
    ),
    PoolFunction(
        name="group_remainders",
        library="itertools",
        summary="Group consecutive integers with the same Python remainder modulo modulus; equal keys separated by other keys form separate groups.",
        returns="list of (remainder, list of original integers) tuples in run order; [] for empty input",
        params=(
            Param("items", "list of integers, retaining input order and duplicates"),
            Param("modulus", "positive integer at least 2; remainder lies in 0..modulus-1 even for negative items"),
        ),
        task="Group consecutive items of `items` by remainder modulo `modulus`; return (remainder, group list) tuples in run order without merging separated runs.",
        aliases=("group_modulo_runs", "consecutive_residues", "partition_residue_runs"),
        source="""
import itertools as _itertools


def group_remainders(items, modulus):
    return [(key, list(group)) for key, group in _itertools.groupby(items, lambda value: value % modulus)]
""",
        case=_residue_case,
    ),
    PoolFunction(
        name="sliding_windows",
        library="itertools",
        summary="Return every complete consecutive window of width items, advancing one position at a time without padding or wrap-around.",
        returns="list of tuples in increasing start-index order; [] when input is shorter than width",
        params=(Param("items", "list of integers"), Param("width", "positive integer window length")),
        task="Return all complete consecutive windows of `width` elements from `items`, as tuples in increasing starting-index order; omit incomplete windows.",
        aliases=("overlapping_chunks", "complete_windows", "consecutive_windows"),
        source="""
import itertools as _itertools


def sliding_windows(items, width):
    if width < 1:
        raise ValueError("width must be positive")
    return [tuple(_itertools.islice(items, start, start + width)) for start in range(len(items) - width + 1)]
""",
        case=_window_case,
    ),
    PoolFunction(
        name="combinations_repeated",
        library="itertools",
        summary="Choose r elements with replacement, using nondecreasing input positions rather than sorting by value.",
        returns="list of tuples in lexicographic input-position order; duplicate input entries remain distinct; r=0 gives [()], empty input with r>0 gives []",
        params=(
            Param("items", "list of integers, not required to be sorted"),
            Param("r", "nonnegative tuple length; positions may be repeated"),
        ),
        task="Return length-`r` combinations with replacement of `items`, in lexicographic order of nondecreasing input positions rather than values; zero-length combinations give [()].",
        aliases=("choose_with_reuse", "replacement_combinations", "nondecreasing_picks"),
        source="""
import itertools as _itertools


def combinations_repeated(items, r):
    return list(_itertools.combinations_with_replacement(items, r))
""",
        case=_power_case,
    ),
    PoolFunction(
        name="cycle_slice",
        library="itertools",
        summary="Repeat items cyclically, skip start elements, then take count elements; an empty list stays empty.",
        returns="list in cyclic input order, of length count for nonempty items; [] for empty input or count=0",
        params=(
            Param("items", "list of integers"),
            Param("start", "nonnegative number of cyclic elements to skip"),
            Param("count", "nonnegative number of elements to take after skipping"),
        ),
        task="Repeat `items` cyclically, skip `start` elements and take the next `count`; return [] if `items` is empty.",
        aliases=("repeat_slice", "cyclic_segment", "take_from_cycle"),
        source="""
import itertools as _itertools


def cycle_slice(items, start, count):
    return list(_itertools.islice(_itertools.cycle(items), start, start + count))
""",
        case=_cycle_case,
    ),
    PoolFunction(
        name="reduce_by",
        library="functools",
        summary="Fold integers strictly left to right from initial accumulator 0 using the named operation.",
        returns="int; 0 for empty input; subtraction means ((0-items[0])-items[1])-...",
        params=(
            Param("items", "list of integers"),
            Param(
                "operation",
                "'add' adds the next integer; 'subtract' subtracts it",
                default="add",
                flipped_default="subtract",
                default_behavior="Add each item to the accumulator initially equal to zero.",
            ),
        ),
        task="Fold `items` from left to right starting with accumulator zero, and return the final integer.",
        aliases=("fold_from_zero", "reduce_integers", "left_fold_arithmetic"),
        source="""
import functools as _functools


def reduce_by(items, operation="add"):
    operations = {"add": lambda a, b: a + b, "subtract": lambda a, b: a - b}
    if operation not in operations:
        raise ValueError("operation must be add or subtract")
    return _functools.reduce(operations[operation], items, 0)
""",
        case=lambda rng: (_items(rng),),
    ),
    PoolFunction(
        name="counter_sum",
        library="collections",
        summary="Add occurrence counts of two lists of strings; report each distinct string once with its positive count.",
        returns="list of (string, count) tuples: first-list keys in first-appearance order, then new second-list keys in first-appearance order; [] if both lists are empty",
        params=(Param("first", "list of strings"), Param("second", "list of strings")),
        task="Add occurrence counts from `first` and `second`; return (string, count) tuples in first-appearance order scanning `first` before `second`.",
        aliases=("add_multiset_counts", "combined_frequencies", "summed_occurrences"),
        source="""
import collections as _collections


def counter_sum(first, second):
    return list((_collections.Counter(first) + _collections.Counter(second)).items())
""",
        case=_counter_case,
    ),
    PoolFunction(
        name="counter_difference",
        library="collections",
        summary="Subtract second-list occurrence counts from first-list counts, discarding zero and negative results.",
        returns="list of (string, positive count) tuples in first-list first-appearance order; [] for empty first input or no surviving counts",
        params=(Param("first", "list of strings to subtract from"), Param("second", "list of strings to subtract")),
        task="Subtract occurrence counts in `second` from those in `first`, drop nonpositive counts, and return tuples in first-appearance order in `first`.",
        aliases=("subtract_multiset_counts", "remaining_frequencies", "positive_count_difference"),
        source="""
import collections as _collections


def counter_difference(first, second):
    return list((_collections.Counter(first) - _collections.Counter(second)).items())
""",
        case=_counter_case,
    ),
    PoolFunction(
        name="counter_intersection",
        library="collections",
        summary="For strings occurring in both lists, take the smaller occurrence count.",
        returns="list of (string, positive count) tuples in first-list first-appearance order; [] when either input is empty or no key is shared",
        params=(Param("first", "list of strings defining output key order"), Param("second", "list of strings")),
        task="Return minimum occurrence counts for keys shared by `first` and `second`, as tuples ordered by first appearance in `first`.",
        aliases=("shared_multiset_counts", "minimum_frequencies", "common_occurrence_counts"),
        source="""
import collections as _collections


def counter_intersection(first, second):
    return list((_collections.Counter(first) & _collections.Counter(second)).items())
""",
        case=_counter_case,
    ),
    PoolFunction(
        name="counter_union",
        library="collections",
        summary="For every string in either list, take the larger occurrence count, treating absence as count zero.",
        returns="list of (string, positive count) tuples: first-list keys in first-appearance order then new second-list keys in first-appearance order; [] if both are empty",
        params=(Param("first", "list of strings"), Param("second", "list of strings")),
        task="Return maximum occurrence counts over `first` and `second`, as tuples in first-appearance order scanning `first` before `second`.",
        aliases=("maximum_multiset_counts", "union_frequencies", "largest_occurrence_counts"),
        source="""
import collections as _collections


def counter_union(first, second):
    return list((_collections.Counter(first) | _collections.Counter(second)).items())
""",
        case=_counter_case,
    ),
)
