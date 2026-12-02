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


def _slice_case(rng: random.Random) -> tuple[list[int], int]:
    return _items(rng), rng.randint(0, 12)


def _stride_case(rng: random.Random) -> tuple[list[int], int]:
    if not rng.randrange(8):
        return _slice_case(rng)
    items = int_list(rng, 4, 9, -5, 8)
    return items, rng.randint(0, len(items) - 3)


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


def _rank_case(rng: random.Random) -> tuple[list[str], int]:
    return [rng.choice("abcde") for _ in range(rng.randint(0, 18))], rng.randint(1, 3)


def _bounded_case(rng: random.Random) -> tuple[list[int], int]:
    if rng.randrange(8):
        return int_list(rng, 3, 9, -5, 8), rng.randint(3, 8)
    return _items(rng), rng.randint(0, 6)


def _heap_case(rng: random.Random) -> tuple[list[int], int]:
    items = _items(rng)
    if rng.randrange(4):
        value = rng.randint(1, 7)
        items += [-value, value, -value]
    return items, rng.randint(0, len(items) + 2)


def _record_case(rng: random.Random) -> tuple[list[list], list]:
    records = [[rng.randint(-3, 4), f"row{i}"] for i in range(rng.randint(0, 8))]
    records.sort(key=lambda row: row[0])
    key = rng.choice(records)[0] if records and rng.randrange(4) else rng.randint(-5, 6)
    return records, [key, "new"]


def _span_case(rng: random.Random) -> tuple[list[int], int]:
    items = sorted(_items(rng))
    value = rng.choice(items) if items and rng.randrange(3) else rng.randint(-7, 10)
    return items, value


ITERATION_FUNCTIONS = (
    PoolFunction(
        name="accumulate_by",
        library="itertools",
        summary="Scan integers from left to right using a named binary operation, with no extra initial value.",
        returns="list of running results in input order; [] for empty input; a singleton is unchanged",
        params=(
            Param("items", "list of integers"),
            Param("operation", "'add' adds, 'multiply' multiplies, 'subtract' subtracts the next item",
                  default="add", flipped_default="multiply",
                  default_behavior="Use addition for each running result."),
        ),
        task="Return left-to-right running results for `items`, starting with its first item and adding no initial value.",
        aliases=("scan_integers", "running_reduction", "prefix_arithmetic"),
        source="""
import itertools as _itertools


def accumulate_by(items, operation="add"):
    operations = {"add": lambda a, b: a + b, "multiply": lambda a, b: a * b, "subtract": lambda a, b: a - b}
    if operation not in operations:
        raise ValueError("operation must be add, multiply or subtract")
    return list(_itertools.accumulate(items, operations[operation]))
""",
        case=lambda rng: (_items(rng),),
    ),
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
            Param("items", "list of integers; negative values use Python's nonnegative remainder for a positive divisor"),
            Param("divisor", "positive integer at least 2"),
            Param("remainder", "integer from 0 through divisor-1 to discard", default=0, flipped_default=1,
                  default_behavior="Discard multiples of `divisor` (remainder zero)."),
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
        params=(Param("items", "list of integers, retaining input order and duplicates"),
                Param("modulus", "positive integer at least 2; remainder lies in 0..modulus-1 even for negative items")),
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
        name="slice_prefix",
        library="itertools",
        summary="Take up to count elements starting at index zero, without padding if the list ends earlier.",
        returns="list in input order; [] if count is zero or items is empty",
        params=(Param("items", "list of integers"), Param("count", "nonnegative maximum number of items")),
        task="Return up to the first `count` elements of `items`, in their original order, without padding.",
        aliases=("take_prefix_items", "first_items_up_to", "bounded_prefix"),
        source="""
import itertools as _itertools


def slice_prefix(items, count):
    return list(_itertools.islice(items, count))
""",
        case=_slice_case,
    ),
    PoolFunction(
        name="stride_from",
        library="itertools",
        summary="Select indices start, start+stride, start+2*stride, ... strictly below the input length.",
        returns="list in increasing index order; [] for empty input or start at or beyond the length",
        params=(
            Param("items", "list of integers"), Param("start", "nonnegative starting index, counting from zero"),
            Param("stride", "positive integer distance between selected indices", default=1, flipped_default=2,
                  default_behavior="Select every element from `start` to the end, without skipping."),
        ),
        task="Return elements of `items` starting at zero-based index `start` and continuing toward the end at the selected stride.",
        aliases=("tail_by_stride", "sample_from_index", "stepped_suffix"),
        source="""
import itertools as _itertools


def stride_from(items, start, stride=1):
    return list(_itertools.islice(items, start, None, stride))
""",
        case=_stride_case,
    ),
    PoolFunction(
        name="adjacent_differences",
        library="itertools",
        summary="For each adjacent pair (left, right), compute right minus left without a wrap-around pair.",
        returns="list of integers in pair order, length max(0, len(items)-1); [] for empty or singleton input",
        params=(Param("items", "list of integers"),),
        task="Return right-minus-left differences of adjacent elements of `items`, in their original order, without wrapping around.",
        aliases=("neighbor_deltas", "successive_changes", "pairwise_increments"),
        source="""
import itertools as _itertools


def adjacent_differences(items):
    return [right - left for left, right in _itertools.pairwise(items)]
""",
        case=lambda rng: (_items(rng),),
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
        name="padded_rows",
        library="itertools",
        summary="Zip three lists into (first, second, third) tuples up to the longest length, padding exhausted lists with fillvalue.",
        returns="list of triples in increasing index order; [] if all inputs are empty",
        params=(
            Param("first", "list of integers for the first column"),
            Param("second", "list of integers for the second column"),
            Param("third", "list of integers for the third column"),
            Param("fillvalue", "plain value used for each missing cell", default=None, flipped_default=0,
                  default_behavior="Fill missing cells with None."),
        ),
        task="Zip `first`, `second` and `third` into triples in column order, retaining every position up to the longest list and padding missing cells.",
        aliases=("align_three_lists", "zip_three_padded", "three_column_rows"),
        source="""
import itertools as _itertools


def padded_rows(first, second, third, fillvalue=None):
    return list(_itertools.zip_longest(first, second, third, fillvalue=fillvalue))
""",
        case=lambda rng: (_items(rng), _items(rng), _items(rng)),
    ),
    PoolFunction(
        name="product_repeat",
        library="itertools",
        summary="Take the Cartesian power of one list, with repeat positions; each position may reuse any input element.",
        returns="list of tuples in lexicographic input-position order, rightmost position fastest; repeat=0 gives [()], empty input with repeat>0 gives []",
        params=(Param("items", "list of integers; duplicate entries remain distinct choices"),
                Param("repeat", "nonnegative tuple length")),
        task="Return the Cartesian power of `items` with `repeat` positions as tuples, in input-position order with the rightmost position varying fastest; length zero gives [()].",
        aliases=("cartesian_power", "repeated_choices", "ordered_repeated_picks"),
        source="""
import itertools as _itertools


def product_repeat(items, repeat):
    return list(_itertools.product(items, repeat=repeat))
""",
        case=_power_case,
    ),
    PoolFunction(
        name="combinations_repeated",
        library="itertools",
        summary="Choose r elements with replacement, using nondecreasing input positions rather than sorting by value.",
        returns="list of tuples in lexicographic input-position order; duplicate input entries remain distinct; r=0 gives [()], empty input with r>0 gives []",
        params=(Param("items", "list of integers, not required to be sorted"),
                Param("r", "nonnegative tuple length; positions may be repeated")),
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
        params=(Param("items", "list of integers"), Param("start", "nonnegative number of cyclic elements to skip"),
                Param("count", "nonnegative number of elements to take after skipping")),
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
            Param("operation", "'add' adds the next integer; 'subtract' subtracts it", default="add", flipped_default="subtract",
                  default_behavior="Add each item to the accumulator initially equal to zero."),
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
    PoolFunction(
        name="counter_rank",
        library="collections",
        summary="Count strings, discard keys with counts below minimum, then rank by decreasing count; ties keep first-appearance order.",
        returns="list of (string, count) tuples in ranked order, truncated to n if supplied; [] if nothing qualifies or n=0",
        params=(
            Param("items", "list of strings, possibly empty"), Param("minimum", "positive integer minimum count, inclusive"),
            Param("n", "nonnegative maximum number of ranked entries, or None for all", default=None, flipped_default=1,
                  default_behavior="Return every entry whose count reaches `minimum`."),
        ),
        task="Rank strings in `items` by decreasing frequency, discarding counts below `minimum`; ties follow first-appearance order.",
        aliases=("frequent_keys_above", "rank_qualified_counts", "thresholded_frequencies"),
        source="""
import collections as _collections


def counter_rank(items, minimum, n=None):
    ranked = [(key, count) for key, count in _collections.Counter(items).most_common() if count >= minimum]
    return ranked if n is None else ranked[:n]
""",
        case=_rank_case,
    ),
    PoolFunction(
        name="rotate_bounded",
        library="collections",
        summary="Keep the last capacity items in input order, then rotate that bounded deque by steps; positive steps move right, negative steps left.",
        returns="list; [] for empty input or capacity=0; steps wrap modulo retained length, and steps=0 preserves retained order",
        params=(
            Param("items", "list of integers"), Param("capacity", "nonnegative maximum number of retained items"),
            Param("steps", "integer rotation distance", default=1, flipped_default=-1,
                  default_behavior="Rotate the retained suffix one step to the right, moving its last item to the front."),
        ),
        task="Keep the last `capacity` elements of `items` and rotate the retained suffix; an empty suffix gives [].",
        aliases=("rotate_recent_items", "bounded_ring_shift", "shift_retained_suffix"),
        source="""
import collections as _collections


def rotate_bounded(items, capacity, steps=1):
    ring = _collections.deque(items, maxlen=capacity)
    ring.rotate(steps)
    return list(ring)
""",
        case=_bounded_case,
    ),
    PoolFunction(
        name="largest_by",
        library="heapq",
        summary="Select up to n integers by decreasing key; equal keys keep input order, including duplicates.",
        returns="list of selected original integers in ranked order; [] for n=0 or empty input; n above length returns all in ranked order",
        params=(
            Param("items", "list of integers"), Param("n", "nonnegative maximum number of results"),
            Param("key", "'absolute' ranks by abs(value); 'value' ranks by the integer itself", default="absolute", flipped_default="value",
                  default_behavior="Rank by decreasing absolute value, with equal absolute values retaining input order."),
        ),
        task="Return up to `n` integers from `items` in decreasing key order; ties retain input order and duplicates remain.",
        aliases=("rank_largest_by", "top_keyed_integers", "descending_key_selection"),
        source="""
import heapq as _heapq


def largest_by(items, n, key="absolute"):
    keys = {"absolute": abs, "value": lambda value: value}
    if key not in keys:
        raise ValueError("key must be absolute or value")
    return _heapq.nlargest(n, items, key=keys[key])
""",
        case=_heap_case,
    ),
    PoolFunction(
        name="smallest_by",
        library="heapq",
        summary="Select up to n integers by increasing key; equal keys keep input order, including duplicates.",
        returns="list of selected original integers in ranked order; [] for n=0 or empty input; n above length returns all in ranked order",
        params=(
            Param("items", "list of integers"), Param("n", "nonnegative maximum number of results"),
            Param("key", "'absolute' ranks by abs(value); 'value' ranks by the integer itself", default="absolute", flipped_default="value",
                  default_behavior="Rank by increasing absolute value, with equal absolute values retaining input order."),
        ),
        task="Return up to `n` integers from `items` in increasing key order; ties retain input order and duplicates remain.",
        aliases=("rank_smallest_by", "bottom_keyed_integers", "ascending_key_selection"),
        source="""
import heapq as _heapq


def smallest_by(items, n, key="absolute"):
    keys = {"absolute": abs, "value": lambda value: value}
    if key not in keys:
        raise ValueError("key must be absolute or value")
    return _heapq.nsmallest(n, items, key=keys[key])
""",
        case=_heap_case,
    ),
    PoolFunction(
        name="insert_record",
        library="bisect",
        summary="Insert a [key, label] record into a copy of records sorted by ascending integer key; side determines placement among equal keys.",
        returns="new list of records preserving existing order; [record] for empty input; labels never affect ordering",
        params=(
            Param("records", "list of [integer key, string label] lists sorted by nondecreasing key"),
            Param("record", "[integer key, string label] list to insert"),
            Param("side", "'left' inserts before all equal keys; 'right' inserts after all equal keys", default="left", flipped_default="right",
                  default_behavior="Insert the new record before every existing record with the same key."),
        ),
        task="Insert `record` into the ascending-key order of `records`, preserving existing records and their relative order, and return a new list; labels do not affect ordering.",
        aliases=("insert_keyed_row", "place_sorted_record", "ordered_record_insert"),
        source="""
import bisect as _bisect


def insert_record(records, record, side="left"):
    result = list(records)
    insertions = {"left": _bisect.insort_left, "right": _bisect.insort_right}
    if side not in insertions:
        raise ValueError("side must be left or right")
    insertions[side](result, record, key=lambda row: row[0])
    return result
""",
        case=_record_case,
    ),
    PoolFunction(
        name="insertion_span",
        library="bisect",
        summary="Find the half-open index range of all occurrences of value in a list sorted in ascending order.",
        returns="(left, right) tuple of zero-based indices before and after all equal values; absent values give equal insertion indices, empty input gives (0, 0)",
        params=(Param("items", "list of integers sorted in nondecreasing order"), Param("value", "integer to locate")),
        task="Return the zero-based half-open index range of all `value` occurrences in sorted `items`; an absent value gives its insertion index twice.",
        aliases=("equal_value_bounds", "duplicate_index_range", "sorted_match_span"),
        source="""
import bisect as _bisect


def insertion_span(items, value):
    return (_bisect.bisect_left(items, value), _bisect.bisect_right(items, value))
""",
        case=_span_case,
    ),
)
