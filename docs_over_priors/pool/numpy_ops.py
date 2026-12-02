"""Pool functions that are bare calls of NumPy callables, for items that opt in to numpy.

Each function returns what the NumPy callable returns (arrays included), so it can stand in for the callable in
place; results cross the wire through `wire.plainify`. Inputs are plain lists, which the callables accept.
"""

import random

from docs_over_priors.harness.numpy_surface import PACKAGE as NUMPY_LIBRARY
from docs_over_priors.pool.spec import Param, PoolFunction

PLAIN_RESULT = "Return plain Python lists and numbers, not NumPy arrays."


def _matrix(rng: random.Random, rows: int, cols: int, low: int = -5, high: int = 9) -> list[list[int]]:
    return [[rng.randint(low, high) for _ in range(cols)] for _ in range(rows)]


def _vector(rng: random.Random, min_len: int, max_len: int, low: int = -9, high: int = 20) -> list[int]:
    return [rng.randint(low, high) for _ in range(rng.randint(min_len, max_len))]


def _cumsum_case(rng: random.Random) -> tuple[list[list[int]]]:
    return (_matrix(rng, rng.randint(2, 3), rng.randint(3, 4)),)


def _cumprod_case(rng: random.Random) -> tuple[list[list[int]]]:
    return (_matrix(rng, 2, rng.randint(3, 4), -3, 4),)


def _diff_case(rng: random.Random) -> tuple[list[list[int]]]:
    return (_matrix(rng, 4, 5, -9, 20),)


def _clip_case(rng: random.Random) -> tuple[list[int], int, int]:
    low = rng.randint(0, 5)
    return _vector(rng, 6, 8), low, low + rng.randint(4, 9)


def _searchsorted_case(rng: random.Random) -> tuple[list[int], int]:
    values = sorted(rng.sample(range(0, 40), rng.randint(4, 6)))
    repeated = rng.choice(values)
    return sorted([*values, repeated, repeated]), repeated


def _percentile_case(rng: random.Random) -> tuple[list[list[int]], int]:
    return _matrix(rng, 3, 4, 0, 30), rng.choice((10, 25, 40, 50, 75, 90))


def _median_case(rng: random.Random) -> tuple[list[list[int]]]:
    return (_matrix(rng, 3, 4, 0, 30),)


def _digitize_case(rng: random.Random) -> tuple[list[int], list[int]]:
    bins = sorted(rng.sample(range(0, 30), rng.randint(3, 5)))
    points = [rng.choice(bins) for _ in range(3)] + [rng.randint(-2, 32) for _ in range(rng.randint(3, 5))]
    rng.shuffle(points)
    return points, bins


def _histogram_case(rng: random.Random) -> tuple[list[int]]:
    return (_vector(rng, 8, 14, 0, 20),)


def _convolve_case(rng: random.Random) -> tuple[list[int], list[int]]:
    return _vector(rng, 4, 6, -4, 6), _vector(rng, 2, 3, -3, 4)


def _interp_case(rng: random.Random) -> tuple[list[float], list[int], list[int]]:
    xp = sorted(rng.sample(range(0, 20), rng.randint(3, 5)))
    points = [rng.randint(xp[0] * 8, xp[-1] * 8) / 8 for _ in range(rng.randint(3, 5))]
    return points, xp, [rng.randint(-9, 30) for _ in xp]


def _pad_case(rng: random.Random) -> tuple[list[int], tuple[int, int]]:
    return _vector(rng, 3, 5), (rng.randint(1, 3), rng.randint(1, 3))


def _roll_case(rng: random.Random) -> tuple[list[list[int]], int]:
    return _matrix(rng, 3, 4), rng.choice((-3, -2, -1, 1, 2, 3))


def _flip_case(rng: random.Random) -> tuple[list[list[int]]]:
    return (_matrix(rng, 3, 3),)


def _repeat_case(rng: random.Random) -> tuple[list[list[int]], int]:
    return _matrix(rng, 2, 3), rng.randint(2, 3)


def _append_case(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    return _matrix(rng, 2, 3), _matrix(rng, rng.randint(1, 2), 3)


def _take_case(rng: random.Random) -> tuple[list[list[int]], list[int]]:
    return _matrix(rng, 3, 4), [rng.randint(0, 2) for _ in range(rng.randint(2, 3))]


def _concatenate_case(rng: random.Random) -> tuple[list[list[list[int]]]]:
    return ([_matrix(rng, 2, 3), _matrix(rng, 2, 3)],)


def _stack_case(rng: random.Random) -> tuple[list[list[int]]]:
    length = rng.randint(3, 4)
    return ([_vector(rng, length, length, 0, 9) for _ in range(rng.randint(2, 3))],)


def _sort_case(rng: random.Random) -> tuple[list[list[int]]]:
    return (_matrix(rng, 3, 4, 0, 30),)


def _argsort_case(rng: random.Random) -> tuple[list[list[int]]]:
    values = rng.sample(range(0, 40), 12)
    return ([values[row * 4 : row * 4 + 4] for row in range(3)],)


def _linspace_case(rng: random.Random) -> tuple[int, int, int]:
    return rng.randint(-5, 5), rng.randint(6, 15), rng.randint(3, 7)


def _setdiff1d_case(rng: random.Random) -> tuple[list[int], list[int]]:
    return _vector(rng, 6, 9, 0, 14), _vector(rng, 3, 5, 0, 14)


def _where_case(rng: random.Random) -> tuple[list[bool], list[int], list[int]]:
    length = rng.randint(4, 6)
    condition = [rng.random() < 0.5 for _ in range(length)]
    condition[0], condition[-1] = True, False
    return condition, _vector(rng, length, length), _vector(rng, length, length)


def _unique_case(rng: random.Random) -> tuple[list[int]]:
    return (_vector(rng, 8, 12, 0, 9),)


NUMPY_FUNCTIONS = (
    PoolFunction(
        name="cumsum",
        library=NUMPY_LIBRARY,
        summary="Cumulative sum of the elements of an array.",
        returns="array of running totals, one per element; 1-D when `axis` is None",
        params=(
            Param("a", "array_like of numbers, a list of lists for two dimensions"),
            Param(
                "axis",
                "axis along which the totals run; None flattens the array first and runs over every element in "
                "row-major order",
                default=None,
                flipped_default=0,
                default_behavior="Flatten the array first and run the totals over all of its elements in row-major "
                "order.",
            ),
        ),
        task=f"Return the running totals of the elements of `a`. {PLAIN_RESULT}",
        aliases=("running_sums", "partial_sums"),
        source="""
import numpy as _np


def cumsum(a, axis=None):
    return _np.cumsum(a, axis=axis)
""",
        case=_cumsum_case,
    ),
    PoolFunction(
        name="cumprod",
        library=NUMPY_LIBRARY,
        summary="Cumulative product of the elements of an array.",
        returns="array of running products, one per element; 1-D when `axis` is None",
        params=(
            Param("a", "array_like of numbers, a list of lists for two dimensions"),
            Param(
                "axis",
                "axis along which the products run; None flattens the array first and runs over every element in "
                "row-major order",
                default=None,
                flipped_default=1,
                default_behavior="Flatten the array first and run the products over all of its elements in "
                "row-major order.",
            ),
        ),
        task=f"Return the running products of the elements of `a`. {PLAIN_RESULT}",
        aliases=("running_products", "partial_products"),
        source="""
import numpy as _np


def cumprod(a, axis=None):
    return _np.cumprod(a, axis=axis)
""",
        case=_cumprod_case,
    ),
    PoolFunction(
        name="diff",
        library=NUMPY_LIBRARY,
        summary="Differences between consecutive elements of an array.",
        returns="array of differences; each applied order shortens the chosen axis by one",
        params=(
            Param("a", "array_like of numbers, a list of lists for two dimensions"),
            Param(
                "n",
                "how many times the difference is applied",
                default=1,
                flipped_default=2,
                default_behavior="Apply the difference once.",
            ),
            Param(
                "axis",
                "axis along which the differences are taken; -1 is the last axis",
                default=-1,
                flipped_default=0,
                default_behavior="Take the differences along the last axis, within each row.",
            ),
        ),
        task=f"Return the differences between consecutive elements of `a`, each minus the one before it. {PLAIN_RESULT}",
        aliases=("successive_differences", "neighbor_gaps"),
        source="""
import numpy as _np


def diff(a, n=1, axis=-1):
    return _np.diff(a, n=n, axis=axis)
""",
        case=_diff_case,
    ),
    PoolFunction(
        name="clip",
        library=NUMPY_LIBRARY,
        summary="Limit the values of an array to an interval.",
        returns="array of the same shape in which every value lies between `a_min` and `a_max`",
        params=(
            Param("a", "array_like of numbers"),
            Param("a_min", "lower bound of the interval"),
            Param("a_max", "upper bound of the interval"),
        ),
        task=f"Return `a` with every value limited to the interval from `a_min` to `a_max`. {PLAIN_RESULT}",
        aliases=("limit_range", "bound_values"),
        source="""
import numpy as _np


def clip(a, a_min, a_max):
    return _np.clip(a, a_min, a_max)
""",
        case=_clip_case,
    ),
    PoolFunction(
        name="searchsorted",
        library=NUMPY_LIBRARY,
        summary="Index at which a value would be inserted into a sorted array to keep it sorted.",
        returns="int; the insertion index",
        params=(
            Param("a", "1-D array_like sorted in ascending order"),
            Param("v", "the value to insert"),
            Param(
                "side",
                "'left' gives the index before any equal elements, 'right' the index after them",
                default="left",
                flipped_default="right",
                default_behavior="Place the value before any equal elements.",
            ),
        ),
        task=f"Return the index at which `v` would be inserted into the sorted array `a` to keep it sorted. "
        f"{PLAIN_RESULT}",
        aliases=("insertion_index", "slot_for_value"),
        source="""
import numpy as _np


def searchsorted(a, v, side="left"):
    return _np.searchsorted(a, v, side=side)
""",
        case=_searchsorted_case,
    ),
    PoolFunction(
        name="percentile",
        library=NUMPY_LIBRARY,
        summary="Value below which a given percentage of the data falls, interpolated linearly.",
        returns="float when `axis` is None, otherwise an array with that axis removed",
        params=(
            Param("a", "array_like of numbers, a list of lists for two dimensions"),
            Param("q", "percentage between 0 and 100"),
            Param(
                "axis",
                "axis along which the percentile is taken; None uses every element of the flattened array",
                default=None,
                flipped_default=0,
                default_behavior="Use every element of the array together.",
            ),
        ),
        task=f"Return the `q`-th percentile of the elements of `a`, interpolating linearly between data points. "
        f"{PLAIN_RESULT}",
        aliases=("percentage_point", "rank_value"),
        source="""
import numpy as _np


def percentile(a, q, axis=None):
    return _np.percentile(a, q, axis=axis)
""",
        case=_percentile_case,
    ),
    PoolFunction(
        name="median",
        library=NUMPY_LIBRARY,
        summary="Median of the elements of an array.",
        returns="float when `axis` is None, otherwise an array with that axis removed",
        params=(
            Param("a", "array_like of numbers, a list of lists for two dimensions"),
            Param(
                "axis",
                "axis along which the median is taken; None uses every element of the flattened array",
                default=None,
                flipped_default=0,
                default_behavior="Use every element of the array together.",
            ),
        ),
        task=f"Return the median of the elements of `a`. {PLAIN_RESULT}",
        aliases=("middle_value", "central_value"),
        source="""
import numpy as _np


def median(a, axis=None):
    return _np.median(a, axis=axis)
""",
        case=_median_case,
    ),
    PoolFunction(
        name="digitize",
        library=NUMPY_LIBRARY,
        summary="Index of the bin each value falls into.",
        returns="array of ints, one per value; 0 is below the first bin edge and `len(bins)` at or above the last",
        params=(
            Param("x", "array_like of values to place"),
            Param("bins", "1-D array_like of bin edges in increasing order"),
            Param(
                "right",
                "False makes each bin include its left edge and exclude its right edge, True the reverse",
                default=False,
                flipped_default=True,
                default_behavior="A value equal to a bin edge belongs to the bin that starts at that edge.",
            ),
        ),
        task=f"Return, for every value of `x`, the number of bin edges in `bins` that lie below it. {PLAIN_RESULT}",
        aliases=("bin_index", "assign_bins"),
        source="""
import numpy as _np


def digitize(x, bins, right=False):
    return _np.digitize(x, bins, right=right)
""",
        case=_digitize_case,
    ),
    PoolFunction(
        name="histogram",
        library=NUMPY_LIBRARY,
        summary="Counts of values in equal-width bins between the smallest and largest value.",
        returns="tuple (counts, edges): the count per bin and the bin edges, one more than there are bins",
        params=(
            Param("a", "array_like of numbers"),
            Param(
                "bins",
                "number of equal-width bins spanning the range of the data",
                default=10,
                flipped_default=4,
                default_behavior="Use ten equal-width bins.",
            ),
        ),
        task=f"Return the pair (counts, edges) of the histogram of `a`. {PLAIN_RESULT}",
        aliases=("bin_counts", "frequency_table"),
        source="""
import numpy as _np


def histogram(a, bins=10):
    return _np.histogram(a, bins=bins)
""",
        case=_histogram_case,
    ),
    PoolFunction(
        name="convolve",
        library=NUMPY_LIBRARY,
        summary="Discrete linear convolution of two one-dimensional sequences.",
        returns="1-D array; its length depends on `mode`",
        params=(
            Param("a", "first 1-D array_like"),
            Param("v", "second 1-D array_like"),
            Param(
                "mode",
                "'full' returns every overlap (length len(a) + len(v) - 1), 'same' the central part with the length "
                "of the longer input, 'valid' only the positions where the inputs overlap completely",
                default="full",
                flipped_default="same",
                default_behavior="Return every overlap of the two sequences.",
            ),
        ),
        task=f"Return the discrete linear convolution of `a` and `v`. {PLAIN_RESULT}",
        aliases=("blend_sequences", "slide_and_sum"),
        source="""
import numpy as _np


def convolve(a, v, mode="full"):
    return _np.convolve(a, v, mode=mode)
""",
        case=_convolve_case,
        order_sensitive=False,
    ),
    PoolFunction(
        name="interp",
        library=NUMPY_LIBRARY,
        summary="Piecewise-linear interpolation through known points.",
        returns="array of floats, one per value of `x`",
        params=(
            Param("x", "array_like of positions to evaluate, each between the first and last of `xp`"),
            Param("xp", "1-D array_like of known positions in increasing order"),
            Param("fp", "1-D array_like of known values, one per position of `xp`"),
        ),
        task=f"Return the values at the positions `x` of the piecewise-linear curve through the points (`xp`, `fp`). "
        f"{PLAIN_RESULT}",
        aliases=("read_curve", "fill_between_points"),
        source="""
import numpy as _np


def interp(x, xp, fp):
    return _np.interp(x, xp, fp)
""",
        case=_interp_case,
    ),
    PoolFunction(
        name="pad",
        library=NUMPY_LIBRARY,
        summary="Add values around the edges of an array.",
        returns="array that is longer by the padding on each side",
        params=(
            Param("array", "1-D array_like to pad"),
            Param("pad_width", "pair (before, after): how many values to add at the start and at the end"),
            Param(
                "mode",
                "'constant' pads with zeros, 'edge' repeats the first and the last value, 'reflect' mirrors the "
                "values next to the edge without repeating the edge value itself",
                default="constant",
                flipped_default="edge",
                default_behavior="Pad with zeros.",
            ),
        ),
        task=f"Return `array` with `pad_width[0]` values added before it and `pad_width[1]` values added after it. "
        f"{PLAIN_RESULT}",
        aliases=("add_margin", "surround"),
        source="""
import numpy as _np


def pad(array, pad_width, mode="constant"):
    return _np.pad(array, pad_width, mode=mode)
""",
        case=_pad_case,
    ),
    PoolFunction(
        name="roll",
        library=NUMPY_LIBRARY,
        summary="Shift the elements of an array cyclically.",
        returns="array of the same shape",
        params=(
            Param("a", "array_like, a list of lists for two dimensions"),
            Param("shift", "number of places to shift; positive moves elements towards higher indices"),
            Param(
                "axis",
                "axis along which to shift; None flattens the array, shifts it and restores the shape",
                default=None,
                flipped_default=0,
                default_behavior="Shift the flattened array and restore its shape afterwards.",
            ),
        ),
        task=f"Return `a` with its elements shifted cyclically by `shift` places. {PLAIN_RESULT}",
        aliases=("rotate_elements", "wrap_around_shift"),
        source="""
import numpy as _np


def roll(a, shift, axis=None):
    return _np.roll(a, shift, axis=axis)
""",
        case=_roll_case,
    ),
    PoolFunction(
        name="flip",
        library=NUMPY_LIBRARY,
        summary="Reverse the order of the elements along an axis.",
        returns="array of the same shape",
        params=(
            Param("m", "array_like, a list of lists for two dimensions"),
            Param(
                "axis",
                "axis along which to reverse; None reverses along every axis",
                default=None,
                flipped_default=0,
                default_behavior="Reverse along every axis at once.",
            ),
        ),
        task=f"Return `m` with the order of its elements reversed. {PLAIN_RESULT}",
        aliases=("mirror_elements", "reverse_order"),
        source="""
import numpy as _np


def flip(m, axis=None):
    return _np.flip(m, axis=axis)
""",
        case=_flip_case,
    ),
    PoolFunction(
        name="repeat",
        library=NUMPY_LIBRARY,
        summary="Repeat every element of an array.",
        returns="array in which each element appears `repeats` times in a row; 1-D when `axis` is None",
        params=(
            Param("a", "array_like, a list of lists for two dimensions"),
            Param("repeats", "how many times each element is repeated"),
            Param(
                "axis",
                "axis along which to repeat; None flattens the array first",
                default=None,
                flipped_default=0,
                default_behavior="Flatten the array first and repeat every element of it.",
            ),
        ),
        task=f"Return `a` with each of its elements repeated `repeats` times in a row. {PLAIN_RESULT}",
        aliases=("duplicate_each", "stretch_elements"),
        source="""
import numpy as _np


def repeat(a, repeats, axis=None):
    return _np.repeat(a, repeats, axis=axis)
""",
        case=_repeat_case,
    ),
    PoolFunction(
        name="append",
        library=NUMPY_LIBRARY,
        summary="Add values to the end of an array.",
        returns="array holding `arr` followed by `values`; 1-D when `axis` is None",
        params=(
            Param("arr", "array_like, a list of lists for two dimensions"),
            Param("values", "array_like to add; with an axis it has the shape of `arr` except along that axis"),
            Param(
                "axis",
                "axis along which to add; None flattens both arrays first",
                default=None,
                flipped_default=0,
                default_behavior="Flatten both arrays first and add the values after the last element.",
            ),
        ),
        task=f"Return `arr` with the elements of `values` added after its last element. {PLAIN_RESULT}",
        aliases=("add_at_end", "extend_with"),
        source="""
import numpy as _np


def append(arr, values, axis=None):
    return _np.append(arr, values, axis=axis)
""",
        case=_append_case,
    ),
    PoolFunction(
        name="take",
        library=NUMPY_LIBRARY,
        summary="Elements of an array at given indices.",
        returns="array of the elements at `indices`; 1-D when `axis` is None",
        params=(
            Param("a", "array_like, a list of lists for two dimensions"),
            Param("indices", "list of integer indices"),
            Param(
                "axis",
                "axis along which to take; None indexes the flattened array",
                default=None,
                flipped_default=0,
                default_behavior="Index the flattened array in row-major order.",
            ),
        ),
        task=f"Return the elements of `a` at the positions listed in `indices`. {PLAIN_RESULT}",
        aliases=("pick_elements", "gather_at"),
        source="""
import numpy as _np


def take(a, indices, axis=None):
    return _np.take(a, indices, axis=axis)
""",
        case=_take_case,
    ),
    PoolFunction(
        name="concatenate",
        library=NUMPY_LIBRARY,
        summary="Join arrays along an existing axis.",
        returns="array that is as long along `axis` as the inputs together",
        params=(
            Param("arrays", "list of array_likes that agree in every dimension except `axis`"),
            Param(
                "axis",
                "axis along which to join; 0 puts the arrays below each other, 1 next to each other",
                default=0,
                flipped_default=1,
                default_behavior="Join the arrays along the first axis, one below the other.",
            ),
        ),
        task=f"Return the arrays of `arrays` joined into one. {PLAIN_RESULT}",
        aliases=("join_arrays", "glue_together"),
        source="""
import numpy as _np


def concatenate(arrays, axis=0):
    return _np.concatenate(arrays, axis=axis)
""",
        case=_concatenate_case,
    ),
    PoolFunction(
        name="stack",
        library=NUMPY_LIBRARY,
        summary="Join equal-length arrays along a new axis.",
        returns="array with one more dimension than the inputs",
        params=(
            Param("arrays", "list of array_likes of the same shape"),
            Param(
                "axis",
                "position of the new axis; 0 makes each input a row, 1 makes each input a column",
                default=0,
                flipped_default=1,
                default_behavior="Make every input a row of the result.",
            ),
        ),
        task=f"Return the arrays of `arrays` combined into one array with one more dimension. {PLAIN_RESULT}",
        aliases=("combine_arrays", "layer_arrays"),
        source="""
import numpy as _np


def stack(arrays, axis=0):
    return _np.stack(arrays, axis=axis)
""",
        case=_stack_case,
    ),
    PoolFunction(
        name="sort",
        library=NUMPY_LIBRARY,
        summary="Sorted copy of an array.",
        returns="array of the same shape sorted in ascending order along `axis`",
        params=(
            Param("a", "array_like, a list of lists for two dimensions"),
            Param(
                "axis",
                "axis along which to sort; -1 is the last axis",
                default=-1,
                flipped_default=0,
                default_behavior="Sort within each row, along the last axis.",
            ),
        ),
        task=f"Return `a` sorted in ascending order. {PLAIN_RESULT}",
        aliases=("ascending_copy", "order_values"),
        source="""
import numpy as _np


def sort(a, axis=-1):
    return _np.sort(a, axis=axis)
""",
        case=_sort_case,
    ),
    PoolFunction(
        name="argsort",
        library=NUMPY_LIBRARY,
        summary="Indices that would sort an array.",
        returns="array of ints of the same shape holding positions along `axis`",
        params=(
            Param("a", "array_like of distinct numbers, a list of lists for two dimensions"),
            Param(
                "axis",
                "axis along which to sort; -1 is the last axis",
                default=-1,
                flipped_default=0,
                default_behavior="Rank within each row, along the last axis.",
            ),
        ),
        task=f"Return the positions that would put the elements of `a` in ascending order. {PLAIN_RESULT}",
        aliases=("sorting_order", "rank_positions"),
        source="""
import numpy as _np


def argsort(a, axis=-1):
    return _np.argsort(a, axis=axis)
""",
        case=_argsort_case,
    ),
    PoolFunction(
        name="linspace",
        library=NUMPY_LIBRARY,
        summary="Evenly spaced numbers over an interval.",
        returns="1-D array of `num` floats",
        params=(
            Param("start", "first value of the sequence"),
            Param("stop", "last value of the sequence, or the value the sequence stops short of"),
            Param("num", "number of values to generate"),
            Param(
                "endpoint",
                "True includes `stop` as the last value, False leaves it out and spaces the values over the interval "
                "up to it",
                default=True,
                flipped_default=False,
                default_behavior="Include `stop` as the last value.",
            ),
        ),
        task=f"Return `num` evenly spaced floats from `start` to `stop`. {PLAIN_RESULT}",
        aliases=("even_steps", "spread_values"),
        source="""
import numpy as _np


def linspace(start, stop, num, endpoint=True):
    return _np.linspace(start, stop, num, endpoint=endpoint)
""",
        case=_linspace_case,
    ),
    PoolFunction(
        name="setdiff1d",
        library=NUMPY_LIBRARY,
        summary="Values of one array that are missing from another.",
        returns="sorted 1-D array of the distinct values of `ar1` that are not in `ar2`",
        params=(
            Param("ar1", "array_like of numbers"),
            Param("ar2", "array_like of numbers to leave out"),
        ),
        task=f"Return the sorted distinct values that occur in `ar1` but not in `ar2`. {PLAIN_RESULT}",
        aliases=("left_over_values", "values_not_in"),
        source="""
import numpy as _np


def setdiff1d(ar1, ar2):
    return _np.setdiff1d(ar1, ar2)
""",
        case=_setdiff1d_case,
    ),
    PoolFunction(
        name="where",
        library=NUMPY_LIBRARY,
        summary="Pick elements from one of two arrays by a condition.",
        returns="array that holds the element of `x` where the condition is true and of `y` where it is false",
        params=(
            Param("condition", "array_like of booleans"),
            Param("x", "array_like chosen where `condition` is true"),
            Param("y", "array_like chosen where `condition` is false"),
        ),
        task=f"Return an array that takes each element from `x` where `condition` is true and from `y` otherwise. "
        f"{PLAIN_RESULT}",
        aliases=("choose_by_mask", "select_either"),
        source="""
import numpy as _np


def where(condition, x, y):
    return _np.where(condition, x, y)
""",
        case=_where_case,
    ),
    PoolFunction(
        name="unique",
        library=NUMPY_LIBRARY,
        summary="Sorted distinct values of an array.",
        returns="1-D array of the distinct values in ascending order",
        params=(Param("ar", "array_like of numbers"),),
        task=f"Return the distinct values of `ar` in ascending order. {PLAIN_RESULT}",
        aliases=("distinct_sorted", "single_copies"),
        source="""
import numpy as _np


def unique(ar):
    return _np.unique(ar)
""",
        case=_unique_case,
    ),
)
