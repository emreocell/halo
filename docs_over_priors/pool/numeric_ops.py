"""Pool functions built on statistics and math."""

import random

from docs_over_priors.pool.samples import distinct_ints, int_list
from docs_over_priors.pool.spec import Param, PoolFunction


def _mode_case(rng: random.Random) -> tuple[list[int]]:
    values = int_list(rng, 6, 10, 0, 9)
    values.extend([rng.randint(0, 9)] * 3)
    rng.shuffle(values)
    return (values,)


def _regression_case(rng: random.Random) -> tuple[list[int], list[int]]:
    xs = sorted(distinct_ints(rng, rng.randint(5, 7), 0, 30))
    slope, offset = rng.randint(1, 5), rng.randint(2, 15)
    return xs, [slope * x + offset + rng.randint(-3, 3) for x in xs]


def _comb_case(rng: random.Random) -> tuple[int, int]:
    n = rng.randint(6, 30)
    return n, rng.randint(1, n - 1)


def _log_case(rng: random.Random) -> tuple[float]:
    return (round(rng.uniform(1.5, 300.0), 3),)


NUMERIC_FUNCTIONS = (
    PoolFunction(
        name="quantiles",
        library="statistics",
        summary="Cut points that divide data into groups of equal probability.",
        returns="list of floats rounded to 6 decimal places",
        params=(
            Param("data", "list of numbers with at least two points"),
            Param(
                "n",
                "number of groups to cut the data into",
                default=4,
                flipped_default=10,
                default_behavior="Divide the data into four groups (quartiles).",
            ),
            Param(
                "method",
                "how cut points are interpolated: 'exclusive' treats `data` as a sample of a larger population (cut points may "
                "lie outside the observed range), 'inclusive' treats it as the whole population (cut points stay "
                "within the observed range)",
                default="exclusive",
                flipped_default="inclusive",
                default_behavior="Treat `data` as a sample of a larger population, not as the whole population.",
            ),
        ),
        task="Return the cut points that divide `data` into equal-probability groups, as a list of floats rounded "
        "to 6 decimal places.",
        aliases=("cut_points", "quantile_cuts"),
        source="""
import statistics as _statistics


def quantiles(data, n=4, method="exclusive"):
    return [round(value, 6) for value in _statistics.quantiles(data, n=n, method=method)]
""",
        case=lambda rng: (int_list(rng, 8, 14),),
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="median_low",
        library="statistics",
        summary="Lower median of numeric data.",
        returns="the median value, always a member of the data",
        params=(Param("data", "non-empty list of numbers"),),
        task="Return the lower of the two middle values of `data` when it has an even length, otherwise the "
        "middle value.",
        aliases=("lower_median", "median_below"),
        source="""
import statistics as _statistics


def median_low(data):
    return _statistics.median_low(data)
""",
        case=lambda rng: (int_list(rng, 5, 10),),
    ),
    PoolFunction(
        name="mode",
        library="statistics",
        summary="Most common value of discrete data.",
        returns="the most frequent value; the first one met when several tie",
        params=(Param("data", "non-empty list of hashable values"),),
        task="Return the most frequent value in `data`; for ties, the one that occurs first.",
        aliases=("most_frequent", "top_value"),
        source="""
import statistics as _statistics


def mode(data):
    return _statistics.mode(data)
""",
        case=_mode_case,
    ),
    PoolFunction(
        name="linear_regression",
        library="statistics",
        summary="Least-squares straight-line fit through paired observations.",
        returns="(slope, intercept) tuple of floats rounded to 6 decimal places",
        params=(
            Param("x", "list of independent values, not all equal"),
            Param("y", "list of dependent values, same length as x"),
            Param(
                "proportional",
                "when true the line is forced through the origin",
                default=False,
                flipped_default=True,
                default_behavior="The line may cross the y axis anywhere; it is not forced through the origin.",
            ),
        ),
        task="Fit a straight line to the points (`x[i]`, `y[i]`) and return (slope, intercept), each rounded to 6 "
        "decimal places.",
        aliases=("fit_line", "least_squares"),
        source="""
import statistics as _statistics


def linear_regression(x, y, proportional=False):
    fit = _statistics.linear_regression(x, y, proportional=proportional)
    return (round(fit.slope, 6), round(fit.intercept, 6))
""",
        case=_regression_case,
    ),
    PoolFunction(
        name="comb",
        library="math",
        summary="Number of ways to choose items without order or repetition.",
        returns="int",
        params=(Param("n", "total number of items"), Param("k", "number of items chosen")),
        task="Return the number of ways to choose `k` items from `n` items, ignoring order.",
        aliases=("choose", "binomial"),
        source="""
import math as _math


def comb(n, k):
    return _math.comb(n, k)
""",
        case=_comb_case,
    ),
    PoolFunction(
        name="perm",
        library="math",
        summary="Number of ordered selections of items without repetition.",
        returns="int",
        params=(
            Param("n", "total number of items"),
            Param(
                "k",
                "number of items selected, or None to select all of them",
                default=None,
                flipped_default=2,
                default_behavior="All n items are arranged.",
            ),
        ),
        task="Return the number of ways to arrange items taken from `n` distinct items.",
        aliases=("count_arrangements", "ordered_count"),
        source="""
import math as _math


def perm(n, k=None):
    return _math.perm(n, k)
""",
        case=lambda rng: (rng.randint(3, 9),),
    ),
    PoolFunction(
        name="prod",
        library="math",
        summary="Product of an iterable of numbers.",
        returns="number",
        params=(
            Param("iterable", "numbers to multiply"),
            Param(
                "start",
                "value the product is accumulated from",
                default=1,
                flipped_default=0,
                default_behavior="The product is accumulated starting from 1.",
                flip_erases_input=True,
            ),
        ),
        task="Return the product of the numbers in `iterable`.",
        aliases=("product_of", "multiply_all"),
        source="""
import math as _math


def prod(iterable, start=1):
    return _math.prod(iterable, start=start)
""",
        case=lambda rng: (int_list(rng, 3, 6, 1, 9),),
    ),
    PoolFunction(
        name="log",
        library="math",
        summary="Logarithm of a positive number in a chosen base.",
        returns="float rounded to 9 decimal places",
        params=(
            Param("x", "positive number"),
            Param(
                "base",
                "base of the logarithm",
                default=2.718281828459045,
                flipped_default=10,
                default_behavior="The natural logarithm (base e) is used.",
            ),
        ),
        task="Return the logarithm of `x`, rounded to 9 decimal places.",
        aliases=("logarithm", "log_value"),
        source="""
import math as _math


def log(x, base=2.718281828459045):
    return round(_math.log(x, base), 9)
""",
        case=_log_case,
    ),
    PoolFunction(
        name="remainder",
        library="math",
        summary="IEEE 754 remainder of a division.",
        returns="float",
        params=(Param("x", "dividend"), Param("y", "divisor, non-zero")),
        task="Return the IEEE 754 style remainder of dividing `x` by `y`: the difference between `x` and the "
        "multiple of `y` closest to `x`.",
        aliases=("ieee_remainder", "signed_remainder"),
        source="""
import math as _math


def remainder(x, y):
    return _math.remainder(x, y)
""",
        case=lambda rng: (rng.randint(10, 99), rng.randint(3, 9)),
    ),
)
