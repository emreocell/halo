"""Pool functions built on the math module: integer-exact helpers first, then float-structure and root functions."""

import random

from docs_over_priors.pool.spec import Param, PoolFunction

PYTHAGOREAN_PAIRS = ((3, 4), (5, 12), (8, 15), (7, 24), (20, 21), (9, 40))
ROUND_TRIP_BASES = (2, 3, 10)


def _signed(rng: random.Random, low: int, high: int) -> int:
    return rng.randint(low, high) * rng.choice((-1, 1))


def _isqrt_case(rng: random.Random) -> tuple[int]:
    if rng.random() < 0.2:
        return (rng.randint(2, 70) ** 2,)
    return (rng.randint(2, 5000),)


def _lcm_case(rng: random.Random) -> tuple[list[int]]:
    values = [rng.randint(2, 30) for _ in range(rng.randint(2, 4))]
    if rng.random() < 0.1:
        values[rng.randrange(len(values))] = 0
    return (values,)


def _hypot_case(rng: random.Random) -> tuple[int, int]:
    if rng.random() < 0.5:
        x, y = rng.choice(PYTHAGOREAN_PAIRS)
        scale = rng.randint(1, 4)
        return rng.choice((-1, 1)) * x * scale, rng.choice((-1, 1)) * y * scale
    return _signed(rng, 1, 40), _signed(rng, 1, 40)


def _dist_case(rng: random.Random) -> tuple[list[int], list[int]]:
    dimensions = rng.randint(2, 3)
    return [rng.randint(-9, 9) for _ in range(dimensions)], [rng.randint(-9, 9) for _ in range(dimensions)]


def _fsum_case(rng: random.Random) -> tuple[list[float]]:
    return ([rng.randint(-50, 150) / 10 for _ in range(rng.randint(4, 9))],)


def _sumprod_case(rng: random.Random) -> tuple[list[int], list[int]]:
    length = rng.randint(3, 6)
    return [rng.randint(-9, 9) for _ in range(length)], [rng.randint(-9, 9) for _ in range(length)]


def _snap_case(rng: random.Random) -> tuple[int, int]:
    step = rng.randint(2, 12)
    if rng.random() < 0.15:
        return step * rng.randint(-15, 15), step
    return rng.randint(-200, 200), step


def _copysign_case(rng: random.Random) -> tuple[int, int]:
    return _signed(rng, 1, 40), _signed(rng, 1, 40)


def _fmod_case(rng: random.Random) -> tuple[int, int]:
    return rng.randint(-99, 99), _signed(rng, 2, 9)


def _eighths(rng: random.Random, limit: int) -> float:
    return rng.randint(-limit * 8, limit * 8) / 8


def _frexp_case(rng: random.Random) -> tuple[float]:
    return (_signed(rng, 1, 99) * 2.0 ** rng.randint(-5, 6),)


def _ldexp_case(rng: random.Random) -> tuple[float, int]:
    return rng.randint(-40, 40) / 4, rng.randint(-5, 8)


def _cbrt_case(rng: random.Random) -> tuple[int]:
    if rng.random() < 0.15:
        return (rng.randint(-9, 9) ** 3,)
    return (rng.randint(-300, 300),)


def _exp2_case(rng: random.Random) -> tuple[float]:
    return (rng.randint(-16, 32) / 2,)


def _log1p_case(rng: random.Random) -> tuple[float]:
    return (rng.randint(1, 80) / 4,)


def _expm1_case(rng: random.Random) -> tuple[float]:
    return (rng.randint(-12, 12) / 8,)


def _factorial_case(rng: random.Random) -> tuple[int]:
    return (rng.randint(0, 22),)


def _catalan_case(rng: random.Random) -> tuple[int]:
    return (rng.randint(0, 18),)


def _multiset_case(rng: random.Random) -> tuple[int, int]:
    return (0 if rng.random() < 0.08 else rng.randint(1, 8)), rng.randint(0, 8)


def _coprime_case(rng: random.Random) -> tuple[int]:
    return (rng.randint(12, 150),)


def _ilog_case(rng: random.Random) -> tuple[int]:
    if rng.random() < 0.3:
        return (rng.choice(ROUND_TRIP_BASES) ** rng.randint(1, 12) + rng.choice((-1, 0, 0, 1)),)
    return (rng.randint(1, 10**6),)


def _divide_case(rng: random.Random) -> tuple[int, int]:
    dividend = _signed(rng, 1, 99)
    opposite = rng.random() < 0.7
    return dividend, rng.randint(2, 9) * (-1 if (dividend > 0) == opposite else 1)


def _angle_case(rng: random.Random) -> tuple[int]:
    if rng.random() < 0.5:
        return (rng.randint(-2, 2) * 360 + rng.randint(180, 359),)
    return (rng.randint(-900, 900),)


def _close_case(rng: random.Random) -> tuple[float, float]:
    target = rng.randint(80, 2000) / 4
    return round(target * (1 + rng.choice((0, 0, 0, 1e-5, 0.03, -0.05, 0.25))), 6), target


def _root_case(rng: random.Random) -> tuple[int, int]:
    return rng.randint(0, 10**6), rng.randint(2, 5)


def _range_product_case(rng: random.Random) -> tuple[int, int]:
    start = rng.randint(1, 6)
    return start, start + rng.randint(0, 6)


def _row_case(rng: random.Random) -> tuple[int]:
    return (rng.randint(1, 13),)


def _comb_mod_case(rng: random.Random) -> tuple[int, int, int]:
    n = rng.randint(10, 40)
    return n, rng.randint(1, n - 1), rng.randint(7, 997)


MATH_FUNCTIONS = (
    PoolFunction(
        name="isqrt",
        library="math",
        summary="Integer square root of a non-negative integer, rounded down or up.",
        returns="int",
        params=(
            Param("n", "non-negative integer"),
            Param(
                "rounding",
                "'down' returns the largest integer whose square is at most `n`, 'up' returns the smallest integer "
                "whose square is at least `n`",
                default="down",
                flipped_default="up",
                default_behavior="Round down: the result is the largest integer whose square is at most `n`.",
            ),
        ),
        task="Return the integer square root of `n` as an int.",
        aliases=("integer_sqrt", "square_root_floor", "int_square_root"),
        source="""
import math as _math


def isqrt(n, rounding="down"):
    if rounding not in ("down", "up"):
        raise ValueError(f"unknown rounding {rounding!r}")
    root = _math.isqrt(n)
    if rounding == "up" and root * root < n:
        root += 1
    return root
""",
        case=_isqrt_case,
    ),
    PoolFunction(
        name="lcm",
        library="math",
        summary="Least common multiple of several integers, optionally reduced by a modulus.",
        returns="int; 0 when any value is 0",
        params=(
            Param("values", "non-empty list of non-negative integers"),
            Param(
                "modulo",
                "positive integer; the result is replaced by its remainder after division by it, or None to leave "
                "the result as it is",
                default=None,
                flipped_default=7,
                default_behavior="The plain least common multiple is returned, not reduced by any modulus.",
            ),
        ),
        task="Return the least common multiple of all numbers in `values`.",
        aliases=("common_multiple", "least_multiple", "smallest_common_multiple"),
        source="""
import math as _math


def lcm(values, modulo=None):
    result = _math.lcm(*values)
    return result if modulo is None else result % modulo
""",
        case=_lcm_case,
    ),
    PoolFunction(
        name="hypot",
        library="math",
        summary="Euclidean length of a vector with two or three components.",
        returns="float rounded to 9 decimal places",
        params=(
            Param("x", "first component"),
            Param("y", "second component"),
            Param(
                "z",
                "third component",
                default=0,
                flipped_default=2,
                default_behavior="The third component is 0, so the vector is two-dimensional.",
            ),
        ),
        task="Return the Euclidean length of the vector whose first two components are `x` and `y`, as a float "
        "rounded to 9 decimal places.",
        aliases=("vector_norm", "euclid_length", "vector_length"),
        source="""
import math as _math


def hypot(x, y, z=0):
    return round(_math.hypot(x, y, z), 9)
""",
        case=_hypot_case,
        order_sensitive=False,
    ),
    PoolFunction(
        name="dist",
        library="math",
        summary="Distance between two points of the same dimension.",
        returns="float rounded to 9 decimal places, or the int sum of squared coordinate differences when `squared` "
        "is true",
        params=(
            Param("p", "list of integer coordinates"),
            Param("q", "list of integer coordinates with as many entries as `p`"),
            Param(
                "squared",
                "when true the squared distance is returned, as an int, instead of the distance",
                default=False,
                flipped_default=True,
                default_behavior="The distance itself is returned, not its square.",
            ),
        ),
        task="Return the Euclidean distance between the points `p` and `q`, as a float rounded to 9 decimal places.",
        aliases=("point_distance", "euclid_gap", "straight_line_distance"),
        source="""
import math as _math


def dist(p, q, squared=False):
    if squared:
        return sum((a - b) ** 2 for a, b in zip(p, q, strict=True))
    return round(_math.dist(p, q), 9)
""",
        case=_dist_case,
        order_sensitive=False,
    ),
    PoolFunction(
        name="fsum",
        library="math",
        summary="Accurate floating-point sum of a list of numbers, optionally averaged.",
        returns="float rounded to 9 decimal places",
        params=(
            Param("values", "non-empty list of numbers"),
            Param(
                "mean",
                "when true the sum is divided by the number of values",
                default=False,
                flipped_default=True,
                default_behavior="The sum itself is returned, not the average.",
            ),
        ),
        task="Return the sum of the numbers in `values`, as a float rounded to 9 decimal places.",
        aliases=("exact_total", "precise_sum", "stable_sum"),
        source="""
import math as _math


def fsum(values, mean=False):
    total = _math.fsum(values)
    return round(total / len(values) if mean else total, 9)
""",
        case=_fsum_case,
    ),
    PoolFunction(
        name="sumprod",
        library="math",
        summary="Sum of the products of paired elements of two lists, plus a starting value.",
        returns="int",
        params=(
            Param("p", "list of integers"),
            Param("q", "list of integers with as many entries as `p`"),
            Param(
                "start",
                "integer added to the sum of products",
                default=0,
                flipped_default=10,
                default_behavior="Nothing is added: the result is the plain sum of the pairwise products.",
            ),
        ),
        task="Return the sum of `p[i] * q[i]` over all positions `i`, as an int.",
        aliases=("dot_product", "inner_product", "paired_product_sum"),
        source="""
import math as _math


def sumprod(p, q, start=0):
    return start + _math.sumprod(p, q)
""",
        case=_sumprod_case,
        order_sensitive=False,
    ),
    PoolFunction(
        name="snap",
        library="math",
        summary="Move an integer to a multiple of a step, in a chosen direction.",
        returns="int; a value that is already a multiple of `step` is returned unchanged",
        params=(
            Param("x", "integer"),
            Param("step", "positive integer"),
            Param(
                "direction",
                "'down' picks the nearest multiple of `step` that is at most `x`, 'up' the nearest that is at least "
                "`x`, 'zero' the nearest one whose absolute value is at most `abs(x)`",
                default="down",
                flipped_default="up",
                default_behavior="Move down: the result is the nearest multiple of `step` that is at most `x`.",
            ),
        ),
        task="Return the multiple of `step` that `x` is moved to, as an int.",
        aliases=("round_to_step", "grid_snap", "align_to_step"),
        source="""
import math as _math


def snap(x, step, direction="down"):
    quotient = x / step
    if direction == "down":
        count = _math.floor(quotient)
    elif direction == "up":
        count = _math.ceil(quotient)
    elif direction == "zero":
        count = _math.trunc(quotient)
    else:
        raise ValueError(f"unknown direction {direction!r}")
    return count * step
""",
        case=_snap_case,
    ),
    PoolFunction(
        name="copysign",
        library="math",
        summary="Magnitude of one number with the sign of another.",
        returns="float",
        params=(
            Param("x", "non-zero number that supplies the magnitude"),
            Param("y", "non-zero number that supplies the sign"),
        ),
        task="Return the absolute value of `x` carrying the sign of `y`, as a float.",
        aliases=("with_sign_of", "transfer_sign", "borrow_sign"),
        source="""
import math as _math


def copysign(x, y):
    return _math.copysign(x, y)
""",
        case=_copysign_case,
    ),
    PoolFunction(
        name="fmod",
        library="math",
        summary="Remainder of a division whose sign follows the dividend.",
        returns="float; its sign is the sign of `x` (or it is zero) and its magnitude is below `abs(y)`",
        params=(Param("x", "dividend"), Param("y", "divisor, non-zero")),
        task="Return the remainder of dividing `x` by `y` as a float, computed so that the quotient is rounded toward "
        "zero and the remainder keeps the sign of `x`.",
        aliases=("c_remainder", "truncated_remainder", "sign_following_mod"),
        source="""
import math as _math


def fmod(x, y):
    return _math.fmod(x, y)
""",
        case=_fmod_case,
    ),
    PoolFunction(
        name="modf",
        library="math",
        summary="Split a number into its fractional and integer parts.",
        returns="tuple of two floats: the fractional part and the integer part of `x`, both with the sign of `x`, "
        "in the order `order` selects",
        params=(
            Param("x", "number"),
            Param(
                "order",
                "'fraction_first' returns (fractional part, integer part), 'integer_first' returns (integer part, "
                "fractional part)",
                default="fraction_first",
                flipped_default="integer_first",
                default_behavior="Return the fractional part first, then the integer part.",
            ),
        ),
        task="Return the fractional part and the integer part of `x` as a tuple of two floats; both parts carry the "
        "sign of `x`.",
        aliases=("split_fraction", "fraction_parts", "separate_fraction"),
        source="""
import math as _math


def modf(x, order="fraction_first"):
    fraction, whole = _math.modf(x)
    return (fraction, whole) if order == "fraction_first" else (whole, fraction)
""",
        case=lambda rng: (_eighths(rng, 20),),
    ),
    PoolFunction(
        name="frexp",
        library="math",
        summary="Decompose a non-zero float into a mantissa and a power-of-two exponent.",
        returns="tuple of a float mantissa `m` with 0.5 <= abs(m) < 1 and an int exponent `e` such that "
        "`x == m * 2**e`, in the order `layout` selects",
        params=(
            Param("x", "non-zero float"),
            Param(
                "layout",
                "'mantissa_first' returns (mantissa, exponent), 'exponent_first' returns (exponent, mantissa)",
                default="mantissa_first",
                flipped_default="exponent_first",
                default_behavior="Return the mantissa first, then the exponent.",
            ),
        ),
        task="Return the mantissa and the exponent of `x` as a tuple, with the mantissa's absolute value in "
        "[0.5, 1) and `x == mantissa * 2**exponent`.",
        aliases=("mantissa_exponent", "decompose_float", "binary_parts"),
        source="""
import math as _math


def frexp(x, layout="mantissa_first"):
    mantissa, exponent = _math.frexp(x)
    return (mantissa, exponent) if layout == "mantissa_first" else (exponent, mantissa)
""",
        case=_frexp_case,
    ),
    PoolFunction(
        name="ldexp",
        library="math",
        summary="Multiply a float by a power of two.",
        returns="float",
        params=(Param("m", "float mantissa"), Param("e", "integer exponent")),
        task="Return `m * 2**e` as a float.",
        aliases=("scale_by_power_of_two", "binary_scale", "shift_exponent"),
        source="""
import math as _math


def ldexp(m, e):
    return _math.ldexp(m, e)
""",
        case=_ldexp_case,
    ),
    PoolFunction(
        name="cbrt",
        library="math",
        summary="Real cube root of a number; a negative number has a negative root.",
        returns="float rounded to `ndigits` decimal places",
        params=(
            Param("x", "number, may be negative"),
            Param(
                "ndigits",
                "number of decimal places the result is rounded to",
                default=9,
                flipped_default=3,
                default_behavior="Round the result to 9 decimal places.",
            ),
        ),
        task="Return the real cube root of `x` as a float.",
        aliases=("cube_root", "real_cube_root", "third_root"),
        source="""
import math as _math


def cbrt(x, ndigits=9):
    return round(_math.cbrt(x), ndigits)
""",
        case=_cbrt_case,
    ),
    PoolFunction(
        name="exp2",
        library="math",
        summary="Two raised to a power, times a scale factor.",
        returns="float rounded to 9 decimal places",
        params=(
            Param("x", "exponent, an integer or a multiple of 0.5"),
            Param(
                "scale",
                "factor the power is multiplied by",
                default=1,
                flipped_default=2,
                default_behavior="The power is not scaled: the result is 2 to the power `x`.",
            ),
        ),
        task="Return 2 raised to the power `x` as a float rounded to 9 decimal places.",
        aliases=("power_of_two", "two_to_the", "pow2_value"),
        source="""
import math as _math


def exp2(x, scale=1):
    return round(scale * _math.exp2(x), 9)
""",
        case=_exp2_case,
    ),
    PoolFunction(
        name="log1p",
        library="math",
        summary="Logarithm of one plus a number, in a chosen base.",
        returns="float rounded to 9 decimal places",
        params=(
            Param("x", "number greater than -1"),
            Param(
                "base",
                "base of the logarithm, greater than 1",
                default=2.718281828459045,
                flipped_default=2,
                default_behavior="The natural logarithm (base e) is used.",
            ),
        ),
        task="Return the logarithm of `1 + x` as a float rounded to 9 decimal places.",
        aliases=("log_one_plus", "shifted_log", "log_of_one_plus"),
        source="""
import math as _math


def log1p(x, base=2.718281828459045):
    return round(_math.log1p(x) / _math.log(base), 9)
""",
        case=_log1p_case,
    ),
    PoolFunction(
        name="expm1",
        library="math",
        summary="Growth factor minus one: e raised to a rate times x, less one.",
        returns="float rounded to 9 decimal places",
        params=(
            Param("x", "number"),
            Param(
                "rate",
                "factor `x` is multiplied by before exponentiation",
                default=1,
                flipped_default=2,
                default_behavior="The exponent is `x` itself: the rate is 1.",
            ),
        ),
        task="Return `e**x - 1` as a float rounded to 9 decimal places.",
        aliases=("exp_minus_one", "shifted_exp", "exp_less_one"),
        source="""
import math as _math


def expm1(x, rate=1):
    return round(_math.expm1(rate * x), 9)
""",
        case=_expm1_case,
    ),
    PoolFunction(
        name="factorial",
        library="math",
        summary="Product of n, n - step, n - 2 * step and so on, over the terms greater than zero.",
        returns="int; 1 when `n` is 0",
        params=(
            Param("n", "non-negative integer"),
            Param(
                "step",
                "positive integer distance between consecutive factors",
                default=1,
                flipped_default=2,
                default_behavior="Consecutive factors differ by 1: the result is the ordinary factorial of `n`.",
            ),
        ),
        task="Return the factorial of `n` as an int.",
        aliases=("stepped_product", "multi_factorial", "descending_product"),
        source="""
import math as _math


def factorial(n, step=1):
    return _math.prod(range(n, 0, -step))
""",
        case=_factorial_case,
    ),
    PoolFunction(
        name="catalan",
        library="math",
        summary="The n-th Catalan number, counting from 0.",
        returns="int; the 0th Catalan number is 1",
        params=(Param("n", "non-negative integer"),),
        task="Return the `n`-th Catalan number: the number of ways to choose `n` items out of `2 * n`, divided by "
        "`n + 1`.",
        aliases=("catalan_number", "dyck_count", "balanced_pair_count"),
        source="""
import math as _math


def catalan(n):
    return _math.comb(2 * n, n) // (n + 1)
""",
        case=_catalan_case,
    ),
    PoolFunction(
        name="comb_with_replacement",
        library="math",
        summary="Number of unordered selections of items when an item may be chosen repeatedly.",
        returns="int; 0 when `n` is 0 and `k` is positive, 1 when both are 0",
        params=(Param("n", "number of distinct items, at least 0"), Param("k", "size of the selection, at least 0")),
        task="Return the number of multisets of size `k` that can be formed from `n` distinct items, where order is "
        "ignored and an item may be chosen several times.",
        aliases=("multiset_count", "multichoose", "combos_with_repeats"),
        source="""
import math as _math


def comb_with_replacement(n, k):
    if n == 0:
        return 1 if k == 0 else 0
    return _math.comb(n + k - 1, k)
""",
        case=_multiset_case,
    ),
    PoolFunction(
        name="coprime_count",
        library="math",
        summary="Count the integers up to a limit that share no factor above 1 with a number.",
        returns="int; counts the integers k with 1 <= k <= limit and gcd(k, n) == 1, so it is 0 when `limit` is 0",
        params=(
            Param("n", "positive integer"),
            Param(
                "limit",
                "non-negative integer upper bound of the counted range, inclusive, or None to use `n` itself",
                default=None,
                flipped_default=10,
                default_behavior="Count over the range 1 to `n`, so `limit` equals `n`.",
            ),
        ),
        task="Return how many integers k with 1 <= k <= limit have a greatest common divisor of 1 with `n`.",
        aliases=("totient_upto", "count_coprimes", "coprime_total"),
        source="""
import math as _math


def coprime_count(n, limit=None):
    top = n if limit is None else limit
    return sum(1 for k in range(1, top + 1) if _math.gcd(k, n) == 1)
""",
        case=_coprime_case,
    ),
    PoolFunction(
        name="ilog",
        library="math",
        summary="Integer logarithm: the largest exponent whose power of the base does not exceed a number.",
        returns="int; the largest e with base**e <= x",
        params=(
            Param("x", "positive integer"),
            Param(
                "base",
                "integer base, at least 2",
                default=2,
                flipped_default=10,
                default_behavior="The base is 2.",
            ),
        ),
        task="Return the largest integer e such that the base raised to the power e does not exceed `x`.",
        aliases=("floor_log", "integer_log", "log_floor"),
        source="""
import math as _math


def ilog(x, base=2):
    exponent = int(_math.log(x, base))
    while base**exponent > x:
        exponent -= 1
    while base ** (exponent + 1) <= x:
        exponent += 1
    return exponent
""",
        case=_ilog_case,
    ),
    PoolFunction(
        name="quotient_remainder",
        library="math",
        summary="Integer quotient and remainder of a division, with a chosen rounding of the quotient.",
        returns="tuple (quotient, remainder) of ints with dividend == quotient * divisor + remainder",
        params=(
            Param("dividend", "integer"),
            Param("divisor", "non-zero integer"),
            Param(
                "rounding",
                "'trunc' rounds the quotient toward zero, so the remainder has the sign of `dividend`; 'floor' "
                "rounds it toward negative infinity, so the remainder has the sign of `divisor`",
                default="trunc",
                flipped_default="floor",
                default_behavior="Round the quotient toward zero, so the remainder has the sign of the dividend.",
            ),
        ),
        task="Return the pair (quotient, remainder) of dividing `dividend` by `divisor`, as a tuple of ints.",
        aliases=("div_rem", "divide_with_remainder", "split_quotient"),
        source="""
import math as _math


def quotient_remainder(dividend, divisor, rounding="trunc"):
    if rounding == "trunc":
        quotient = _math.trunc(dividend / divisor)
    elif rounding == "floor":
        quotient = _math.floor(dividend / divisor)
    else:
        raise ValueError(f"unknown rounding {rounding!r}")
    return (quotient, dividend - quotient * divisor)
""",
        case=_divide_case,
    ),
    PoolFunction(
        name="wrap_angle",
        library="math",
        summary="Bring an angle in whole degrees into a half-open range of 360 degrees.",
        returns="int in the range start <= result < start + 360, differing from `angle` by a multiple of 360",
        params=(
            Param("angle", "integer number of degrees, may be negative"),
            Param(
                "start",
                "integer lower end of the 360-degree range, inclusive",
                default=0,
                flipped_default=-180,
                default_behavior="The range starts at 0, so the result is at least 0 and below 360.",
            ),
        ),
        task="Return `angle` brought into a 360-degree range by adding or subtracting multiples of 360, as an int.",
        aliases=("normalize_degrees", "angle_modulo", "wrap_degrees"),
        source="""
import math as _math


def wrap_angle(angle, start=0):
    offset = int(_math.fmod(angle - start, 360))
    if offset < 0:
        offset += 360
    return start + offset
""",
        case=_angle_case,
    ),
    PoolFunction(
        name="close_values",
        library="math",
        summary="Whether two numbers are equal within a relative tolerance.",
        returns="bool; true when abs(value - target) <= rel_tol * max(abs(value), abs(target))",
        params=(
            Param("value", "number"),
            Param("target", "number"),
            Param(
                "rel_tol",
                "relative tolerance, a non-negative number; the comparison is inclusive",
                default=1e-09,
                flipped_default=0.1,
                default_behavior="Use the tolerance 1e-09.",
            ),
        ),
        task="Return whether `value` and `target` count as equal, as a bool.",
        aliases=("nearly_equal", "approx_equal", "within_tolerance"),
        source="""
import math as _math


def close_values(value, target, rel_tol=1e-09):
    return _math.isclose(value, target, rel_tol=rel_tol, abs_tol=0.0)
""",
        case=_close_case,
        order_sensitive=False,
    ),
    PoolFunction(
        name="iroot",
        library="math",
        summary="Integer n-th root: the largest integer whose n-th power does not exceed a number.",
        returns="int; the largest r with r**n <= x",
        params=(Param("x", "non-negative integer"), Param("n", "root degree, an integer of at least 2")),
        task="Return the largest integer r such that r raised to the power `n` does not exceed `x`.",
        aliases=("floor_root", "integer_nth_root", "kth_root_floor"),
        source="""
import math as _math


def iroot(x, n):
    root = round(_math.pow(x, 1 / n))
    while root**n > x:
        root -= 1
    while (root + 1) ** n <= x:
        root += 1
    return root
""",
        case=_root_case,
    ),
    PoolFunction(
        name="range_product",
        library="math",
        summary="Product of consecutive integers from a start value up to a stop value.",
        returns="int; 1 when the range holds no integer",
        params=(
            Param("start", "first factor, a positive integer"),
            Param("stop", "last factor when `inclusive` is true, otherwise the first integer left out"),
            Param(
                "inclusive",
                "whether `stop` itself is a factor",
                default=False,
                flipped_default=True,
                default_behavior="`stop` is not a factor: the factors are start, start + 1, ..., stop - 1.",
            ),
        ),
        task="Return the product of the integers from `start` up to `stop`, as an int.",
        aliases=("product_between", "multiply_range", "span_product"),
        source="""
import math as _math


def range_product(start, stop, inclusive=False):
    return _math.prod(range(start, stop + 1 if inclusive else stop))
""",
        case=_range_product_case,
    ),
    PoolFunction(
        name="binomial_row",
        library="math",
        summary="Binomial coefficients of one row of Pascal's triangle.",
        returns="list of ints, ordered by increasing k; entry k is the number of ways to choose k items out of `n`",
        params=(
            Param("n", "row number, a positive integer"),
            Param(
                "half",
                "when true the list stops at k = n // 2 (inclusive) instead of k = n",
                default=False,
                flipped_default=True,
                default_behavior="The whole row is returned, from k = 0 up to k = n.",
            ),
        ),
        task="Return the binomial coefficients for choosing k items out of `n`, for k from 0 upward, as a list.",
        aliases=("pascal_row", "choose_row", "binomial_coefficients"),
        source="""
import math as _math


def binomial_row(n, half=False):
    last = n // 2 if half else n
    return [_math.comb(n, k) for k in range(last + 1)]
""",
        case=_row_case,
    ),
    PoolFunction(
        name="comb_mod",
        library="math",
        summary="Number of ways to choose items without order, reduced by a modulus.",
        returns="int in the range 0 to modulus - 1",
        params=(
            Param("n", "total number of items"),
            Param("k", "number of items chosen, at most `n`"),
            Param("modulus", "positive integer the count is reduced by"),
        ),
        task="Return the remainder after dividing by `modulus` the number of ways to choose `k` items from `n` items, "
        "ignoring order.",
        aliases=("choose_modulo", "binomial_mod", "comb_remainder"),
        source="""
import math as _math


def comb_mod(n, k, modulus):
    return _math.comb(n, k) % modulus
""",
        case=_comb_mod_case,
    ),
)
