import builtins
import math
import random

import pytest

from docs_over_priors.harness import wire
from docs_over_priors.pool import POOL_BY_NAME
from docs_over_priors.pool.math_ops import MATH_FUNCTIONS

SEEDS = range(200)
NAMES = [function.name for function in MATH_FUNCTIONS]
DEFAULTED = [function for function in MATH_FUNCTIONS if function.default_params]


def floats_in(result) -> list[float]:
    parts = result if isinstance(result, tuple | list) else [result]
    return [part for part in parts if isinstance(part, float)]


def run(name: str, *args, **kwargs):
    return POOL_BY_NAME[name].load()(*args, **kwargs)


def test_math_pool_size_and_registration():
    assert 20 <= len(MATH_FUNCTIONS) <= 30
    assert all(POOL_BY_NAME[name] is function for name, function in zip(NAMES, MATH_FUNCTIONS, strict=True))
    assert {function.library for function in MATH_FUNCTIONS} == {"math"}


def test_aliases_are_plentiful_and_never_shadow_a_stdlib_or_builtin_name():
    for function in MATH_FUNCTIONS:
        assert len(function.aliases) >= 3, function.name
        for alias in function.aliases:
            assert not hasattr(math, alias), alias
            assert not hasattr(builtins, alias), alias


@pytest.mark.parametrize("function", DEFAULTED, ids=lambda function: function.name)
def test_every_flipped_default_changes_some_result(function):
    original = function.load()
    for param in function.default_params:
        flipped = {param.name: param.flipped_default}
        assert any(
            original(*args) != original(*args, **flipped)
            for args in (function.case(random.Random(seed)) for seed in SEEDS)
        ), f"{function.name}.{param.name}: the flipped default never changes a result"


@pytest.mark.parametrize("function", MATH_FUNCTIONS, ids=lambda function: function.name)
def test_results_and_cases_are_wire_encodable(function):
    original = function.load()
    for seed in SEEDS:
        args = function.case(random.Random(seed))
        wire.encode(list(args))
        result = original(*args)
        assert wire.decode(wire.encode(result)) == result
        assert all(math.isfinite(value) for value in floats_in(result))


@pytest.mark.parametrize("function", MATH_FUNCTIONS, ids=lambda function: function.name)
def test_cases_vary(function):
    seen = {repr(function.case(random.Random(seed))) for seed in SEEDS}
    assert len(seen) >= 10


@pytest.mark.parametrize(
    ("name", "args", "kwargs", "expected"),
    [
        ("isqrt", (10,), {}, 3),
        ("isqrt", (10,), {"rounding": "up"}, 4),
        ("isqrt", (16,), {"rounding": "up"}, 4),
        ("lcm", ([4, 6],), {}, 12),
        ("lcm", ([4, 0, 6],), {}, 0),
        ("lcm", ([4, 6],), {"modulo": 5}, 2),
        ("hypot", (3, 4), {}, 5.0),
        ("hypot", (3, 4, 12), {}, 13.0),
        ("dist", ([0, 0], [3, 4]), {}, 5.0),
        ("dist", ([1, 2, 3], [2, 4, 6]), {"squared": True}, 14),
        ("fsum", ([0.1] * 10,), {}, 1.0),
        ("fsum", ([1.0, 2.0, 6.0],), {"mean": True}, 3.0),
        ("sumprod", ([1, 2, 3], [4, 5, 6]), {}, 32),
        ("sumprod", ([1, 2, 3], [4, 5, 6]), {"start": 10}, 42),
        ("snap", (-7, 3), {}, -9),
        ("snap", (-7, 3, "up"), {}, -6),
        ("snap", (-7, 3, "zero"), {}, -6),
        ("snap", (7, 3, "zero"), {}, 6),
        ("snap", (9, 3, "up"), {}, 9),
        ("copysign", (3, -2), {}, -3.0),
        ("copysign", (-3, 2), {}, 3.0),
        ("fmod", (-7, 3), {}, -1.0),
        ("fmod", (7, -3), {}, 1.0),
        ("modf", (-2.5,), {}, (-0.5, -2.0)),
        ("modf", (-2.5,), {"order": "integer_first"}, (-2.0, -0.5)),
        ("frexp", (8.0,), {}, (0.5, 4)),
        ("frexp", (-3.0,), {"layout": "exponent_first"}, (2, -0.75)),
        ("ldexp", (0.75, 3), {}, 6.0),
        ("cbrt", (27,), {}, 3.0),
        ("cbrt", (-8,), {}, -2.0),
        ("cbrt", (10,), {"ndigits": 3}, 2.154),
        ("exp2", (3,), {}, 8.0),
        ("exp2", (-2,), {"scale": 4}, 1.0),
        ("log1p", (3,), {"base": 2}, 2.0),
        ("expm1", (0,), {}, 0.0),
        ("expm1", (0.5,), {"rate": 2}, round(math.e - 1, 9)),
        ("factorial", (5,), {}, 120),
        ("factorial", (7,), {"step": 2}, 105),
        ("factorial", (0,), {}, 1),
        ("catalan", (4,), {}, 14),
        ("catalan", (0,), {}, 1),
        ("comb_with_replacement", (3, 2), {}, 6),
        ("comb_with_replacement", (0, 0), {}, 1),
        ("comb_with_replacement", (0, 3), {}, 0),
        ("coprime_count", (12,), {}, 4),
        ("coprime_count", (12,), {"limit": 5}, 2),
        ("coprime_count", (12,), {"limit": 0}, 0),
        ("ilog", (1000,), {}, 9),
        ("ilog", (1000,), {"base": 10}, 3),
        ("ilog", (1023,), {}, 9),
        ("ilog", (1024,), {}, 10),
        ("ilog", (1,), {}, 0),
        ("quotient_remainder", (-7, 2), {}, (-3, -1)),
        ("quotient_remainder", (-7, 2), {"rounding": "floor"}, (-4, 1)),
        ("quotient_remainder", (7, -2), {"rounding": "floor"}, (-4, -1)),
        ("wrap_angle", (-90,), {}, 270),
        ("wrap_angle", (360,), {}, 0),
        ("wrap_angle", (190,), {"start": -180}, -170),
        ("wrap_angle", (180,), {"start": -180}, -180),
        ("close_values", (100.0, 100.05), {"rel_tol": 0.001}, True),
        ("close_values", (100.0, 100.5), {"rel_tol": 0.001}, False),
        ("close_values", (100.0, 100.0), {}, True),
        ("close_values", (100.0, 100.0001), {}, False),
        ("iroot", (26, 3), {}, 2),
        ("iroot", (27, 3), {}, 3),
        ("iroot", (0, 4), {}, 0),
        ("range_product", (2, 5), {}, 24),
        ("range_product", (2, 5), {"inclusive": True}, 120),
        ("range_product", (3, 3), {}, 1),
        ("binomial_row", (4,), {}, [1, 4, 6, 4, 1]),
        ("binomial_row", (5,), {"half": True}, [1, 5, 10]),
        ("comb_mod", (10, 3, 7), {}, 1),
    ],
)
def test_documented_values(name, args, kwargs, expected):
    result = run(name, *args, **kwargs)
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    ("name", "args", "kwargs"),
    [("isqrt", (9,), {"rounding": "nearest"}), ("snap", (5, 2, "left"), {}), ("quotient_remainder", (5, 2, "x"), {})],
)
def test_unknown_option_values_raise(name, args, kwargs):
    with pytest.raises(ValueError):
        run(name, *args, **kwargs)


def test_integer_helpers_agree_with_brute_force_over_the_cases():
    for seed in SEEDS:
        (n,) = POOL_BY_NAME["isqrt"].case(random.Random(seed))
        down, up = run("isqrt", n), run("isqrt", n, rounding="up")
        assert down * down <= n < (down + 1) ** 2
        assert (up - 1) ** 2 < n <= up * up
        (x,) = POOL_BY_NAME["ilog"].case(random.Random(seed))
        assert 2 ** run("ilog", x) <= x < 2 ** (run("ilog", x) + 1)
        x, n = POOL_BY_NAME["iroot"].case(random.Random(seed))
        root = run("iroot", x, n)
        assert root**n <= x < (root + 1) ** n
        a, b = POOL_BY_NAME["quotient_remainder"].case(random.Random(seed))
        for rounding in ("trunc", "floor"):
            quotient, remainder = run("quotient_remainder", a, b, rounding=rounding)
            assert quotient * b + remainder == a
            assert abs(remainder) < abs(b)
