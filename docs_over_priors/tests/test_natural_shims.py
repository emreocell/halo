"""Each shim against the real release it emulates, on inputs beyond the items' cases.

These run only on an interpreter that ships the change (3.13 or 3.14) and skip on the
3.12 the sandbox targets.
"""

import decimal
import functools
import heapq
import itertools
import math
import random
import statistics
import sys

import pytest

from docs_over_priors.natural.shims import (
    decimal_ieee_context,
    functools_placeholder,
    heapq_max_heap,
    itertools_batched_strict,
    math_fma,
    statistics_kde,
    statistics_quantiles,
)

needs_313 = pytest.mark.skipif(sys.version_info < (3, 13), reason="the real change ships with Python 3.13")
needs_314 = pytest.mark.skipif(sys.version_info < (3, 14), reason="the real change ships with Python 3.14")
KERNELS = (
    "normal",
    "gauss",
    "logistic",
    "sigmoid",
    "rectangular",
    "uniform",
    "triangular",
    "parabolic",
    "epanechnikov",
    "quartic",
    "biweight",
    "triweight",
    "cosine",
)


def outcome(function, *args, **keywords):
    """The value of `function(*args, **keywords)`, or the type of the exception it raised; NaN and signed zero kept
    apart."""
    try:
        value = function(*args, **keywords)
    except Exception as error:  # the exception type is part of the behaviour under test
        return type(error)
    if isinstance(value, float) and (math.isnan(value) or value == 0):
        return ("float", repr(value))
    return value


def list_batches(batched, data, n, strict):
    return list(batched(data, n, strict=strict))


def context_repr(build, bits):
    return repr(build(bits))


@needs_313
def test_fma_matches_the_release():
    rng = random.Random(0)
    specials = [0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan, 1e308, -1e308, 5e-324, 2.0**-1074]
    triples = [tuple(rng.choice(specials) for _ in range(3)) for _ in range(400)]
    triples += [tuple(rng.uniform(-1e3, 1e3) for _ in range(3)) for _ in range(2000)]
    triples += [(rng.uniform(-2, 2), rng.uniform(-2, 2), -1.0) for _ in range(2000)]
    for x, y, z in triples:
        assert outcome(math_fma.fma, x, y, z) == outcome(math.fma, x, y, z), (x, y, z)


@needs_313
def test_kde_matches_the_release_for_every_kernel():
    rng = random.Random(1)
    for kernel in KERNELS:
        for _ in range(20):
            data = [round(rng.uniform(-5, 5), rng.choice((0, 1, 3))) for _ in range(rng.randint(1, 9))]
            h = rng.choice((0.3, 1.0, 1.5, 2))
            points = [*data, *(rng.uniform(-8, 8) for _ in range(10)), *(x + h for x in data)]
            for cumulative in (False, True):
                ours = statistics_kde.kde(data, h, kernel, cumulative=cumulative)
                real = statistics.kde(data, h, kernel, cumulative=cumulative)
                for x in points:
                    assert ours(x) == pytest.approx(real(x), rel=1e-12, abs=1e-15), (kernel, data, h, x)
    for data, h, kernel in (([], 1.0, "normal"), ([1.0], 0, "normal"), ([1.0], 1.0, "nope"), (["a"], 1.0, "normal")):
        assert outcome(statistics_kde.kde, data, h, kernel) == outcome(statistics.kde, data, h, kernel)


@needs_313
def test_quantiles_matches_the_release():
    rng = random.Random(2)
    for _ in range(300):
        data = [rng.randint(-20, 20) for _ in range(rng.randint(0, 6))]
        n = rng.randint(0, 6)
        method = rng.choice(("exclusive", "inclusive"))
        assert outcome(statistics_quantiles.quantiles, data, n=n, method=method) == outcome(
            statistics.quantiles, data, n=n, method=method
        )


@needs_313
def test_batched_strict_matches_the_release():
    for size in range(0, 8):
        for n in range(0, 4):
            for strict in (False, True):
                data = list(range(size))
                ours = outcome(list_batches, itertools_batched_strict.batched, data, n, strict)
                assert ours == outcome(list_batches, itertools.batched, data, n, strict)


@needs_314
def test_max_heap_functions_match_the_release():
    rng = random.Random(3)
    names = ("heapify_max", "heappush_max", "heappop_max", "heappushpop_max", "heapreplace_max")
    for _ in range(300):
        draw = rng.choice((lambda: rng.randint(0, 9), lambda: rng.choice("abcdefgh")))
        pool = [draw() for _ in range(12)]
        ours, real = list(pool[:6]), list(pool[:6])
        heapq_max_heap.heapify_max(ours)
        heapq.heapify_max(real)
        assert ours == real
        for item in pool[6:]:
            name = rng.choice(names[1:])
            args = () if name == "heappop_max" else (item,)
            assert outcome(getattr(heapq_max_heap, name), ours, *args) == outcome(getattr(heapq, name), real, *args)
            assert ours == real
    for name in names:
        assert outcome(getattr(heapq_max_heap, name), (), *(() if name in {names[0], names[2]} else (1,))) is TypeError


@needs_314
def test_ieee_context_matches_the_release():
    assert decimal_ieee_context.IEEE_CONTEXT_MAX_BITS == decimal.IEEE_CONTEXT_MAX_BITS
    for bits in range(-32, 640, 16):
        ours = outcome(context_repr, decimal_ieee_context.IEEEContext, bits)
        assert ours == outcome(context_repr, decimal.IEEEContext, bits), bits
    for value in ("1e-200", "9.99e96", "1e97", "0.1", "-1e-101", "1e-103", "123456789"):
        ours = str(decimal_ieee_context.IEEEContext(32).create_decimal(value))
        assert ours == str(decimal.IEEEContext(32).create_decimal(value))


@needs_314
def test_placeholder_partial_matches_the_release():
    def cases(partial, placeholder):
        remove = partial(str.replace, placeholder, placeholder, "")
        remove_dear = partial(remove, placeholder, " dear")
        message = "Hello, dear dear world!"
        return [
            outcome(lambda: remove(message, " dear")),
            outcome(lambda: remove_dear(message)),
            outcome(lambda: partial(remove_dear, placeholder, 1)(message)),
            outcome(lambda: partial(pow, placeholder, 3)(2)),
            outcome(lambda: partial(pow, placeholder, 3, mod=5)(2)),
            outcome(lambda: partial(pow, placeholder)),
            outcome(lambda: partial(pow, base=placeholder)),
            outcome(lambda: remove(message)),
            outcome(lambda: partial(1)),
            outcome(lambda: repr(partial(pow, placeholder, 2))),
        ]

    assert cases(functools_placeholder.partial, functools_placeholder.Placeholder) == cases(
        functools.partial, functools.Placeholder
    )
    assert repr(functools_placeholder.Placeholder) == repr(functools.Placeholder)
