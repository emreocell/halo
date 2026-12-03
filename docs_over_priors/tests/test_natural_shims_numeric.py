"""The numeric shims against the real release they emulate, on inputs beyond the items' cases.

These run only on an interpreter that ships the change (3.13 or 3.14) and skip on the 3.12 the sandbox targets.
"""

import decimal
import importlib
import itertools
import random
import sys
from fractions import Fraction

import pytest

SHIMS = "docs_over_priors.natural.shims"
# Shims that patch `Fraction` in place change it for the whole process, so they are loaded here and undone after.
RELEASED_FORMAT = Fraction.__format__
RELEASED_FROM_NUMBER = Fraction.__dict__.get("from_number")

needs_313 = pytest.mark.skipif(sys.version_info < (3, 13), reason="the real change ships with Python 3.13")
needs_314 = pytest.mark.skipif(sys.version_info < (3, 14), reason="the real change ships with Python 3.14")
GENERAL_SPECS = [
    "",
    "#",
    "10",
    "<10",
    ">10",
    "^10",
    "=10",
    "*<12",
    "0>8",
    "+",
    " ",
    "-",
    "+10",
    "_",
    ",",
    "_10",
    ",12",
    "+^20,",
    "#_",
    ".^+10",
    "x=+9",
    " >#12_",
]
FLOAT_SPECS = [".3f", "10.2e", "_.2f", "0=10.1f", "+08.3f", ".5%", "g", "#.0f", "^15.4g", "*>14,.2f"]


@pytest.fixture(scope="module")
def fraction_shims():
    loaded = [
        importlib.import_module(f"{SHIMS}.{name}") for name in ("fractions_format_general", "fractions_from_number")
    ]
    yield loaded
    Fraction.__format__ = RELEASED_FORMAT
    if RELEASED_FROM_NUMBER is None:
        del Fraction.from_number
    else:
        Fraction.from_number = RELEASED_FROM_NUMBER


def outcome(function, *args):
    """The value of `function(*args)`, or the type and message of the exception it raised."""
    try:
        return function(*args)
    except Exception as error:  # the exception type is part of the behaviour under test
        return (type(error), str(error))


def sample_fractions():
    rng = random.Random(7)
    values = [Fraction(0), Fraction(1), Fraction(-1), Fraction(1, 3), Fraction(-22, 7), Fraction(10**12, 7)]
    values += [Fraction(rng.randint(-(10**9), 10**9), rng.randint(1, 10**4)) for _ in range(60)]
    return values


@needs_313
def test_general_format_matches_the_release(fraction_shims):
    shim = fraction_shims[0]
    for value, spec in itertools.product(sample_fractions(), [*GENERAL_SPECS, *FLOAT_SPECS]):
        assert outcome(shim.format_fraction, value, spec) == outcome(RELEASED_FORMAT, value, spec), (
            value,
            spec,
        )


@needs_313
def test_general_format_refuses_what_the_release_refuses(fraction_shims):
    shim = fraction_shims[0]
    for spec in ("5.2", ".2", "z", "010", "0=5", "05", "x", "<<5"):
        assert outcome(shim.format_fraction, Fraction(1, 3), spec) == outcome(RELEASED_FORMAT, Fraction(1, 3), spec), (
            spec
        )


class Ratio:
    def __init__(self, numerator, denominator):
        self.pair = (numerator, denominator)

    def as_integer_ratio(self):
        return self.pair


@needs_314
def test_fraction_from_number_matches_the_release(fraction_shims):
    shim_from_number = fraction_shims[1].from_number
    inputs = [
        0,
        7,
        -3,
        True,
        2**70,
        0.5,
        -0.1,
        1e-300,
        float("inf"),
        float("nan"),
        Fraction(3, 4),
        decimal.Decimal("1.25"),
    ]
    inputs += [decimal.Decimal("NaN"), "1/3", "1.5", (1, 2), None, [1], Ratio(6, 4), Ratio(1, 0), int, 1 + 2j, b"1"]
    for number in inputs:
        ours = outcome(shim_from_number, Fraction, number)
        real = outcome(RELEASED_FROM_NUMBER.__func__, Fraction, number)
        assert (ours == real) or (isinstance(ours, tuple) and isinstance(real, tuple) and ours[0] == real[0]), number


@needs_314
def test_decimal_from_number_matches_the_release():
    shim = importlib.import_module(f"{SHIMS}.decimal_from_number")
    inputs = [0, 7, -3, True, 2**70, 0.5, -0.1, 1e-300, float("inf"), float("nan"), decimal.Decimal("1.25")]
    inputs += [decimal.Decimal("NaN"), "1.5", (0, (1,), 0), None, [1], Fraction(1, 3), 1 + 2j, b"1"]
    for number in inputs:
        ours = outcome(lambda n: str(shim.Decimal.from_number(n)), number)
        real = outcome(lambda n: str(decimal.Decimal.from_number(n)), number)
        assert (ours == real) or (isinstance(ours, tuple) and isinstance(real, tuple) and ours[0] == real[0]), number
