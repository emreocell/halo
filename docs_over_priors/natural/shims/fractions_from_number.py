"""Python 3.14: `Fraction.from_number(number)` converts a number or an object with `as_integer_ratio()` exactly."""

import numbers
from fractions import Fraction


def from_number(cls, number):
    if type(number) is int:
        return cls._from_coprime_ints(number, 1)
    if isinstance(number, numbers.Rational):
        return cls._from_coprime_ints(number.numerator, number.denominator)
    if isinstance(number, float) or (not isinstance(number, type) and hasattr(number, "as_integer_ratio")):
        return cls._from_coprime_ints(*number.as_integer_ratio())
    raise TypeError("argument should be a Rational instance or have the as_integer_ratio() method")


Fraction.from_number = classmethod(from_number)

_FACADE_PATCHES = {"fractions": ({"Fraction": Fraction}, ())}
