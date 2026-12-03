"""Python 3.14: `Decimal.from_number(number)` converts a float, int or Decimal, and refuses strings and tuples."""

import decimal

_released_decimal = decimal.Decimal


class Decimal(_released_decimal):
    __slots__ = ()

    @classmethod
    def from_number(cls, number, /):
        if isinstance(number, (int, float, _released_decimal)):
            return cls(number)
        raise TypeError(f"conversion from {type(number).__name__} to Decimal is not supported")


_FACADE_PATCHES = {"decimal": ({"Decimal": Decimal}, ())}
