"""Python 3.13: `math.fma(x, y, z)` computes `x * y + z` with a single rounding."""

import math
from fractions import Fraction


def fma(x, y, z, /):
    x, y, z = float(x), float(y), float(z)
    if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
        exact = Fraction(x) * Fraction(y) + Fraction(z)
        if exact == 0:
            # x * y equals -z exactly here, so the unfused expression is exact and carries the IEEE sign of zero.
            return x * y + z
        try:
            # Integer true division rounds correctly, which makes this the single rounding of the exact value.
            return exact.numerator / exact.denominator
        except OverflowError:
            raise OverflowError("overflow in fma") from None
    if math.isnan(x) or math.isnan(y) or math.isnan(z):
        return math.nan
    # A finite product added to an infinite z is z, even where the rounded product would overflow.
    result = z if math.isfinite(x) and math.isfinite(y) else x * y + z
    if math.isnan(result):
        raise ValueError("invalid operation in fma")
    return result


_FACADE_PATCHES = {"math": ({"fma": fma}, ())}
