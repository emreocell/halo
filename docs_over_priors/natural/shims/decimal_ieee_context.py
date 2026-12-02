"""Python 3.14: `decimal.IEEEContext(bits)` returns the context of an IEEE 754 decimal interchange format."""

import decimal

# The release's limit on a 64-bit build.
IEEE_CONTEXT_MAX_BITS = 512


def IEEEContext(bits, /):
    if not isinstance(bits, int):
        raise TypeError("an integer is required")
    if bits <= 0 or bits > IEEE_CONTEXT_MAX_BITS or bits % 32:
        raise ValueError(f"argument must be a multiple of 32, with a maximum of {IEEE_CONTEXT_MAX_BITS}")
    emax = 3 << (bits // 16 + 3)
    return decimal.Context(
        prec=9 * (bits // 32) - 2,
        rounding=decimal.ROUND_HALF_EVEN,
        Emin=1 - emax,
        Emax=emax,
        capitals=1,
        clamp=1,
        flags=[],
        traps=[],
    )


_FACADE_PATCHES = {
    "decimal": ({"IEEEContext": IEEEContext, "IEEE_CONTEXT_MAX_BITS": IEEE_CONTEXT_MAX_BITS}, ()),
}
