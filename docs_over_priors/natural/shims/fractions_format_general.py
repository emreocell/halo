"""Python 3.13: formatting a `Fraction` without a presentation type honours fill, alignment, sign, width, grouping."""

import re
from fractions import Fraction

_released_format = Fraction.__format__

_GENERAL_SPEC = re.compile(
    r"""
    (?:(?P<fill>.)?(?P<align>[<>=^]))?
    (?P<sign>[-+ ]?)
    (?P<alt>\#)?
    (?P<width>0|[1-9][0-9]*)?
    (?P<grouping>[,_])?
    """,
    re.DOTALL | re.VERBOSE,
).fullmatch
_ZERO_FILL_FLOAT_SPEC = re.compile(
    r"0=(?P<flags>[-+ ]?z?\#?)(?P<width>[1-9][0-9]*)?(?P<rest>(?!\d).*|)", re.DOTALL
).fullmatch


def format_fraction(self, format_spec, /):
    match = _GENERAL_SPEC(format_spec)
    if match is None:
        return _released_format(self, _zero_fill_as_flag(format_spec))
    fill = match["fill"] or " "
    align = match["align"] or ">"
    grouping = match["grouping"] or ""
    numerator, denominator = self.numerator, self.denominator
    body = f"{abs(numerator):{grouping}}"
    if denominator > 1 or match["alt"]:
        body += f"/{denominator:{grouping}}"
    explicit_sign = "" if match["sign"] == "-" else match["sign"]
    sign = "-" if numerator < 0 else explicit_sign
    padding = fill * (int(match["width"] or 0) - len(sign) - len(body))
    if align == ">":
        return padding + sign + body
    if align == "<":
        return sign + body + padding
    if align == "^":
        left = len(padding) // 2
        return padding[:left] + sign + body + padding[left:]
    return sign + padding + body


def _zero_fill_as_flag(format_spec):
    """The spelling of a float-style spec whose `0=` fill and alignment mean zero padding that 3.12 understands."""
    match = _ZERO_FILL_FLOAT_SPEC(format_spec)
    if match is None:
        return format_spec
    width = match["width"]
    return match["flags"] + ("0" + width if width else "") + match["rest"]


Fraction.__format__ = format_fraction

_FACADE_PATCHES = {"fractions": ({"Fraction": Fraction}, ())}
