"""Documented numeric and numeric-formatting changes of the natural slice, each quoted from its official source."""

from docs_over_priors.natural.change import DOCS_ROOT, WHATS_NEW, Change
from docs_over_priors.natural.shims import decimal_from_number, fractions_format_general, fractions_from_number

NUMERIC_CHANGES: tuple[Change, ...] = (
    Change(
        key="math.sumprod",
        api="math.sumprod",
        version="3.12",
        module="math",
        kind="new function",
        source_kind=WHATS_NEW,
        quote="Add math.sumprod() for computing a sum of products.",
        quote_url=f"{DOCS_ROOT}/whatsnew/3.12.html#math",
        signatures=("math.sumprod(p, q)",),
        reference=(
            "Return the sum of products of values from two iterables p and q. Raises ValueError if the inputs do "
            "not have the same length."
        ),
        reference_url=f"{DOCS_ROOT}/library/math.html#math.sumprod",
        shim=None,
    ),
    Change(
        key="statistics.correlation.ranked",
        api="statistics.correlation",
        version="3.12",
        module="statistics",
        kind="new parameter value",
        source_kind=WHATS_NEW,
        quote=(
            "Extend statistics.correlation() to include as a ranked method for computing the Spearman correlation "
            "of ranked data."
        ),
        quote_url=f"{DOCS_ROOT}/whatsnew/3.12.html#statistics",
        signatures=("statistics.correlation(x, y, /, *, method='linear')",),
        reference=(
            'If method is "ranked", computes Spearman\'s rank correlation coefficient for two inputs. The data is '
            "replaced by ranks. Ties are averaged so that equal values receive the same rank. The resulting "
            "coefficient measures the strength of a monotonic relationship."
        ),
        reference_url=f"{DOCS_ROOT}/library/statistics.html#statistics.correlation",
        shim=None,
    ),
    Change(
        key="fractions.Fraction.float_format",
        api="fractions.Fraction float-style formatting",
        version="3.12",
        module="fractions",
        kind="new format types",
        source_kind=WHATS_NEW,
        quote="Objects of type fractions.Fraction now support float-style formatting.",
        quote_url=f"{DOCS_ROOT}/whatsnew/3.12.html#fractions",
        signatures=("fractions.Fraction.__format__(format_spec, /)",),
        reference=(
            "Changed in version 3.12: Fraction instances now support float-style formatting, with presentation "
            'types "e", "E", "f", "F", "g", "G" and "%".'
        ),
        reference_url=f"{DOCS_ROOT}/library/fractions.html#fractions.Fraction",
        shim=None,
    ),
    Change(
        key="fractions.Fraction.format_general",
        api="fractions.Fraction formatting without a presentation type",
        version="3.13",
        module="fractions",
        kind="changed behavior",
        source_kind=WHATS_NEW,
        quote=(
            "Fraction objects now support the standard format specification mini-language rules for fill, "
            "alignment, sign handling, minimum width, and grouping."
        ),
        quote_url=f"{DOCS_ROOT}/whatsnew/3.13.html#fractions",
        signatures=("fractions.Fraction.__format__(format_spec, /)",),
        reference=(
            "Changed in version 3.13: Formatting of Fraction instances without a presentation type now supports "
            "fill, alignment, sign handling, minimum width and grouping."
        ),
        reference_url=f"{DOCS_ROOT}/library/fractions.html#fractions.Fraction",
        shim=fractions_format_general,
    ),
    Change(
        key="fractions.Fraction.from_number",
        api="fractions.Fraction.from_number",
        version="3.14",
        module="fractions",
        kind="new constructor",
        source_kind=WHATS_NEW,
        quote="Add Fraction.from_number() as an alternative constructor for Fraction.",
        quote_url=f"{DOCS_ROOT}/whatsnew/3.14.html#fractions",
        signatures=("fractions.Fraction.from_number(number)",),
        reference=(
            "Alternative constructor which only accepts instances of numbers.Integral, numbers.Rational, float or "
            "decimal.Decimal, and objects with the as_integer_ratio() method, but not strings."
        ),
        reference_url=f"{DOCS_ROOT}/library/fractions.html#fractions.Fraction.from_number",
        shim=fractions_from_number,
    ),
    Change(
        key="decimal.Decimal.from_number",
        api="decimal.Decimal.from_number",
        version="3.14",
        module="decimal",
        kind="new constructor",
        source_kind=WHATS_NEW,
        quote="Add Decimal.from_number() as an alternative constructor for Decimal.",
        quote_url=f"{DOCS_ROOT}/whatsnew/3.14.html#decimal",
        signatures=("decimal.Decimal.from_number(number, /)",),
        reference=(
            "Alternative constructor that only accepts instances of float, int or Decimal, but not strings or tuples."
        ),
        reference_url=f"{DOCS_ROOT}/library/decimal.html#decimal.Decimal.from_number",
        shim=decimal_from_number,
    ),
)
