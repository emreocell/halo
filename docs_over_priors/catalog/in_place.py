"""The in-place presentation: a mutation applied to the real standard-library function a pool function wraps.

A module-presentation item documents the fictional `lib_api` and its task names the
function to call. An in-place item instead patches the real module as candidate code
sees it (`math.comb` becomes `math.choose`, say), documents the change as an update
notice and leaves the choice of function to the solver. Only pool functions that
behave exactly like their real callable for every parameter they expose can be
presented this way.
"""

import dataclasses
from collections.abc import Collection
from dataclasses import dataclass

from docs_over_priors.catalog.mutation import ApiView
from docs_over_priors.pool import PoolFunction

MODULE = "module"
IN_PLACE = "in_place"
PRESENTATIONS = (MODULE, IN_PLACE)


@dataclass(frozen=True)
class InPlaceTarget:
    """The real callable behind a pool function.

    `role` says what the function does without naming it, for task text that must
    leave the choice of function to the solver. `keyword_only` lists parameters the
    real callable takes by keyword only, where the pool function also accepts them
    positionally.
    """

    module: str
    attribute: str
    role: str
    keyword_only: tuple[str, ...] = ()


# Pool functions whose source is a bare call of the real callable, with the same parameter names, order and
# defaults. Left out: wrappers that convert the result (an iterator turned into a list, rounding, a field of a
# named tuple), compositions of several calls, and functions whose real parameters are named differently
# (`capwords` takes `s`, `ldexp` takes `x` and `i`).
IN_PLACE_TARGETS: dict[str, InPlaceTarget] = {
    "bisect_left": InPlaceTarget(
        "bisect", "bisect_left", "finds the insertion index that keeps a sorted list sorted, before equal elements"
    ),
    "bisect_right": InPlaceTarget(
        "bisect", "bisect_right", "finds the insertion index that keeps a sorted list sorted, after equal elements"
    ),
    "comb": InPlaceTarget("math", "comb", "counts the ways to choose items without order or repetition"),
    "copysign": InPlaceTarget("math", "copysign", "gives one number the sign of another"),
    "findall": InPlaceTarget("re", "findall", "lists the non-overlapping matches of a regular expression"),
    "fmod": InPlaceTarget("math", "fmod", "computes the C-style floating-point remainder of a division"),
    "indent": InPlaceTarget("textwrap", "indent", "adds a prefix to the start of lines"),
    "median_low": InPlaceTarget("statistics", "median_low", "takes the lower median of numeric data"),
    "mode": InPlaceTarget("statistics", "mode", "takes the most common value of discrete data"),
    "nlargest": InPlaceTarget("heapq", "nlargest", "picks the largest elements of an iterable"),
    "nsmallest": InPlaceTarget("heapq", "nsmallest", "picks the smallest elements of an iterable"),
    "perm": InPlaceTarget("math", "perm", "counts the ordered selections of items without repetition"),
    "prod": InPlaceTarget("math", "prod", "multiplies an iterable of numbers", keyword_only=("start",)),
    "remainder": InPlaceTarget("math", "remainder", "computes the IEEE 754 remainder of a division"),
    "shorten": InPlaceTarget(
        "textwrap",
        "shorten",
        "collapses whitespace and truncates text to fit a width",
        keyword_only=("placeholder",),
    ),
    "split": InPlaceTarget("re", "split", "splits a string at the matches of a regular expression"),
    "sub": InPlaceTarget("re", "sub", "replaces the matches of a regular expression"),
    "wrap": InPlaceTarget("textwrap", "wrap", "breaks text into lines of limited width"),
}


def is_in_place_function(function: PoolFunction) -> bool:
    return function.name in IN_PLACE_TARGETS


def in_place_pairs(pairs: Collection[tuple[str, str]] | None, families: Collection[str]) -> frozenset[tuple[str, str]]:
    """The (family, function) pairs of `pairs` (every pair of `families` when None) whose function has a target."""
    if pairs is None:
        pairs = {(family, name) for family in families for name in IN_PLACE_TARGETS}
    return frozenset((family, name) for family, name in pairs if name in IN_PLACE_TARGETS)


def real_view(function: PoolFunction, view: ApiView) -> ApiView:
    """`view` with the real callable's keyword-only parameters marked, so the patched signature keeps them so."""
    keyword_only = IN_PLACE_TARGETS[function.name].keyword_only
    return ApiView(
        view.name,
        tuple(
            dataclasses.replace(param, kw_only=True) if param.name in keyword_only else param for param in view.params
        ),
    )
