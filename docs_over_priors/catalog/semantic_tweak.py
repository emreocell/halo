"""Family `semantic_tweak`: a documented edge-case rule of the function changes.

As a domain step the task keeps asking for the original behaviour, so a correct
solution adapts its call (an argument, the input order, a post-processing step) to
the new rule. Held out of the training split entirely.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass, field

from docs_over_priors.catalog.mutation import (
    ApiView,
    Behaviour,
    Call,
    Mutation,
    MutationFamily,
    refs,
    required_names,
)
from docs_over_priors.pool import PoolFunction


@dataclass(frozen=True)
class Tweak:
    """The new rule of one function, written twice: as shim source and as a host-side `behaviour`.

    The two are kept independent on purpose; a reference solution passing tests
    computed from `behaviour` against the shim is what shows they agree.
    """

    shim_body: str
    behaviour: Behaviour
    reference_args: tuple[str, ...]
    reference_after: tuple[str, ...]
    changelog: str
    doc_note: str
    param_text: dict[str, str] = field(default_factory=dict)
    task_note: str = ""
    doc_summary: str | None = None


def _drop_short_last(original: Callable) -> Callable:
    def mutated(iterable, n):
        groups = original(iterable, n)
        return groups if not groups or len(groups[-1]) == n else groups[:-1]

    return mutated


def _circular_pairs(original: Callable) -> Callable:
    def mutated(iterable):
        items = list(iterable)
        return original(items) + ([(items[-1], items[0])] if len(items) > 1 else [])

    return mutated


def _keep_last(original: Callable) -> Callable:
    def mutated(items):
        reversed_items = list(items)[::-1]
        return original(reversed_items)[::-1]

    return mutated


def _ascending(original: Callable) -> Callable:
    def mutated(n, iterable):
        return original(n, iterable)[::-1]

    return mutated


def _last_among_ties(original: Callable) -> Callable:
    def mutated(data):
        return original(list(data)[::-1])

    return mutated


def _without_largest(original: Callable) -> Callable:
    def mutated(data):
        return original(sorted(data)[:-1])

    return mutated


def _divisor_signed(original: Callable) -> Callable:
    def mutated(x, y):
        remainder = original(x, y)
        return remainder + y if remainder and (remainder < 0) != (y < 0) else remainder

    return mutated


TWEAKS = {
    "shorten": Tweak(
        shim_body="return _original_shorten(text, width + len(placeholder), placeholder)",
        behaviour=lambda original: lambda text, width: original(text, width + len(" [...]")),
        reference_args=("<text>", "<width> - 6"),
        reference_after=(),
        changelog="`shorten` now measures `width` on the kept text only; the placeholder is added on top of it.",
        doc_note="`width` limits the kept text, not the result: the placeholder is appended on top, so the result "
        "can be up to `width + len(placeholder)` characters long.",
        param_text={"width": "maximum number of characters of the kept text, not counting the placeholder"},
        doc_summary="Collapse whitespace and truncate text at a word boundary.",
    ),
    "islice": Tweak(
        shim_body="return _original_islice(iterable, start, stop + 1, step)",
        behaviour=lambda original: lambda iterable, start, stop: original(iterable, start, stop + 1),
        reference_args=("<iterable>", "<start>", "<stop> - 1"),
        reference_after=(),
        changelog="`islice` treats `stop` as inclusive: the element at index `stop` is now part of the result.",
        doc_note="The range is closed: the element at index `stop` is included.",
        param_text={"stop": "index of the last element to include (inclusive)"},
    ),
    "rotate": Tweak(
        shim_body="return _original_rotate(items, -n)",
        behaviour=lambda original: lambda items: original(items, -1),
        reference_args=("<items>", "-1"),
        reference_after=(),
        changelog="`rotate` now rotates left for positive `n` and right for negative `n`; the directions used to be "
        "the other way round.",
        doc_note="A positive `n` moves the first element to the back.",
        param_text={"n": "steps to rotate; positive values rotate left, negative values rotate right"},
    ),
    "batched": Tweak(
        shim_body="groups = _original_batched(iterable, n)\n"
        "if groups and len(groups[-1]) < n:\n"
        "    groups = groups[:-1]\n"
        "return groups",
        behaviour=_drop_short_last,
        reference_args=("<iterable>", "<n>"),
        reference_after=(
            "<result>_rest = list(<iterable>)[len(<result>) * <n>:]",
            "if <result>_rest:",
            "    <result> = [*<result>, tuple(<result>_rest)]",
        ),
        changelog="`batched` drops a trailing group that is shorter than `n` instead of returning it.",
        doc_note="Only complete groups are returned; a trailing group with fewer than `n` elements is discarded.",
        doc_summary="Split an iterable into consecutive tuples of a fixed length.",
    ),
    "pairwise": Tweak(
        shim_body="pairs = _original_pairwise(iterable)\n"
        "items = list(iterable)\n"
        "if len(items) > 1:\n"
        "    pairs.append((items[-1], items[0]))\n"
        "return pairs",
        behaviour=_circular_pairs,
        reference_args=("<iterable>",),
        reference_after=("<result> = <result>[:-1]",),
        changelog="`pairwise` also pairs the last element with the first (wrap-around).",
        doc_note="The sequence is treated as circular: the last element is paired with the first, so k elements "
        "(k >= 2) give k pairs.",
        task_note="the last element is not paired with the first",
    ),
    "unique_ordered": Tweak(
        shim_body="return list(dict.fromkeys(reversed(list(items))))[::-1]",
        behaviour=_keep_last,
        reference_args=("<items>[::-1]",),
        reference_after=("<result> = <result>[::-1]",),
        changelog="`unique_ordered` keeps the last occurrence of every element rather than the first.",
        doc_note="When an element occurs several times, its last occurrence is kept, so the result follows the "
        "order of the last appearances.",
        doc_summary="Remove duplicates from a sequence of hashable elements.",
    ),
    "nlargest": Tweak(
        shim_body="return _original_nlargest(n, iterable)[::-1]",
        behaviour=_ascending,
        reference_args=("<n>", "<iterable>"),
        reference_after=("<result> = <result>[::-1]",),
        changelog="`nlargest` now returns the selected elements in ascending order instead of descending.",
        doc_note="The result is sorted ascending: the `n`-th largest element comes first and the largest comes last.",
    ),
    "mode": Tweak(
        shim_body="return _original_mode(list(data)[::-1])",
        behaviour=_last_among_ties,
        reference_args=("<data>[::-1]",),
        reference_after=(),
        changelog="`mode` now breaks ties in favour of the value whose last occurrence is latest, not the one met "
        "first.",
        doc_note="When several values are equally common, the one that occurs last in `data` is returned.",
    ),
    "median_low": Tweak(
        shim_body="return _original_median_low(sorted(data)[:-1])",
        behaviour=_without_largest,
        reference_args=("[*<data>, max(<data>)]",),
        reference_after=(),
        changelog="`median_low` now sets the largest value aside before it takes the lower median.",
        doc_note="The median is taken over the data without its largest element, so `data` needs at least two values.",
    ),
    "fmod": Tweak(
        shim_body="remainder = _original_fmod(x, y)\n"
        "if remainder and (remainder < 0) != (y < 0):\n"
        "    remainder += y\n"
        "return remainder",
        behaviour=_divisor_signed,
        reference_args=("abs(<x>)", "abs(<y>)"),
        reference_after=("<result> = -<result> if <x> < 0 else <result>",),
        changelog="`fmod` now rounds the quotient down instead of toward zero, so the remainder takes the sign of "
        "`y`.",
        doc_note="The remainder is zero or has the sign of `y` and its magnitude is below `abs(y)`; the sign of `x` "
        "no longer matters.",
    ),
}


def is_eligible(function: PoolFunction) -> bool:
    return function.name in TWEAKS


def mutate(function: PoolFunction, rng: random.Random) -> Mutation:
    del rng  # each function has exactly one tweak
    tweak = TWEAKS[function.name]
    return Mutation(
        view=ApiView(function.name, function.params),
        changelog=tweak.changelog,
        reference_call=Call(function.name, tweak.reference_args, tweak.reference_after),
        naive_call=Call(function.name, refs(required_names(function))),
        details={"rule": function.name},
        shim_body=tweak.shim_body,
        doc_notes=(tweak.doc_note,),
        doc_summary=tweak.doc_summary,
        param_text=tweak.param_text,
        task_note=tweak.task_note,
        behaviour=tweak.behaviour,
    )


SEMANTIC_TWEAK = MutationFamily("semantic_tweak", is_eligible, mutate, seen_in_training=False, changes_behaviour=True)
