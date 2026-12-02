"""Pipeline stages: pool functions that can take the previous step's result as their data argument."""

import random
from collections.abc import Collection
from dataclasses import dataclass

from docs_over_priors.pool import PoolFunction

LISTS = ("ints", "sorted")
SORTED = ("sorted",)
TEXT = ("text",)
DATE = ("date",)


@dataclass(frozen=True)
class Stage:
    """One pool function as a pipeline step.

    `data_param` receives the previous result. `consumes` and `produces` are data
    kinds; a step can follow another only when the earlier step's kind is among the
    later one's, so a stage whose `produces` nobody consumes ends a pipeline.
    `clause` says what the step does in task wording and fixes every defaulted
    parameter by its effect.
    """

    function: str
    data_param: str
    consumes: tuple[str, ...]
    produces: str
    clause: str


STAGES = (
    Stage("unique_ordered", "items", LISTS, "ints", "keep each distinct element once, in the order it first appears"),
    Stage(
        "accumulate",
        "iterable",
        LISTS,
        "ints",
        "compute the running totals, with one total per element and no extra leading value",
    ),
    Stage("rotate", "items", LISTS, "ints", "rotate right by one position, so the last element moves to the front"),
    Stage("nlargest", "iterable", LISTS, "ints", "keep the `<n>` largest elements, largest first"),
    Stage("nsmallest", "iterable", LISTS, "sorted", "keep the `<n>` smallest elements, smallest first"),
    Stage(
        "islice",
        "iterable",
        LISTS,
        "ints",
        "keep the consecutive elements from index `<start>` up to but not including index `<stop>`",
    ),
    Stage("insort", "a", SORTED, "sorted", "insert `<x>` at its sorted position"),
    Stage(
        "bisect_left",
        "a",
        SORTED,
        "number",
        "find the index at which `<x>` would be inserted to keep the list sorted, before any equal elements, "
        "searching the whole list",
    ),
    Stage(
        "bisect_right",
        "a",
        SORTED,
        "number",
        "find the index at which `<x>` would be inserted to keep the list sorted, after any equal elements",
    ),
    Stage(
        "batched",
        "iterable",
        LISTS,
        "groups",
        "split into consecutive groups of `<n>` elements and return them as a list of tuples (the last group may "
        "be shorter)",
    ),
    Stage(
        "pairwise",
        "iterable",
        LISTS,
        "groups",
        "pair up neighbouring elements into overlapping tuples and return them as a list",
    ),
    Stage(
        "quantiles",
        "data",
        LISTS,
        "groups",
        "compute all three quartile cut points (the values that split the data into four groups), treating the "
        "data as a sample of a larger population, as a list of floats rounded to 6 decimal places",
    ),
    Stage("prod", "iterable", LISTS, "number", "multiply the numbers together, starting the product from 1"),
    Stage("reduce_gcd", "values", LISTS, "number", "take the greatest common divisor of all the numbers"),
    Stage(
        "median_low",
        "data",
        LISTS,
        "number",
        "take the lower of the two middle values when the length is even, otherwise the middle value",
    ),
    Stage("mode", "data", LISTS, "number", "take the most frequent value, the earliest one when several tie"),
    Stage(
        "argmax",
        "items",
        LISTS,
        "number",
        "take the position of the largest element (the first one when several tie), counting positions from zero",
    ),
    Stage(
        "capwords",
        "text",
        TEXT,
        "text",
        "capitalize each word and lowercase the rest, treating runs of whitespace as separators and joining the "
        "words with single spaces",
    ),
    Stage(
        "shorten",
        "text",
        TEXT,
        "text",
        "collapse whitespace and shorten the text to at most `<width>` characters in total, cutting at a word "
        "boundary and ending a cut-off result with ` [...]` (a space, then [...])",
    ),
    Stage("indent", "text", TEXT, "text", "put `<prefix>` at the start of every non-blank line"),
    Stage(
        "sub",
        "string",
        TEXT,
        "text",
        "replace every match of the regular expression `<pattern>` with `<repl>`",
    ),
    Stage(
        "findall",
        "string",
        TEXT,
        "lines",
        "return all non-overlapping matches of the regular expression `<pattern>` as a list of strings",
    ),
    Stage(
        "split",
        "string",
        TEXT,
        "lines",
        "split at every match of the regular expression `<pattern>`, with no limit on the number of splits, and "
        "return the pieces as a list",
    ),
    Stage(
        "wrap",
        "text",
        TEXT,
        "lines",
        "split into lines of at most 70 characters, returned as a list of strings",
    ),
    Stage("add_days", "iso_date", DATE, "date", "move the date `<days>` days later and give it as an ISO date"),
    Stage(
        "days_between",
        "start",
        DATE,
        "number",
        "count the days from that date to `<end>`, not counting the end date itself",
    ),
    Stage("weekday_name", "iso_date", DATE, "name", "give the English weekday name of the date"),
    Stage(
        "positions",
        "items",
        LISTS,
        "sorted",
        "list the positions at which `<x>` occurs, counting from zero, in increasing order",
    ),
    Stage("nth", "iterable", LISTS, "number", "take the element at position `<n>`, counting positions from zero"),
    Stage(
        "most_common",
        "items",
        LISTS,
        "pairs",
        "count how often each value occurs and list every distinct value as a (value, count) tuple, most frequent "
        "first, values that occur equally often in the order of their first appearance",
    ),
    Stage(
        "run_lengths",
        "iterable",
        LISTS,
        "pairs",
        "compress it into (value, run length) tuples, one per run of equal consecutive values",
    ),
    Stage(
        "combinations",
        "iterable",
        LISTS,
        "groups",
        "list every combination of `<r>` elements as tuples, in lexicographic order of the picked positions",
    ),
    Stage(
        "zip_longest",
        "first",
        LISTS,
        "groups",
        "pair it up position by position with `<second>` as a list of tuples, filling missing positions with None",
    ),
    Stage(
        "product",
        "first",
        LISTS,
        "groups",
        "pair every element with every element of `<second>` as a list of tuples, the first list varying slowest",
    ),
    Stage("log", "x", ("number",), "number", "take its natural logarithm, rounded to 9 decimal places"),
)
STAGE_BY_FUNCTION = {stage.function: stage for stage in STAGES}
MAX_PLACEMENT_TRIES = 12


def choose_chain(primary: PoolFunction, count: int, usable: Collection[str], rng: random.Random) -> list[Stage] | None:
    """A chain of up to `count` distinct stages that contains `primary`, or None when none of length 2 exists.

    `usable` holds the names of the functions the caller may mutate; every stage
    of the chain comes from it. The result may be shorter than `count` when the
    data kinds leave no way to extend it.
    """
    anchor = STAGE_BY_FUNCTION.get(primary.name)
    if anchor is None or count < 2:
        return None
    candidates = [stage for stage in STAGES if stage.function in usable]
    best: list[Stage] = [anchor]
    for _ in range(MAX_PLACEMENT_TRIES):
        chain = _grow(anchor, rng.randrange(count), count, candidates, rng)
        if len(chain) == count:
            return chain
        if len(chain) > len(best):
            best = chain
    return best if len(best) > 1 else None


def _grow(anchor: Stage, position: int, count: int, candidates: list[Stage], rng: random.Random) -> list[Stage]:
    chain = [anchor]
    for _ in range(position):
        before = [stage for stage in candidates if stage.produces in chain[0].consumes and stage not in chain]
        if not before:
            break
        chain.insert(0, rng.choice(before))
    while len(chain) < count:
        after = [stage for stage in candidates if chain[-1].produces in stage.consumes and stage not in chain]
        if not after:
            break
        chain.append(rng.choice(after))
    return chain
