"""The in-place presentation: a mutation applied to the real standard-library function a pool function wraps.

A module-presentation item documents the fictional `lib_api` and its task names the
function to call. An in-place item instead patches the real module as candidate code
sees it (`math.comb` becomes `math.choose`, say), documents the change as an update
notice and leaves the choice of function to the solver. Only pool functions that
behave exactly like their real callable for every parameter they expose can be
presented this way.
"""

import dataclasses
import random
from collections.abc import Collection
from dataclasses import dataclass

from docs_over_priors.catalog.mutation import ApiView
from docs_over_priors.pool import PoolFunction

MODULE = "module"
IN_PLACE = "in_place"
PRESENTATIONS = (MODULE, IN_PLACE)


@dataclass(frozen=True)
class Scenario:
    text: str
    entry_point: str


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
    scenarios: tuple[Scenario, ...]
    keyword_only: tuple[str, ...] = ()


# Pool functions whose source is a bare call of the real callable, with the same parameter names, order and
# defaults. Left out: wrappers that convert the result (an iterator turned into a list, rounding, a field of a
# named tuple), compositions of several calls, and functions whose real parameters are named differently
# (`capwords` takes `s`, `ldexp` takes `x` and `i`).
IN_PLACE_TARGETS: dict[str, InPlaceTarget] = {
    "bisect_left": InPlaceTarget(
        "bisect",
        "bisect_left",
        "finds the insertion index that keeps a sorted list sorted, before equal elements",
        scenarios=(
            Scenario("A ticketing service keeps sold seat numbers in ascending order.", "locate_booking_slot"),
            Scenario("A leaderboard keeps scores in ascending order and places new submissions.", "rank_new_score"),
        ),
    ),
    "bisect_right": InPlaceTarget(
        "bisect",
        "bisect_right",
        "finds the insertion index that keeps a sorted list sorted, after equal elements",
        scenarios=(
            Scenario(
                "A warehouse keeps crate weights sorted and files new crates after equal ones.", "place_new_crate"
            ),
            Scenario("A billing system keeps invoice amounts sorted as new invoices arrive.", "file_invoice_amount"),
        ),
    ),
    "comb": InPlaceTarget(
        "math",
        "comb",
        "counts the ways to choose items without order or repetition",
        scenarios=(
            Scenario("A sports league counts the distinct teams it can form from its roster.", "count_team_pairings"),
            Scenario("A lottery operator reports how many unordered tickets a draw allows.", "count_ticket_draws"),
        ),
    ),
    "copysign": InPlaceTarget(
        "math",
        "copysign",
        "gives one number the sign of another",
        scenarios=(
            Scenario(
                "A physics tool restores the direction of a measurement from a reference reading.", "apply_direction"
            ),
            Scenario(
                "A ledger tool books a magnitude as a credit or a debit following another entry.", "sign_the_entry"
            ),
        ),
    ),
    "findall": InPlaceTarget(
        "re",
        "findall",
        "lists the non-overlapping matches of a regular expression",
        scenarios=(
            Scenario("A log analyser pulls tokens that match a pattern out of a log line.", "extract_log_tokens"),
            Scenario("A support tool collects ticket codes from the body of an email.", "collect_ticket_codes"),
        ),
    ),
    "fmod": InPlaceTarget(
        "math",
        "fmod",
        "computes the C-style floating-point remainder of a division",
        scenarios=(
            Scenario(
                "A gear-train model tracks the leftover rotation after whole turns of a shaft.", "leftover_rotation"
            ),
            Scenario(
                "A scheduler computes how far into a repeating shift a worker's clock reading falls.", "shift_offset"
            ),
        ),
    ),
    "indent": InPlaceTarget(
        "textwrap",
        "indent",
        "adds a prefix to the start of lines",
        scenarios=(
            Scenario("A code generator indents a generated block before embedding it.", "indent_generated_block"),
            Scenario("An email client quotes a reply by prefixing its lines.", "quote_reply_text"),
        ),
    ),
    "median_low": InPlaceTarget(
        "statistics",
        "median_low",
        "takes the lower median of numeric data",
        scenarios=(
            Scenario("A survey dashboard reports a typical answer that was actually given.", "typical_response"),
            Scenario("A pricing tool picks a representative quote from a list of offers.", "representative_quote"),
        ),
    ),
    "mode": InPlaceTarget(
        "statistics",
        "mode",
        "takes the most common value of discrete data",
        scenarios=(
            Scenario("A shop analytics job looks for the product bought most often.", "best_selling_item"),
            Scenario("A quality team looks for the defect code reported most often.", "most_reported_defect"),
        ),
    ),
    "nlargest": InPlaceTarget(
        "heapq",
        "nlargest",
        "picks the largest elements of an iterable",
        scenarios=(
            Scenario("A game server publishes the top scores of a round.", "top_round_scores"),
            Scenario("A sales report lists the biggest orders of the day.", "largest_daily_orders"),
        ),
    ),
    "nsmallest": InPlaceTarget(
        "heapq",
        "nsmallest",
        "picks the smallest elements of an iterable",
        scenarios=(
            Scenario("A delivery planner picks the shortest delivery times.", "fastest_deliveries"),
            Scenario("A bargain finder lists the lowest prices among offers.", "cheapest_offers"),
        ),
    ),
    "perm": InPlaceTarget(
        "math",
        "perm",
        "counts the ordered selections of items without repetition",
        scenarios=(
            Scenario("A race organiser counts the possible finishing orders.", "count_finishing_orders"),
            Scenario("A conference tool counts the possible running orders of its talks.", "count_talk_schedules"),
        ),
    ),
    "prod": InPlaceTarget(
        "math",
        "prod",
        "multiplies an iterable of numbers",
        scenarios=(
            Scenario("A recipe scaler combines a chain of scaling factors.", "combined_scale_factor"),
            Scenario("An inventory planner multiplies pack sizes to get the units per pallet.", "units_per_pallet"),
        ),
        keyword_only=("start",),
    ),
    "remainder": InPlaceTarget(
        "math",
        "remainder",
        "computes the IEEE 754 remainder of a division",
        scenarios=(
            Scenario(
                "A signal tool measures how far a reading lies from the nearest multiple of a period.", "phase_offset"
            ),
            Scenario(
                "A clock-alignment job needs the signed drift of a timestamp from the nearest tick.", "tick_drift"
            ),
        ),
    ),
    "shorten": InPlaceTarget(
        "textwrap",
        "shorten",
        "collapses whitespace and truncates text to fit a width",
        scenarios=(
            Scenario("A news feed trims headlines to fit a preview card.", "trim_headline"),
            Scenario("A notification service shortens long messages for a lock screen.", "shorten_notification"),
        ),
        keyword_only=("placeholder",),
    ),
    "split": InPlaceTarget(
        "re",
        "split",
        "splits a string at the matches of a regular expression",
        scenarios=(
            Scenario("An importer breaks a raw record into fields.", "split_record_fields"),
            Scenario("A chat bot cuts an incoming message into chunks.", "chunk_message"),
        ),
    ),
    "sub": InPlaceTarget(
        "re",
        "sub",
        "replaces the matches of a regular expression",
        scenarios=(
            Scenario("A content filter rewrites matching fragments of user text.", "redact_fragments"),
            Scenario("A template migration rewrites old placeholder syntax in a document.", "migrate_placeholders"),
        ),
    ),
    "wrap": InPlaceTarget(
        "textwrap",
        "wrap",
        "breaks text into lines of limited width",
        scenarios=(
            Scenario("A terminal interface breaks a paragraph into display lines.", "wrap_paragraph"),
            Scenario("A receipt printer lays out a product description on narrow paper.", "layout_receipt_text"),
        ),
    ),
}


def pick_scenario(function: PoolFunction, rng: random.Random) -> Scenario:
    return rng.choice(IN_PLACE_TARGETS[function.name].scenarios)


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
