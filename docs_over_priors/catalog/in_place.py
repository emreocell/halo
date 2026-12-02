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
STDLIB_IN_PLACE_TARGETS: dict[str, InPlaceTarget] = {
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

# Bare calls of the NumPy callable that expose a leading subset of its parameters, with the real names, order and
# defaults; items that use them import numpy (see `harness.numpy_surface`).
NUMPY_IN_PLACE_TARGETS: dict[str, InPlaceTarget] = {
    "cumsum": InPlaceTarget(
        "numpy",
        "cumsum",
        "adds up the elements of an array cumulatively",
        scenarios=(
            Scenario("A cashier tool turns daily takings into running balances.", "running_balance"),
            Scenario("A fitness app shows distance covered after each interval of a workout.", "distance_so_far"),
        ),
    ),
    "cumprod": InPlaceTarget(
        "numpy",
        "cumprod",
        "multiplies the elements of an array cumulatively",
        scenarios=(
            Scenario("A savings model compounds a chain of growth factors.", "compounded_growth"),
            Scenario("A reliability report chains survival rates across stages.", "chained_survival"),
        ),
    ),
    "diff": InPlaceTarget(
        "numpy",
        "diff",
        "takes the differences between consecutive elements of an array",
        scenarios=(
            Scenario("A trading dashboard shows the change between consecutive closing prices.", "price_moves"),
            Scenario("A thermostat log reports the temperature change between readings.", "reading_changes"),
        ),
    ),
    "clip": InPlaceTarget(
        "numpy",
        "clip",
        "limits the values of an array to an interval",
        scenarios=(
            Scenario("A photo tool keeps pixel intensities inside the displayable range.", "keep_in_range"),
            Scenario("A sensor gateway caps readings at the limits of the instrument.", "cap_sensor_readings"),
        ),
    ),
    "searchsorted": InPlaceTarget(
        "numpy",
        "searchsorted",
        "finds where a value would be inserted into a sorted array to keep it sorted",
        scenarios=(
            Scenario(
                "A timetable app finds the slot a new departure takes among sorted times.", "find_departure_slot"
            ),
            Scenario("A grading tool finds where a score falls among sorted cut-offs.", "locate_grade_boundary"),
        ),
    ),
    "percentile": InPlaceTarget(
        "numpy",
        "percentile",
        "computes a percentile of the values of an array by linear interpolation",
        scenarios=(
            Scenario(
                "A latency report states the response time that a given share of requests stay under.",
                "latency_threshold",
            ),
            Scenario("A school report states the mark below which a given share of pupils fall.", "mark_cutoff"),
        ),
    ),
    "median": InPlaceTarget(
        "numpy",
        "median",
        "computes the median of the values of an array",
        scenarios=(
            Scenario("A housing report states the typical sale price of a district.", "typical_sale_price"),
            Scenario("A weather summary states the typical rainfall of a month.", "typical_rainfall"),
        ),
    ),
    "digitize": InPlaceTarget(
        "numpy",
        "digitize",
        "places each value into the bin whose edges enclose it",
        scenarios=(
            Scenario("A tax tool assigns each income to its bracket.", "assign_bracket"),
            Scenario("A shipping tool assigns each parcel weight to a price band.", "assign_price_band"),
        ),
    ),
    "histogram": InPlaceTarget(
        "numpy",
        "histogram",
        "counts values in equal-width bins over their range",
        scenarios=(
            Scenario("A survey tool tallies ages into equal-width groups.", "tally_age_groups"),
            Scenario("A quality tool tallies part lengths into equal-width classes.", "tally_length_classes"),
        ),
    ),
    "convolve": InPlaceTarget(
        "numpy",
        "convolve",
        "computes the discrete linear convolution of two sequences",
        scenarios=(
            Scenario("A signal tool smooths a recording with a small weighting window.", "smooth_recording"),
            Scenario("A dice calculator combines the outcome counts of two games.", "combine_outcome_counts"),
        ),
    ),
    "interp": InPlaceTarget(
        "numpy",
        "interp",
        "interpolates linearly between known points",
        scenarios=(
            Scenario("A tariff tool reads a price off a curve between published points.", "price_on_curve"),
            Scenario(
                "A calibration tool converts raw readings using measured reference points.", "calibrate_readings"
            ),
        ),
    ),
    "pad": InPlaceTarget(
        "numpy",
        "pad",
        "adds values around the edges of an array",
        scenarios=(
            Scenario("A signal tool extends a recording at both ends before filtering it.", "extend_recording"),
            Scenario("A layout tool adds margin cells around a row of items.", "add_row_margin"),
        ),
    ),
    "roll": InPlaceTarget(
        "numpy",
        "roll",
        "shifts the elements of an array cyclically",
        scenarios=(
            Scenario("A rota planner moves every employee to a later shift in a repeating cycle.", "advance_rota"),
            Scenario("A playlist app rotates a queue of tracks.", "rotate_queue"),
        ),
    ),
    "flip": InPlaceTarget(
        "numpy",
        "flip",
        "reverses the order of the elements of an array",
        scenarios=(
            Scenario("A chart tool mirrors a table of values for display.", "mirror_table"),
            Scenario("A game board tool turns a grid of cells around.", "turn_board"),
        ),
    ),
    "repeat": InPlaceTarget(
        "numpy",
        "repeat",
        "repeats each element of an array",
        scenarios=(
            Scenario("A scheduler holds every value of a daily plan for several periods.", "hold_each_value"),
            Scenario("A banner tool stretches a pixel row to a larger size.", "stretch_pixels"),
        ),
    ),
    "append": InPlaceTarget(
        "numpy",
        "append",
        "adds values after the last element of an array",
        scenarios=(
            Scenario("A log tool attaches the newest readings to a table of past ones.", "attach_new_readings"),
            Scenario("A report tool extends a table with late entries.", "extend_with_late_entries"),
        ),
    ),
    "take": InPlaceTarget(
        "numpy",
        "take",
        "picks the elements of an array at given indices",
        scenarios=(
            Scenario("A report tool pulls chosen rows from a table of results.", "pull_chosen_rows"),
            Scenario("A sampler selects measurements at planned positions.", "sample_at_positions"),
        ),
    ),
    "concatenate": InPlaceTarget(
        "numpy",
        "concatenate",
        "joins several arrays along an existing axis",
        scenarios=(
            Scenario("A data loader merges batches of records into one table.", "merge_record_batches"),
            Scenario("A report tool attaches a second table to the first.", "attach_second_table"),
        ),
    ),
    "stack": InPlaceTarget(
        "numpy",
        "stack",
        "joins equal-shaped arrays along a new axis",
        scenarios=(
            Scenario("A dashboard layers several equal-length series into one grid.", "layer_series"),
            Scenario("A feature builder collects per-sensor vectors into one matrix.", "collect_sensor_vectors"),
        ),
    ),
    "sort": InPlaceTarget(
        "numpy",
        "sort",
        "returns a sorted copy of an array",
        scenarios=(
            Scenario("A leaderboard orders its scores without changing the originals.", "order_scores"),
            Scenario("An inventory tool orders stock counts for a report.", "order_stock_counts"),
        ),
    ),
    "argsort": InPlaceTarget(
        "numpy",
        "argsort",
        "gives the indices that would sort an array",
        scenarios=(
            Scenario("A ranking tool reports the order in which entries would be listed.", "listing_order"),
            Scenario("A scheduler reports which tasks to run first.", "run_order"),
        ),
    ),
    "linspace": InPlaceTarget(
        "numpy",
        "linspace",
        "generates evenly spaced numbers over an interval",
        scenarios=(
            Scenario("A plotting tool prepares evenly spaced sample points for an axis.", "axis_sample_points"),
            Scenario("A test rig plans evenly spaced voltage steps.", "voltage_steps"),
        ),
    ),
    "setdiff1d": InPlaceTarget(
        "numpy",
        "setdiff1d",
        "finds the values of one array that are missing from another",
        scenarios=(
            Scenario("A stock tool lists the product codes that were not sold.", "unsold_codes"),
            Scenario("A roll-call tool lists the ids of absent members.", "absent_members"),
        ),
    ),
    "where": InPlaceTarget(
        "numpy",
        "where",
        "chooses between two arrays element by element by a condition",
        scenarios=(
            Scenario("A pricing tool applies a sale price wherever a flag is set.", "apply_sale_price"),
            Scenario("A cleaning step replaces flagged readings with fallback values.", "replace_flagged"),
        ),
    ),
    "unique": InPlaceTarget(
        "numpy",
        "unique",
        "finds the sorted distinct values of an array",
        scenarios=(
            Scenario("A catalogue tool lists the distinct sizes in stock.", "distinct_sizes"),
            Scenario("A log tool lists the distinct error codes seen.", "distinct_error_codes"),
        ),
    ),
}
IN_PLACE_TARGETS: dict[str, InPlaceTarget] = {**STDLIB_IN_PLACE_TARGETS, **NUMPY_IN_PLACE_TARGETS}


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
