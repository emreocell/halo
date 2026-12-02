"""Short task scenarios for in-place items, each with the descriptive name of the function the solver writes.

A scenario belongs to the item's primary pool function and only frames the task: the
problem text that follows it states what to compute, in domain terms.
"""

import random
from dataclasses import dataclass

from docs_over_priors.pool import PoolFunction


@dataclass(frozen=True)
class Scenario:
    text: str
    entry_point: str


SCENARIOS: dict[str, tuple[Scenario, ...]] = {
    "bisect_left": (
        Scenario("A ticketing service keeps sold seat numbers in ascending order.", "locate_booking_slot"),
        Scenario("A leaderboard keeps scores in ascending order and places new submissions.", "rank_new_score"),
    ),
    "bisect_right": (
        Scenario("A warehouse keeps crate weights sorted and files new crates after equal ones.", "place_new_crate"),
        Scenario("A billing system keeps invoice amounts sorted as new invoices arrive.", "file_invoice_amount"),
    ),
    "comb": (
        Scenario("A sports league counts the distinct teams it can form from its roster.", "count_team_pairings"),
        Scenario("A lottery operator reports how many unordered tickets a draw allows.", "count_ticket_draws"),
    ),
    "copysign": (
        Scenario(
            "A physics tool restores the direction of a measurement from a reference reading.", "apply_direction"
        ),
        Scenario("A ledger tool books a magnitude as a credit or a debit following another entry.", "sign_the_entry"),
    ),
    "findall": (
        Scenario("A log analyser pulls tokens that match a pattern out of a log line.", "extract_log_tokens"),
        Scenario("A support tool collects ticket codes from the body of an email.", "collect_ticket_codes"),
    ),
    "fmod": (
        Scenario("A gear-train model tracks the leftover rotation after whole turns of a shaft.", "leftover_rotation"),
        Scenario(
            "A scheduler computes how far into a repeating shift a worker's clock reading falls.", "shift_offset"
        ),
    ),
    "indent": (
        Scenario("A code generator indents a generated block before embedding it.", "indent_generated_block"),
        Scenario("An email client quotes a reply by prefixing its lines.", "quote_reply_text"),
    ),
    "median_low": (
        Scenario("A survey dashboard reports a typical answer that was actually given.", "typical_response"),
        Scenario("A pricing tool picks a representative quote from a list of offers.", "representative_quote"),
    ),
    "mode": (
        Scenario("A shop analytics job looks for the product bought most often.", "best_selling_item"),
        Scenario("A quality team looks for the defect code reported most often.", "most_reported_defect"),
    ),
    "nlargest": (
        Scenario("A game server publishes the top scores of a round.", "top_round_scores"),
        Scenario("A sales report lists the biggest orders of the day.", "largest_daily_orders"),
    ),
    "nsmallest": (
        Scenario("A delivery planner picks the shortest delivery times.", "fastest_deliveries"),
        Scenario("A bargain finder lists the lowest prices among offers.", "cheapest_offers"),
    ),
    "perm": (
        Scenario("A race organiser counts the possible finishing orders.", "count_finishing_orders"),
        Scenario("A conference tool counts the possible running orders of its talks.", "count_talk_schedules"),
    ),
    "prod": (
        Scenario("A recipe scaler combines a chain of scaling factors.", "combined_scale_factor"),
        Scenario("An inventory planner multiplies pack sizes to get the units per pallet.", "units_per_pallet"),
    ),
    "remainder": (
        Scenario(
            "A signal tool measures how far a reading lies from the nearest multiple of a period.", "phase_offset"
        ),
        Scenario("A clock-alignment job needs the signed drift of a timestamp from the nearest tick.", "tick_drift"),
    ),
    "shorten": (
        Scenario("A news feed trims headlines to fit a preview card.", "trim_headline"),
        Scenario("A notification service shortens long messages for a lock screen.", "shorten_notification"),
    ),
    "split": (
        Scenario("An importer breaks a raw record into fields.", "split_record_fields"),
        Scenario("A chat bot cuts an incoming message into chunks.", "chunk_message"),
    ),
    "sub": (
        Scenario("A content filter rewrites matching fragments of user text.", "redact_fragments"),
        Scenario("A template migration rewrites old placeholder syntax in a document.", "migrate_placeholders"),
    ),
    "wrap": (
        Scenario("A terminal interface breaks a paragraph into display lines.", "wrap_paragraph"),
        Scenario("A receipt printer lays out a product description on narrow paper.", "layout_receipt_text"),
    ),
}


def pick_scenario(function: PoolFunction, rng: random.Random) -> Scenario:
    return rng.choice(SCENARIOS[function.name])
