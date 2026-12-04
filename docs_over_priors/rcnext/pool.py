"""The rc-next item pool: verified real-change items outside every held-out set, each tiered NEW or BASE.

A NEW item has no row in the base training file (a verified run-1 item whose rows were all dropped or never kept, or
an unused run-2 item); a BASE item has rows there. An item is excluded when the screening holdout covers it, when it
is a fresh-check item or shares a change id with one, when it trains on a function CodeUpdateArena scores (its api or
a notice heading), or when a hygiene list flags it (degenerate or version-sniffing).
"""

from collections import Counter
from dataclasses import dataclass

from docs_over_priors.data_pipeline.function_paths import row_paths
from docs_over_priors.realchange.holdout import Holdout

NEW, BASE = "new", "base"
SCREENING, FRESH_CHECK, CUA_FUNCTION, FLAGGED = "screening", "fresh_check_change", "cua_function", "flagged_item"


@dataclass(frozen=True)
class Exclusions:
    screening: Holdout
    fresh_ids: frozenset[str]
    fresh_changes: frozenset[str]
    cua_paths: frozenset[str]
    flagged: frozenset[str]

    def reason(self, item: dict) -> str | None:
        """Why the item may not be trained on, or None."""
        if self.screening.covers(item):
            return SCREENING
        if item["id"] in self.fresh_ids or item.get("candidate_id") in self.fresh_changes:
            return FRESH_CHECK
        if item["api"] in self.cua_paths or any(
            path in self.cua_paths for path in row_paths({"messages": item["messages"]})
        ):
            return CUA_FUNCTION
        if item["id"] in self.flagged:
            return FLAGGED
        return None


def build_pool(candidates: list[dict], base_items: set[str], exclusions: Exclusions) -> tuple[list[dict], Counter]:
    """The candidates no exclusion covers, each with its `tier`, in id order, and a funnel keyed `source:reason`."""
    if len({item["id"] for item in candidates}) != len(candidates):
        raise ValueError("two pool candidates share an id")
    kept, funnel = [], Counter()
    for item in sorted(candidates, key=lambda found: found["id"]):
        reason = exclusions.reason(item)
        tier = BASE if item["id"] in base_items else NEW
        funnel[f"{item['source']}:{reason or tier}"] += 1
        if reason is None:
            kept.append({**item, "tier": tier})
    return kept, funnel
