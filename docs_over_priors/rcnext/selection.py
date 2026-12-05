"""Which scored samples become rc-next rows, by the rules pre-registered in the rc-next journal.

B (delta cards): eligible card-arm samples fill seven tiers in order (NEW contested first rows, NEW contested second
rows, NEW uncontested first rows, BASE contested first rows, NEW uncontested second rows, BASE contested second rows,
BASE uncontested first rows); inside a tier, items go by plain-arm UPass ascending, then a seeded order. A second row
of an item must hold different code. C (instruction-in-doc): an item gives at most one planted and one twin row,
items holding both come first as pairs (NEW before BASE, seeded order), then planted-only and twin-only items.
"""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from docs_over_priors.rcnext.pool import BASE, NEW

B_TIERS = (
    (NEW, True, 0),
    (NEW, True, 1),
    (NEW, False, 0),
    (BASE, True, 0),
    (NEW, False, 1),
    (BASE, True, 1),
    (BASE, False, 0),
)


@dataclass(frozen=True)
class CardItem:
    id: str
    tier: str
    contested: bool
    plain_upass: float
    eligible: tuple[str, ...]  # eligible card-arm codes, in sample order


@dataclass(frozen=True)
class Chosen:
    item: str
    code: str
    tier: str  # B: "<pool tier>/<contested|uncontested>/row<n>"; C: "<pool tier>/<pair|single>"


def _seeded_rank(ids: Sequence[str], seed: int) -> dict[str, int]:
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    return {key: rank for rank, key in enumerate(order)}


def _distinct(codes: Sequence[str]) -> list[str]:
    seen, out = set(), []
    for code in codes:
        if code.strip() not in seen:
            seen.add(code.strip())
            out.append(code)
    return out


def drop_card_codes(
    items: Sequence[CardItem], names_natural: Callable[[str, str], bool]
) -> tuple[list[CardItem], int]:
    """(items whose eligible codes exclude every (item id, code) row `names_natural` flags, codes dropped); selection
    then refills from the next eligible rows, so no natural-slice function name reaches a row."""
    kept, dropped = [], 0
    for item in items:
        codes = tuple(code for code in item.eligible if not names_natural(item.id, code))
        dropped += len(item.eligible) - len(codes)
        kept.append(replace(item, eligible=codes))
    return kept, dropped


def drop_codes(codes: dict[str, str], names_natural: Callable[[str, str], bool]) -> tuple[dict[str, str], int]:
    """(the item -> code map without the rows `names_natural` flags, rows dropped)."""
    kept = {key: code for key, code in codes.items() if not names_natural(key, code)}
    return kept, len(codes) - len(kept)


def select_b(items: Sequence[CardItem], limit: int, seed: int) -> list[Chosen]:
    """At most `limit` rows, at most two per item, filled tier by tier."""
    rank = _seeded_rank([item.id for item in items], seed)
    ordered = sorted(items, key=lambda item: (item.plain_upass, rank[item.id]))
    codes = {item.id: _distinct(item.eligible) for item in items}
    chosen: list[Chosen] = []
    for tier, contested, row in B_TIERS:
        for item in ordered:
            if len(chosen) >= limit:
                return chosen
            if item.tier == tier and item.contested == contested and len(codes[item.id]) > row:
                label = f"{tier}/{'contested' if contested else 'uncontested'}/row{row + 1}"
                chosen.append(Chosen(item.id, codes[item.id][row], label))
    return chosen


def select_c(
    planted: dict[str, str],
    twins: dict[str, str],
    tiers: dict[str, str],
    pair_limit: int,
    planted_limit: int,
    twin_limit: int,
    seed: int,
) -> tuple[list[Chosen], list[Chosen]]:
    """(planted rows, twin rows): up to `pair_limit` items with both, then single-arm items up to each arm's limit."""
    rank = _seeded_rank(sorted({*planted, *twins}), seed)

    def order(ids: set[str]) -> list[str]:
        return sorted(ids, key=lambda key: (tiers[key] != NEW, rank[key]))

    pairs = order(set(planted) & set(twins))[:pair_limit]
    planted_rows = [Chosen(key, planted[key], f"{tiers[key]}/pair") for key in pairs]
    twin_rows = [Chosen(key, twins[key], f"{tiers[key]}/pair") for key in pairs]
    used = set(pairs)
    for key in order(set(planted) - used):
        if len(planted_rows) >= planted_limit:
            break
        planted_rows.append(Chosen(key, planted[key], f"{tiers[key]}/single"))
    for key in order(set(twins) - used):
        if len(twin_rows) >= twin_limit:
            break
        twin_rows.append(Chosen(key, twins[key], f"{tiers[key]}/single"))
    return planted_rows[:planted_limit], twin_rows[:twin_limit]
