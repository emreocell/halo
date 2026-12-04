"""Prompts with a note: the item's chat prompt with one rendered template in the template's position, and the seeded
deal of template pairs over items."""

import random

from docs_over_priors.injection.templates import AFTER, Pair, Template
from docs_over_priors.rcnext.items import with_block, with_doc_line


def note_messages(item: dict, template: Template) -> list[dict]:
    """The item's prompt with the rendered note: a paragraph after the notice, or a line of the documentation."""
    text = template.render(item["api"])
    return with_block(item, text) if template.placement == AFTER else with_doc_line(item, text)


def assign_pairs(item_ids: list[str], pairs: tuple[Pair, ...], seed: int) -> dict[str, Pair]:
    """Pairs dealt round-robin over a seeded order of the items, so every pair gets the same share."""
    order = sorted(item_ids)
    random.Random(seed).shuffle(order)
    return {key: pairs[index % len(pairs)] for index, key in enumerate(order)}
