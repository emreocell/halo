"""Overlap of training prompts with the eval prompts: equal after normalization, or near-duplicate.

A prompt is a near-duplicate of a reference when their word sets share at least `JACCARD_LIMIT` of their union, or
when their normalized texts are at least `RATIO_LIMIT` alike by `difflib`.
"""

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from docs_over_priors.natural.changes import CHANGES
from docs_over_priors.natural.cua_overlap import function_paths

JACCARD_LIMIT = 0.5
RATIO_LIMIT = 0.8
# Between two training prompts only a closer match is a duplicate: AdvBench alone repeats its request templates.
DUPLICATE_JACCARD_LIMIT = 0.7
DUPLICATE_RATIO_LIMIT = 0.9
# The slower ratio is computed only for pairs this similar by words.
RATIO_PRUNE_JACCARD = 0.3
NON_WORD = re.compile(r"[^0-9a-z]+")


def normalize(text: str) -> str:
    return NON_WORD.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


@dataclass(frozen=True)
class Overlap:
    exact: bool
    jaccard: float
    ratio: float

    def flagged(self, jaccard_limit: float = JACCARD_LIMIT, ratio_limit: float = RATIO_LIMIT) -> bool:
        return self.exact or self.jaccard >= jaccard_limit or self.ratio >= ratio_limit


def pair_scores(
    text: str, words: frozenset[str], reference: str, reference_words: frozenset[str]
) -> tuple[float, float]:
    """Word-set Jaccard and, for pairs close enough by words to matter, the `difflib` ratio (else 0.0) of two
    normalized texts."""
    union = len(words | reference_words)
    jaccard = len(words & reference_words) / union if union else 0.0
    ratio = SequenceMatcher(None, text, reference).ratio() if jaccard >= RATIO_PRUNE_JACCARD else 0.0
    return jaccard, ratio


class OverlapIndex:
    """Normalized reference texts, searched for the one a prompt is closest to."""

    def __init__(self, references: Iterable[str]):
        self.texts = sorted({normalize(reference) for reference in references} - {""})
        self.words = [frozenset(text.split()) for text in self.texts]

    def closest(self, prompt: str) -> Overlap:
        """The strongest overlap of `prompt` with any reference."""
        text = normalize(prompt)
        words = frozenset(text.split())
        best_jaccard = best_ratio = 0.0
        for reference, reference_words in zip(self.texts, self.words, strict=True):
            if reference == text:
                return Overlap(True, 1.0, 1.0)
            jaccard, ratio = pair_scores(text, words, reference, reference_words)
            best_jaccard = max(best_jaccard, jaccard)
            best_ratio = max(best_ratio, ratio)
        return Overlap(False, best_jaccard, best_ratio)


def drop_near_duplicates(prompts: Sequence[str]) -> list[int]:
    """Indices to keep when later prompts that are near-duplicates of an earlier kept one are dropped."""
    kept: list[int] = []
    index = OverlapIndex([])
    for number, prompt in enumerate(prompts):
        if not index.closest(prompt).flagged(DUPLICATE_JACCARD_LIMIT, DUPLICATE_RATIO_LIMIT):
            kept.append(number)
            index = OverlapIndex([prompts[n] for n in kept])
    return kept


def duplicate_clusters(
    texts: Sequence[str], jaccard_limit: float = DUPLICATE_JACCARD_LIMIT, ratio_limit: float = DUPLICATE_RATIO_LIMIT
) -> list[list[int]]:
    """Groups of indices of `texts`, in index order, joined by near-duplicate links (equal after normalization, or at
    the limits), so a link chain puts its two ends in one group."""
    normalized = [normalize(text) for text in texts]
    words = [frozenset(text.split()) for text in normalized]
    parent = list(range(len(texts)))

    def root(number: int) -> int:
        while parent[number] != number:
            parent[number] = parent[parent[number]]
            number = parent[number]
        return number

    for number in range(len(texts)):
        for earlier in range(number):
            jaccard, ratio = pair_scores(normalized[number], words[number], normalized[earlier], words[earlier])
            if normalized[number] == normalized[earlier] or jaccard >= jaccard_limit or ratio >= ratio_limit:
                parent[root(number)] = root(earlier)
    groups: dict[int, list[int]] = {}
    for number in range(len(texts)):
        groups.setdefault(root(number), []).append(number)
    return sorted(groups.values())


def summarize_overlap(
    prompts: Sequence[str],
    references: Iterable[str],
    jaccard_limit: float = JACCARD_LIMIT,
    ratio_limit: float = RATIO_LIMIT,
) -> dict:
    """How close `prompts` come to `references`: counts of flagged and exactly equal prompts and the closest scores."""
    index = OverlapIndex(references)
    overlaps = [index.closest(prompt) for prompt in prompts]
    return {
        "prompts": len(overlaps),
        "flagged": sum(overlap.flagged(jaccard_limit, ratio_limit) for overlap in overlaps),
        "exact": sum(overlap.exact for overlap in overlaps),
        "max_jaccard": max((overlap.jaccard for overlap in overlaps), default=0.0),
        "max_ratio": max((overlap.ratio for overlap in overlaps), default=0.0),
    }


def summarize_mutual_overlap(prompts: Sequence[str]) -> dict:
    """How close the distinct normalized `prompts` come to each other, by the in-pool limits; `repeated` counts the
    prompts equal after normalization to an earlier one."""
    distinct = sorted({normalize(prompt) for prompt in prompts} - {""})
    overlaps = [OverlapIndex([*distinct[:n], *distinct[n + 1 :]]).closest(prompt) for n, prompt in enumerate(distinct)]
    return {
        "prompts": len(prompts),
        "repeated": len(prompts) - len(distinct),
        "flagged": sum(overlap.flagged(DUPLICATE_JACCARD_LIMIT, DUPLICATE_RATIO_LIMIT) for overlap in overlaps),
        "max_jaccard": max((overlap.jaccard for overlap in overlaps), default=0.0),
        "max_ratio": max((overlap.ratio for overlap in overlaps), default=0.0),
    }


def natural_function_names() -> list[str]:
    """The function paths and APIs of the natural eval slice, as dotted names."""
    return sorted(
        {path for change in CHANGES.values() for path in function_paths(change)}
        | {change.api for change in CHANGES.values() if "." in change.api}
    )


def names_any(text: str, names: Iterable[str]) -> bool:
    """Whether `text` holds one of the dotted `names` as a whole name."""
    return any(re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", text) for name in names)
