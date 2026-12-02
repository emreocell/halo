"""Seeded input generators shared by the pool's case builders."""

import random
from datetime import date, timedelta

WORDS = (
    "amber", "basin", "cedar", "delta", "ember", "fjord", "grove", "harbor", "island", "jungle",
    "kernel", "lagoon", "meadow", "nectar", "orchid", "pebble", "quartz", "ridge", "summit", "timber",
    "upland", "valley", "willow", "yonder", "zephyr", "anchor", "bridge", "candle", "dagger", "engine",
)  # fmt: skip


def int_list(rng: random.Random, min_len: int, max_len: int, low: int = -20, high: int = 60) -> list[int]:
    return [rng.randint(low, high) for _ in range(rng.randint(min_len, max_len))]


def distinct_ints(rng: random.Random, count: int, low: int = 0, high: int = 80) -> list[int]:
    return rng.sample(range(low, high), count)


def sorted_distinct_ints(rng: random.Random, min_len: int, max_len: int) -> list[int]:
    return sorted(distinct_ints(rng, rng.randint(min_len, max_len)))


def word_list(rng: random.Random, min_len: int, max_len: int) -> list[str]:
    return [rng.choice(WORDS) for _ in range(rng.randint(min_len, max_len))]


def sentence(rng: random.Random, min_words: int, max_words: int) -> str:
    return " ".join(word_list(rng, min_words, max_words))


def mixed_text(rng: random.Random) -> str:
    """Words and numbers with at least two capitalized words and two digit groups."""
    tokens = [word.capitalize() if rng.random() < 0.4 else word for word in word_list(rng, 6, 10)]
    tokens[0] = tokens[0].capitalize()
    tokens[1] = tokens[1].capitalize()
    tokens.insert(2, str(rng.randint(10, 999)))
    tokens.insert(5, str(rng.randint(1, 99)))
    return " ".join(tokens)


def iso_date(rng: random.Random) -> str:
    return (date(2000, 1, 1) + timedelta(days=rng.randint(0, 9000))).isoformat()
