import pytest

from docs_over_priors.build.splits import (
    FAMILY_ORDER,
    SEED_RANGES,
    SEEDS_PER_FAMILY,
    SEEDS_PER_RUN,
    attempt_seed,
    split_functions,
    split_pairs,
)
from docs_over_priors.catalog import FAMILIES
from docs_over_priors.pool import POOL


def test_train_and_eval_pairs_are_disjoint_and_cover_every_eligible_pair():
    train, evaluation = split_pairs("train"), split_pairs("eval")
    every_pair = {
        (family, function.name) for family in FAMILIES for function in POOL if FAMILIES[family].is_eligible(function)
    }
    assert not train & evaluation
    assert train | evaluation == every_pair


@pytest.mark.parametrize("family", [name for name in FAMILY_ORDER if FAMILIES[name].seen_in_training])
def test_each_seen_family_has_functions_in_both_splits(family):
    assert split_functions(family, "train")
    assert split_functions(family, "eval")
    assert len(split_functions(family, "train")) > len(split_functions(family, "eval"))


@pytest.mark.parametrize("family", [name for name in FAMILY_ORDER if not FAMILIES[name].seen_in_training])
def test_each_held_out_family_is_eval_only(family):
    assert split_functions(family, "train") == ()
    assert split_functions(family, "eval")


def test_every_split_offers_a_library_step():
    for split in ("train", "eval"):
        assert any(
            FAMILIES[family].changes_behaviour for family, _ in split_pairs(split)
        ), f"{split} has no behaviour-changing pair for the library step"


def test_split_assignment_is_stable():
    assert [function.name for function in split_functions("default_flip", "eval")] == [
        function.name for function in split_functions("default_flip", "eval")
    ]


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        split_functions("rename", "validation")


def test_seed_ranges_do_not_overlap():
    train, evaluation = SEED_RANGES["train"], SEED_RANGES["eval"]
    assert train.stop <= evaluation.start


def test_attempt_seeds_stay_in_their_split_and_never_collide():
    seen: dict[int, tuple] = {}
    for split in SEED_RANGES:
        for run_seed in (0, 1, 7):
            for family_index in range(len(FAMILY_ORDER)):
                for attempt in (0, 1, SEEDS_PER_FAMILY - 1):
                    seed = attempt_seed(split, run_seed, family_index, attempt)
                    assert seed in SEED_RANGES[split]
                    key = (split, run_seed, family_index, attempt)
                    assert seen.setdefault(seed, key) == key


def test_consecutive_run_seeds_use_separate_blocks():
    last_of_run_zero = attempt_seed("train", 0, len(FAMILY_ORDER) - 1, SEEDS_PER_FAMILY - 1)
    first_of_run_one = attempt_seed("train", 1, 0, 0)
    assert last_of_run_zero < first_of_run_one
    assert first_of_run_one - attempt_seed("train", 0, 0, 0) == SEEDS_PER_RUN


@pytest.mark.parametrize(
    ("split", "run_seed", "attempt"),
    [("train", -1, 0), ("train", 0, SEEDS_PER_FAMILY), ("train", 10**9, 0), ("eval", 10**9, 0)],
)
def test_out_of_block_seeds_are_refused(split, run_seed, attempt):
    with pytest.raises(ValueError):
        attempt_seed(split, run_seed, 0, attempt)
