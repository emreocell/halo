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
        assert any(FAMILIES[family].changes_behaviour for family, _ in split_pairs(split)), (
            f"{split} has no behaviour-changing pair for the library step"
        )


SPLIT_SIZES = {
    "rename": (69, 22),
    "arg_order": (39, 12),
    "default_flip": (34, 11),
    "return_shape": (15, 4),
    "index_base": (6, 2),
    "semantic_tweak": (0, 10),
    "new_required_arg": (0, 19),
    "deprecate_replace": (0, 81),
}
EVAL_FUNCTIONS = {
    "rename": (
        *("batched", "camel_to_snake", "close_values", "compress_mask", "counter_intersection", "days_between"),
        *("exp2", "fmod", "group_remainders", "insort", "last_day_of_month", "log", "matching_lines", "most_common"),
        *("numbers_after", "positions", "reduce_by", "remainder", "shorten", "squeeze_repeats", "sumprod"),
        "weekday_name",
    ),
    "arg_order": (
        *("bisect_left", "combinations_repeated", "counter_intersection", "days_between", "fullmatch_groups"),
        *("insort", "ldexp", "matching_lines", "numbers_after", "remainder", "snap", "substitute"),
    ),
    "default_flip": (
        *("camel_to_snake", "coprime_count", "exp2", "hypot", "lcm", "mask_matches", "perm", "reduce_by"),
        *("search_groups", "squeeze_repeats", "wrap"),
    ),
    "return_shape": ("findall", "nsmallest", "product", "split"),
    "index_base": ("fibonacci", "positions"),
    "semantic_tweak": (
        *("batched", "fmod", "islice", "median_low", "mode", "nlargest", "pairwise", "rotate", "shorten"),
        "unique_ordered",
    ),
}
TRAIN_FUNCTIONS = {
    "index_base": ("argmax", "bisect_left", "bisect_right", "islice", "last_day_of_month", "nth"),
    "return_shape": (
        *("accumulate", "batched", "combinations", "islice", "most_common", "nlargest", "pairwise", "permutations"),
        *("positions", "quantiles", "rotate", "run_lengths", "unique_ordered", "wrap", "zip_longest"),
    ),
}
IN_PLACE_FUNCTIONS = {
    ("arg_order", "train"): (
        *("bisect_right", "comb", "copysign", "findall", "fmod", "indent"),
        *("nlargest", "nsmallest", "shorten", "split", "sub"),
    ),
    ("arg_order", "eval"): ("bisect_left", "remainder"),
    ("default_flip", "train"): ("bisect_left", "prod", "shorten", "split", "sub"),
    ("default_flip", "eval"): ("perm", "wrap"),
    ("index_base", "train"): ("bisect_left", "bisect_right"),
    ("index_base", "eval"): (),
    ("return_shape", "eval"): ("findall", "nsmallest", "split"),
    ("semantic_tweak", "eval"): ("fmod", "median_low", "mode", "nlargest", "shorten"),
}


def names(family: str, split: str, presentation: str = "module") -> tuple[str, ...]:
    return tuple(function.name for function in split_functions(family, split, presentation))


def test_split_sizes_are_pinned():
    assert {
        family: (len(split_functions(family, "train")), len(split_functions(family, "eval"))) for family in FAMILIES
    } == SPLIT_SIZES


@pytest.mark.parametrize("family", EVAL_FUNCTIONS)
def test_eval_functions_are_pinned_in_order(family):
    assert names(family, "eval") == EVAL_FUNCTIONS[family]


@pytest.mark.parametrize("family", TRAIN_FUNCTIONS)
def test_train_functions_are_pinned_in_order(family):
    assert names(family, "train") == TRAIN_FUNCTIONS[family]


@pytest.mark.parametrize(("family", "split"), IN_PLACE_FUNCTIONS)
def test_in_place_functions_are_pinned_in_order(family, split):
    assert names(family, split, "in_place") == IN_PLACE_FUNCTIONS[family, split]


def test_every_fourth_eligible_function_is_held_out_for_eval():
    for family in ("index_base", "return_shape"):
        eligible = sorted(function.name for function in POOL if FAMILIES[family].is_eligible(function))
        assert names(family, "eval") == tuple(eligible[3::4])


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
