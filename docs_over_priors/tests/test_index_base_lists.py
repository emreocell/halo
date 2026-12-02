"""`index_base` rules whose result is not a position must leave the result untouched."""

import random

import pytest

from docs_over_priors.build.conflict_filter import ACCEPTED, check_conflict
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.catalog.index_base import INDEX_BASE
from docs_over_priors.pool import POOL_BY_NAME


def mutated_behaviour(name: str):
    function = POOL_BY_NAME[name]
    mutation = INDEX_BASE.mutate(function, random.Random(0))
    namespace: dict = {}
    exec(compile(function.source, "<pool>", "exec"), namespace)
    return mutation.behaviour(namespace[name])


def test_islice_takes_one_based_positions_and_returns_the_list():
    islice = mutated_behaviour("islice")
    assert islice(["a", "b", "c", "d"], 2, 4) == ["b", "c"]
    assert islice([10, 20, 30], 1, 3) == [10, 20]


def test_nth_returns_a_non_numeric_element():
    assert mutated_behaviour("nth")(["a", "b", "c"], 2) == "b"


def test_a_rule_with_a_result_offset_still_shifts_it():
    assert mutated_behaviour("bisect_right")([1, 3, 5], 3) == 3
    assert mutated_behaviour("positions")([4, 7, 4], 4) == [1, 3]


def test_generate_item_succeeds_for_a_windowing_function():
    item = generate_item(FAMILIES["rename"], POOL_BY_NAME["batched"], 1)
    assert item.mutated.tests


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_islice_index_base_items_are_conflict_sensitive(seed):
    item = generate_item(FAMILIES["index_base"], POOL_BY_NAME["islice"], seed)
    verdict = check_conflict(item)
    assert verdict.accepted, verdict
    assert verdict.reason == ACCEPTED
