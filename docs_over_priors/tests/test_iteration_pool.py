"""Contracts and edge cases for the iterator and collection pool."""

import copy
import inspect
import json
import random

import pytest

from docs_over_priors.harness.expectations import matches
from docs_over_priors.harness.screening import ALLOWED_IMPORTS, find_violations
from docs_over_priors.harness.wire import decode, encode
from docs_over_priors.pool import POOL, POOL_BY_NAME
from docs_over_priors.pool.iteration_ops import ITERATION_FUNCTIONS


@pytest.mark.parametrize(
    ("name", "args", "expected"),
    [
        ("accumulate_by", ([2, -3, 4],), [2, -1, 3]),
        ("accumulate_by", ([2, -3, 4], "multiply"), [2, -6, -24]),
        ("accumulate_by", ([2, -3, 4], "subtract"), [2, 5, 1]),
        ("accumulate_by", ([], "multiply"), []),
        ("accumulate_by", ([7],), [7]),
        ("chain_flatten", ([[], [2, 1], [], [2]],), [2, 1, 2]),
        ("chain_flatten", ([],), []),
        ("compress_mask", ([8, 0, 3, 4], [False, True, True]), [0, 3]),
        ("compress_mask", ([8], [True, False, True]), [8]),
        ("compress_mask", ([8], []), []),
        ("drop_below", ([-1, 1, 2, -3, 4], 2), [2, -3, 4]),
        ("drop_below", ([-1, 0], 2), []),
        ("drop_below", ([], 2), []),
        ("take_below", ([-1, 1, 2, -3, 4], 2), [-1, 1]),
        ("take_below", ([2, 0], 2), []),
        ("take_below", ([-1, 0], 2), [-1, 0]),
        ("take_below", ([], 2), []),
        ("reject_remainder", ([-4, -3, -2, -1, 0, 1, 2], 3), [-4, -2, -1, 1, 2]),
        ("reject_remainder", ([-4, -3, -2, -1, 0, 1, 2], 3, 1), [-4, -3, -1, 0, 2]),
        ("reject_remainder", ([], 3), []),
        ("group_remainders", ([1, 3, 2, 4, -1], 2), [(1, [1, 3]), (0, [2, 4]), (1, [-1])]),
        ("group_remainders", ([], 2), []),
        ("slice_prefix", ([3, 1, 4], 2), [3, 1]),
        ("slice_prefix", ([3, 1, 4], 8), [3, 1, 4]),
        ("slice_prefix", ([3, 1, 4], 0), []),
        ("slice_prefix", ([], 8), []),
        ("stride_from", ([8, 7, 6, 5, 4], 1), [7, 6, 5, 4]),
        ("stride_from", ([8, 7, 6, 5, 4], 1, 2), [7, 5]),
        ("stride_from", ([8, 7], 2), []),
        ("stride_from", ([], 0), []),
        ("adjacent_differences", ([3, 1, 1, 6],), [-2, 0, 5]),
        ("adjacent_differences", ([],), []),
        ("adjacent_differences", ([3],), []),
        ("sliding_windows", ([3, 1, 4, 2], 3), [(3, 1, 4), (1, 4, 2)]),
        ("sliding_windows", ([3, 1], 1), [(3,), (1,)]),
        ("sliding_windows", ([3, 1], 3), []),
        ("sliding_windows", ([], 1), []),
        ("padded_rows", ([1, 2], [], [3]), [(1, None, 3), (2, None, None)]),
        ("padded_rows", ([1], [], [3, 4], 0), [(1, 0, 3), (0, 0, 4)]),
        ("padded_rows", ([], [], []), []),
        ("product_repeat", ([2, 1], 2), [(2, 2), (2, 1), (1, 2), (1, 1)]),
        ("product_repeat", ([2, 2], 1), [(2,), (2,)]),
        ("product_repeat", ([], 0), [()]),
        ("product_repeat", ([], 2), []),
        ("combinations_repeated", ([2, 1], 2), [(2, 2), (2, 1), (1, 1)]),
        ("combinations_repeated", ([2, 2], 2), [(2, 2), (2, 2), (2, 2)]),
        ("combinations_repeated", ([], 0), [()]),
        ("combinations_repeated", ([], 2), []),
        ("cycle_slice", ([4, 1, 2], 4, 5), [1, 2, 4, 1, 2]),
        ("cycle_slice", ([4, 1, 2], 0, 0), []),
        ("cycle_slice", ([], 5, 8), []),
        ("reduce_by", ([3, -1, 2],), 4),
        ("reduce_by", ([3, -1, 2], "subtract"), -4),
        ("reduce_by", ([],), 0),
        ("counter_sum", (["b", "a", "b"], ["a", "c"]), [("b", 2), ("a", 2), ("c", 1)]),
        ("counter_sum", ([], []), []),
        ("counter_difference", (["b", "a", "b", "c"], ["b", "c", "d"]), [("b", 1), ("a", 1)]),
        ("counter_difference", (["a"], ["a", "a"]), []),
        ("counter_difference", ([], ["a"]), []),
        ("counter_intersection", (["b", "a", "b"], ["a", "b", "b", "c"]), [("b", 2), ("a", 1)]),
        ("counter_intersection", (["a"], ["b"]), []),
        ("counter_intersection", ([], ["b"]), []),
        ("counter_union", (["b", "a", "b"], ["a", "a", "a", "c"]), [("b", 2), ("a", 3), ("c", 1)]),
        ("counter_union", ([], ["b", "a", "b"]), [("b", 2), ("a", 1)]),
        ("counter_rank", (["b", "a", "b", "a", "c"], 2), [("b", 2), ("a", 2)]),
        ("counter_rank", (["b", "a", "b", "a", "c"], 2, 1), [("b", 2)]),
        ("counter_rank", (["b", "a"], 2), []),
        ("counter_rank", (["b", "a"], 1, 0), []),
        ("counter_rank", ([], 1), []),
        ("rotate_bounded", ([1, 2, 3, 4, 5], 3), [5, 3, 4]),
        ("rotate_bounded", ([1, 2, 3, 4, 5], 3, -1), [4, 5, 3]),
        ("rotate_bounded", ([1, 2, 3, 4, 5], 3, 7), [5, 3, 4]),
        ("rotate_bounded", ([1, 2], 8, -4), [1, 2]),
        ("rotate_bounded", ([1, 2], 0), []),
        ("rotate_bounded", ([], 5), []),
        ("largest_by", ([-4, 4, -4, 2, -2], 4), [-4, 4, -4, 2]),
        ("largest_by", ([-4, 4, -4, 2, -2], 9, "value"), [4, 2, -2, -4, -4]),
        ("largest_by", ([-4, 4], 0), []),
        ("largest_by", ([], 9), []),
        ("smallest_by", ([-4, 4, -4, 2, -2], 4), [2, -2, -4, 4]),
        ("smallest_by", ([-4, 4, -4, 2, -2], 9, "value"), [-4, -4, -2, 2, 4]),
        ("smallest_by", ([-4, 4], 0), []),
        ("smallest_by", ([], 9), []),
        ("insert_record", ([[1, "b"], [1, "a"], [3, "z"]], [1, "new"]),
         [[1, "new"], [1, "b"], [1, "a"], [3, "z"]]),
        ("insert_record", ([[1, "b"], [1, "a"], [3, "z"]], [1, "new"], "right"),
         [[1, "b"], [1, "a"], [1, "new"], [3, "z"]]),
        ("insert_record", ([], [1, "new"]), [[1, "new"]]),
        ("insertion_span", ([1, 2, 2, 2, 4], 2), (1, 4)),
        ("insertion_span", ([1, 2, 2, 2, 4], 3), (4, 4)),
        ("insertion_span", ([1, 2], 0), (0, 0)),
        ("insertion_span", ([1, 2], 3), (2, 2)),
        ("insertion_span", ([], 3), (0, 0)),
    ],
)
def test_iteration_contract(name, args, expected):
    snapshot = copy.deepcopy(args)
    actual = POOL_BY_NAME[name].load()(*args)
    assert matches(actual, expected)
    assert args == snapshot


@pytest.mark.parametrize("function", ITERATION_FUNCTIONS, ids=lambda function: function.name)
def test_iteration_metadata_and_cases(function):
    assert POOL_BY_NAME[function.name] is function
    assert sum(item.name == function.name for item in POOL) == 1
    assert len(function.aliases) >= 3
    assert function.library in ALLOWED_IMPORTS
    assert not find_violations(function.source)
    original = function.load()
    signature = inspect.signature(original)
    assert tuple(signature.parameters) == tuple(param.name for param in function.params)
    for param in function.default_params:
        assert signature.parameters[param.name].default == param.default
    seen_args, seen_results = set(), set()
    for seed in range(80):
        args = function.case(random.Random(seed))
        assert args == function.case(random.Random(seed))
        assert len(args) == len(function.required_params)
        snapshot = copy.deepcopy(args)
        result = original(*args)
        assert args == snapshot
        assert matches(decode(json.loads(json.dumps(encode(result)))), result)
        assert matches(original(*copy.deepcopy(args)), result)
        seen_args.add(repr(args))
        seen_results.add(repr(result))
        for param in function.default_params:
            flipped = original(*args, **{param.name: param.flipped_default})
            assert matches(decode(json.loads(json.dumps(encode(flipped)))), flipped)
    assert len(seen_args) >= 20
    assert len(seen_results) >= 10


@pytest.mark.parametrize("name", ["accumulate_by", "reduce_by"])
def test_unknown_operation_is_refused(name):
    with pytest.raises(ValueError, match="operation must be"):
        POOL_BY_NAME[name].load()([1, 2], "unknown")


@pytest.mark.parametrize("name", ["largest_by", "smallest_by"])
def test_unknown_ranking_key_is_refused(name):
    with pytest.raises(ValueError, match="key must be"):
        POOL_BY_NAME[name].load()([1, 2], 1, "unknown")


def test_unknown_insertion_side_is_refused():
    with pytest.raises(ValueError, match="side must be"):
        POOL_BY_NAME["insert_record"].load()([], [1, "new"], "unknown")


def test_window_width_must_be_positive():
    with pytest.raises(ValueError, match="width must be positive"):
        POOL_BY_NAME["sliding_windows"].load()([1, 2], 0)
