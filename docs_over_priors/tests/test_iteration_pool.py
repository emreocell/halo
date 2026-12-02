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
        ("sliding_windows", ([3, 1, 4, 2], 3), [(3, 1, 4), (1, 4, 2)]),
        ("sliding_windows", ([3, 1], 1), [(3,), (1,)]),
        ("sliding_windows", ([3, 1], 3), []),
        ("sliding_windows", ([], 1), []),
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


def test_unknown_operation_is_refused():
    with pytest.raises(ValueError, match="operation must be"):
        POOL_BY_NAME["reduce_by"].load()([1, 2], "unknown")


def test_window_width_must_be_positive():
    with pytest.raises(ValueError, match="width must be positive"):
        POOL_BY_NAME["sliding_windows"].load()([1, 2], 0)
