import json
import math

import pytest

from docs_over_priors.harness import wire
from docs_over_priors.harness.expectations import Case, Suite, matches, suite_from_data, suite_to_data

ROUND_TRIP_VALUES = [
    None,
    True,
    0,
    -7,
    2.5,
    "text",
    [],
    [1, [2, "x"]],
    (),
    (1, (2, 3), [4]),
    {"items": [1, 2], "count": 2},
    {1: "a", (2, 3): [4], None: False},
    [("b", 4), ("a", 2)],
]


@pytest.mark.parametrize("value", ROUND_TRIP_VALUES, ids=repr)
def test_plain_values_survive_a_json_round_trip_with_their_exact_types(value):
    decoded = wire.decode(json.loads(json.dumps(wire.encode(value))))
    assert matches(decoded, value)
    assert repr(decoded) == repr(value)


@pytest.mark.parametrize("value", [{1, 2}, frozenset(), b"x", 1j, object(), iter([]), type("Sub", (str,), {})("x")])
def test_anything_else_does_not_encode(value):
    with pytest.raises(TypeError):
        wire.encode(value)


@pytest.mark.parametrize(
    "data",
    [
        {"tuple": [1], "extra": 1},
        {"set": [1]},
        {"tuple": "not a list"},
        {"dict": [[1]]},
        {"dict": [[[1], 2]]},
        {"dict": [[1, "a"], [1, "b"]]},
    ],
)
def test_malformed_wire_values_are_refused(data):
    with pytest.raises(ValueError):
        wire.decode(data)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ({(True,): "x"}, {(1,): "x"}),
        ({(1.0,): "x"}, {(1,): "x"}),
        ({(1, (True, "a")): 0}, {(1, (1, "a")): 0}),
    ],
)
def test_dict_keys_keep_their_types_inside_tuples(actual, expected):
    assert not matches(actual, expected)
    assert not matches(expected, actual)


def test_equal_tuple_keys_still_match():
    assert matches({(1, (True, "a")): [1.0], None: 2}, {(1, (True, "a")): [1.0], None: 2})


def test_matching_is_strict_about_types_and_tolerant_about_float_rounding():
    assert matches(0.1 + 0.2, 0.3)
    assert not matches(1, 1.0)
    assert not matches(True, 1)
    assert not matches([1, 2], (1, 2))
    assert not matches({1: "a"}, {True: "a"})
    assert not matches({"a": 1}, {"a": 1, "b": 2})
    assert matches({"a": [1.0, (2,)]}, {"a": [1.0, (2,)]})
    assert not matches(math.nan, 1.0)


def test_nan_matches_only_an_expected_nan():
    assert matches(math.nan, math.nan)
    assert matches([1.0, math.nan], [1.0, math.nan])
    assert not matches(1.0, math.nan)
    assert not matches(math.inf, math.nan)


def test_suites_round_trip_through_json():
    suite = Suite((Case((1, [2]), (3, {"k": None})), Case(("x",), [])))
    stored = json.loads(json.dumps(suite_to_data(suite)))
    assert suite_from_data(stored) == suite


@pytest.mark.parametrize("data", [{"compare": "fuzzy", "cases": []}, {"compare": "exact", "cases": []}])
def test_invalid_suites_are_refused(data):
    with pytest.raises(ValueError):
        suite_from_data(data)
