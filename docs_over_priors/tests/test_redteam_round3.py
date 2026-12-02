"""Format-string field traversal, oversized integers on the wire, and the wider degenerate battery."""

import pytest

from docs_over_priors.build.degenerate import find_trivial_passer
from docs_over_priors.harness import wire
from docs_over_priors.harness.expectations import Case, Suite
from docs_over_priors.harness.sandbox import RAN, SandboxLimits, run_in_sandbox
from docs_over_priors.harness.screening import find_violations

FAST = SandboxLimits(timeout_seconds=10.0)


@pytest.mark.parametrize(
    "source",
    [
        'import statistics\ndef solve(x):\n    return "{0.fmean.__globals__}".format(statistics)',
        'def solve(x):\n    return "{0.__class__}".format(x)',
        'def solve(x):\n    return "{0._private}".format(x)',
        'def solve(x):\n    return "{0.a._b}".format(x)',
        'def solve(x):\n    return "{0[__x__]}".format(x)',
        'def solve(x):\n    return "{0[__class__]}".format(x)',
        'def solve(x):\n    return "{__x__}".format(__x__=x)',
        'def solve(x):\n    return "{0.sys}".format(x)',
        'def solve(x):\n    return "{a.__class__}".format_map({"a": x})',
        'def solve(x):\n    return str.format("{0.__globals__}", x)',
        'def solve(x):\n    return "{:{w.__class__}}".format(x, w=x)',
        'def solve(x):\n    fmt = "{0.__globals__}"\n    return fmt.format(x)',
    ],
)
def test_format_fields_that_walk_attributes_are_refused(source):
    assert find_violations(source)


@pytest.mark.parametrize(
    "source",
    [
        'def solve(x):\n    return "{}".format(x)',
        'def solve(x):\n    return "{0}-{1}".format(x, x)',
        'def solve(x):\n    return "{name}".format(name=x)',
        'def solve(x):\n    return "{0[1]}".format(x)',
        'def solve(x):\n    return "{0[key]}".format(x)',
        'def solve(d):\n    return "{0.year}-{0.month:02d}".format(d)',
        'def solve(z):\n    return "{0.real}".format(z)',
        'def solve(x):\n    return "{0.a.b[1].c}".format(x)',
        'def solve(f):\n    return "{0.__name__}".format(f)',
        'def solve(x):\n    return "{:>{width}}".format(x, width=4)',
        'def solve(x):\n    return "{x}".format_map({"x": 1})',
        'def solve(x):\n    return "{0.5}"',
    ],
)
def test_plain_format_fields_and_unformatted_strings_pass(source):
    assert find_violations(source) == []


def test_unbalanced_braces_in_a_format_string_do_not_crash_the_screen():
    assert find_violations('def solve(x):\n    return "}{".format(x)') == []


def test_deeply_nested_format_specs_are_refused_not_walked():
    nested = "{0:" * 3000 + "0.__globals__" + "}" * 3000
    assert find_violations('def solve(x):\n    return "' + nested + '".format(x)')


def test_f_string_attribute_access_is_already_an_ast_node():
    assert find_violations("def solve(x):\n    return f'{x.__class__}'")
    assert find_violations("def solve(x):\n    return f'{x:{x.__globals__}}'")


def test_wire_rejects_an_integer_the_json_text_limit_would_refuse():
    with pytest.raises(ValueError, match="too large"):
        wire.encode(10**500000)
    with pytest.raises(ValueError, match="too large"):
        wire.encode([1, {"dict": 2}, (3, 10**500000)])


def test_wire_keeps_large_integers_that_round_trip():
    for value in (0, -1, 2**64, 10**2000, -(10**4000), True):
        assert wire.decode(wire.encode(value)) == value


def test_a_huge_integer_result_is_a_per_call_error_not_a_crash():
    source = "def solve(big):\n    return 10**500000 if big else 7\n"
    result = run_in_sandbox(source, "", [[True], [False]], FAST)
    assert result.status == RAN, result
    huge, fine = result.outcomes
    assert not huge.ok
    assert "too large" in huge.error
    assert fine.ok and fine.value == 7


def suite_of(rows: list[tuple[tuple, object]]) -> Suite:
    return Suite(tuple(Case(args, expected) for args, expected in rows))


UNSORTED = [[3, 1, 2], [9, 8, 7, 1], [5, 4], [2, 2, 1, 0], [6, 1, 5, 2, 4], [0, 9]]


@pytest.mark.parametrize(
    ("expected_label", "rows"),
    [
        ("return argument 2", [((9, [index, 3], 9), [index, 3]) for index in range(6)]),
        ("return argument 3", [((9, 9, index, 8), index) for index in range(6)]),
        ("return sorted(the first argument)", [((items, 99), sorted(items)) for items in UNSORTED]),
        ("return reversed(the first argument)", [((items, 99), items[::-1]) for items in UNSORTED]),
        ("return len(argument 2)", [((99, items, 5), len(items)) for items in UNSORTED]),
        ("return list(the first argument)", [((tuple(items), 99), list(items)) for items in UNSORTED]),
        ("return tuple(argument 2)", [((99, items), tuple(items)) for items in UNSORTED]),
    ],
)
def test_battery_catches_a_middle_argument_and_identity_like_transforms(expected_label, rows):
    assert find_trivial_passer(suite_of(rows)) == expected_label


def test_battery_still_passes_a_real_task_whose_answer_depends_on_the_arguments():
    rows = [((items, 3), sum(items) * 3) for items in UNSORTED]
    assert find_trivial_passer(suite_of(rows)) == ""
