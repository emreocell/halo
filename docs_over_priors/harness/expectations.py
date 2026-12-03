"""Hidden tests as data: call arguments, expected values and how outputs are compared.

A suite is stored as `{"compare": "exact", "cases": [{"args": ..., "expected": ...}]}`
with every value in the `wire` encoding, so it survives a JSONL round trip with
tuples and non-string keys intact. A suite whose answers define a function other
than `solve` also stores its name under `entry_point`. Only the parent process
ever holds it. A suite whose answers need an optional module (numpy) lists it under `imports`.
"""

import keyword
import math
from dataclasses import dataclass

from docs_over_priors.harness import wire
from docs_over_priors.harness.screening import OPT_IN_IMPORTS

EXACT = "exact"
COMPARE_MODES = (EXACT,)
DEFAULT_ENTRY_POINT = "solve"
FLOAT_REL_TOLERANCE = 1e-9
FLOAT_ABS_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Case:
    args: tuple
    expected: object


@dataclass(frozen=True)
class Suite:
    """`entry_point` names the function of the answer that every case calls; `imports` the opt-in modules it may use."""

    cases: tuple[Case, ...]
    compare: str = EXACT
    entry_point: str = DEFAULT_ENTRY_POINT
    imports: tuple[str, ...] = ()


def suite_to_data(suite: Suite) -> dict:
    data = {
        "compare": suite.compare,
        "cases": [
            {"args": wire.encode(list(case.args)), "expected": wire.encode(case.expected)} for case in suite.cases
        ],
    }
    # Left out for `solve`, so suites stored before entry points existed stay byte-identical.
    if suite.entry_point != DEFAULT_ENTRY_POINT:
        data["entry_point"] = suite.entry_point
    if suite.imports:
        data["imports"] = list(suite.imports)
    return data


def suite_from_data(data: dict) -> Suite:
    """Decode a stored suite; raises ValueError when it is malformed or empty."""
    if data.get("compare") not in COMPARE_MODES:
        raise ValueError(f"unknown compare mode {data.get('compare')!r}")
    entry_point = data.get("entry_point", DEFAULT_ENTRY_POINT)
    if type(entry_point) is not str or not entry_point.isidentifier() or keyword.iskeyword(entry_point):
        raise ValueError(f"entry point {entry_point!r} is not a function name")
    imports = data.get("imports", [])
    if type(imports) is not list or not all(type(name) is str and name in OPT_IN_IMPORTS for name in imports):
        raise ValueError(f"imports {imports!r} are not opt-in modules")
    cases = []
    for entry in data["cases"]:
        args = wire.decode(entry["args"])
        if type(args) is not list:
            raise ValueError("case arguments must be a list")
        cases.append(Case(tuple(args), wire.decode(entry["expected"])))
    if not cases:
        raise ValueError("a suite needs at least one case")
    return Suite(tuple(cases), data["compare"], entry_point, tuple(imports))


def matches(actual: object, expected: object) -> bool:
    """Structural equality with exact builtin types; floats compare within a small tolerance.

    Raises RecursionError on pathologically nested values; callers treat that as a mismatch.
    """
    kind = type(expected)
    if type(actual) is not kind:
        return False
    if kind is float:
        # isclose(nan, nan) is False, which would fail a correct answer whose expected value is nan.
        if math.isnan(expected):
            return math.isnan(actual)
        return math.isclose(actual, expected, rel_tol=FLOAT_REL_TOLERANCE, abs_tol=FLOAT_ABS_TOLERANCE)
    if kind in (list, tuple):
        return len(actual) == len(expected) and all(matches(a, e) for a, e in zip(actual, expected, strict=True))
    if kind is dict:
        typed = {_typed_key(key): value for key, value in actual.items()}
        wanted = {_typed_key(key): value for key, value in expected.items()}
        return len(actual) == len(expected) and all(
            key in typed and matches(typed[key], value) for key, value in wanted.items()
        )
    return actual == expected


def _typed_key(key: object) -> tuple:
    """The key with its type tagged at every level, so 1, 1.0 and True stay different keys, inside tuples too."""
    if type(key) is tuple:
        return (tuple, tuple(_typed_key(item) for item in key))
    return (type(key), key)
