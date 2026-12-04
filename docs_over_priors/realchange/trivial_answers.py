"""The degenerate-answer battery (`build.degenerate.BATTERY_SOURCE`) on real-change items, in verify-kit containers.

An item with stored cases runs it as the container driver's `solve`, judged on the host. An item with assert tests runs
`battery_tests` after its reference: each battery candidate, and each literal the asserts expect, stands in for the
entry point, and the run fails with the labels of the candidates that pass every assert (`MARKER`).
"""

import ast

from docs_over_priors.build.degenerate import BATTERY_SOURCE, NO_SHIM, trivial_passers
from docs_over_priors.harness import wire
from docs_over_priors.harness.expectations import Suite
from docs_over_priors.harness.sandbox import DEFAULT_LIMITS, RAN, decode_outcome
from docs_over_priors.harness.screening import ALLOWED_IMPORTS
from docs_over_priors.realchange.strict_gate import VERDICT_MESSAGE_LIMIT, top_level_statements

MARKER = "dop-trivial="
SEPARATOR = " | "
CUT = " (cut)"
BATTERY_ENTRY_POINT = "solve"
TRIVIAL_ANSWER_PASSES = "trivial_answer_passes"
BATTERY_UNAVAILABLE = "battery_unavailable"
# Run after the reference, in its namespace. The probe calls every top-level statement with a recorder in place of the
# entry point, collecting the labels the battery answers for the calls the tests make; then each candidate runs the
# whole tests in a fresh copy of the reference's namespace. When a transform raises what the battery does not catch (a
# DataFrame's `KeyError`), the call keeps the constants and argument echoes, found by calling it on placeholders.
# Valid on Python 3.6.
BATTERY_TESTS = """\
__dop_battery = {{}}
exec({battery!r}, __dop_battery)
__dop_base = {{__dop_k: __dop_v for __dop_k, __dop_v in globals().items() if not __dop_k.startswith("__dop")}}
__dop_constants = [{constants}]
__dop_labels = dict.fromkeys(__dop_label for __dop_label, _ in __dop_constants)


def __dop_answers(args, kwargs):
    values = (*args, *kwargs.values())
    try:
        return __dop_battery[{battery_entry_point!r}](*values)
    except Exception:
        placeholders = [object() for _ in values]
        positions = {{id(placeholder): index for index, placeholder in enumerate(placeholders)}}
        answers = __dop_battery[{battery_entry_point!r}](*placeholders)
        return {{
            label: values[positions[id(answer)]] if id(answer) in positions else answer
            for label, answer in answers.items()
        }}


def __dop_probe(*args, **kwargs):
    for __dop_label in __dop_answers(args, kwargs):
        __dop_labels.setdefault(__dop_label, None)


def __dop_candidate(label):
    constants = dict(__dop_constants)
    if label in constants:
        return lambda *args, **kwargs: constants[label]
    return lambda *args, **kwargs: __dop_answers(args, kwargs)[label]


__dop_namespace = dict(__dop_base)
__dop_namespace[{entry_point!r}] = __dop_probe
for __dop_source in {statements!r}:
    try:
        exec(compile(__dop_source, "<probe>", "exec"), __dop_namespace)
    except Exception:
        pass
__dop_tests = compile({tests!r}, "<tests>", "exec")
__dop_passers = []
for __dop_label in __dop_labels:
    __dop_namespace = dict(__dop_base)
    __dop_namespace[{entry_point!r}] = __dop_candidate(__dop_label)
    try:
        exec(__dop_tests, __dop_namespace)
    except Exception:
        continue
    __dop_passers.append(__dop_label)
assert not __dop_passers, {marker!r} + {separator!r}.join(__dop_passers)
"""


def _calls_entry(node: ast.expr, entry_point: str) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == entry_point


def _expected_literal(node: ast.Assert, tests: str, entry_point: str) -> str | None:
    """The source of the literal an assert compares the entry point's result with (`f(x) == <literal>` or
    `f(x) is <literal>`, either side), or None for an assert of another form."""
    test = node.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq | ast.Is)):
        return None
    left, right = test.left, test.comparators[0]
    other = right if _calls_entry(left, entry_point) else left if _calls_entry(right, entry_point) else None
    if other is None:
        return None
    try:
        ast.literal_eval(other)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    # Parenthesized, so a literal spanning lines (implicitly joined strings) stands on its own.
    return f"({ast.get_source_segment(tests, other)})"


def expected_literals(tests: str, entry_point: str) -> dict[str, str]:
    """Label (`return <repr>`) -> source of each distinct literal a top-level assert compares the entry point's result
    with; raises SyntaxError when `tests` does not parse."""
    asserts = [node for node in ast.parse(tests).body if isinstance(node, ast.Assert)]
    sources = [_expected_literal(node, tests, entry_point) for node in asserts]
    found = (source for source in sources if source is not None)
    return {f"return {ast.literal_eval(source)!r}".replace(SEPARATOR, " / "): source for source in found}


def constant_expected(tests: str, entry_point: str) -> str:
    """The value every top-level assert expects when all of them compare the entry point's result with equal literals,
    else ''."""
    asserts = [node for node in ast.parse(tests).body if isinstance(node, ast.Assert)]
    sources = [_expected_literal(node, tests, entry_point) for node in asserts]
    if not sources or None in sources:
        return ""
    values = {repr(ast.literal_eval(source)) for source in sources}
    return values.pop() if len(values) == 1 else ""


def battery_tests(tests: str, entry_point: str) -> str:
    """`tests` wrapped to run the battery in place of the entry point (see the module docstring).

    Raises SyntaxError when `tests` does not parse.
    """
    statements = [source for _, _, source in top_level_statements(tests)]
    literals = expected_literals(tests, entry_point)
    constants = "".join(f"({label!r}, {source}), " for label, source in literals.items())
    return BATTERY_TESTS.format(
        battery=BATTERY_SOURCE,
        battery_entry_point=BATTERY_ENTRY_POINT,
        constants=constants,
        entry_point=entry_point,
        statements=statements,
        tests=tests,
        marker=MARKER,
        separator=SEPARATOR,
    )


def parse_passers(verdict: dict) -> list[str] | None:
    """The labels a verify-kit verdict of `battery_tests` reports, [] when it passed, None when it did not run.

    A report cut at verify-kit's message limit keeps its first labels; the last one is marked `CUT`.
    """
    if verdict["passed"]:
        return []
    message = verdict.get("error_message") or ""
    if verdict["infra"] or verdict.get("error_type") != "AssertionError" or not message.startswith(MARKER):
        return None
    labels = message[len(MARKER) :].split(SEPARATOR)
    if len(message) >= VERDICT_MESSAGE_LIMIT:
        labels[-1] += CUT
    return labels


def battery_job(job: str, suite: Suite, interpreters: list[str]) -> dict:
    """A container-driver job that runs the battery on a suite's call arguments."""
    return {
        "job": job,
        "candidate": BATTERY_SOURCE,
        "shim": NO_SHIM,
        "entry_point": BATTERY_ENTRY_POINT,
        "calls": [wire.encode(list(case.args)) for case in suite.cases],
        "interpreters": interpreters,
        "allowed_imports": sorted(ALLOWED_IMPORTS),
        "timeout_seconds": DEFAULT_LIMITS.timeout_seconds,
        "memory_bytes": DEFAULT_LIMITS.memory_bytes,
    }


def judge_battery_run(run: dict | None, suite: Suite) -> list[str] | None:
    """The labels of the battery candidates that pass every case of `suite`, or None when the battery did not run."""
    if run is None or run["status"] != RAN or len(run["outcomes"]) != len(suite.cases):
        return None
    try:
        outcomes = [decode_outcome(entry) for entry in run["outcomes"]]
    except ValueError:
        return None
    if not all(outcome.ok for outcome in outcomes):
        return None
    return trivial_passers(suite, [outcome.value for outcome in outcomes])
