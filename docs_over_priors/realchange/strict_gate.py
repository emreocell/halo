"""The STRICT verification gate: the reference passes on NEW, fails on OLD, and the OLD failure is tied to the change.

verify-kit's `kept` (passes NEW, fails OLD outside infrastructure) is necessary but not enough: an OLD failure can come
from something else that differs between the runtimes (another new API, a new syntax, a changed repr). A diagnostic run
on OLD executes each assert on its own and reports every failure, and the gate accepts the item only when

- `exception_names_change`: a failure is an exception (not an AssertionError) whose message spells a name the change
  is about: the changed function's or API's last name, or a name the changelog entry marks as code (never a module, an
  exception class or the task's entry point); or
- `assertion_with_changed_call`: every failure is an AssertionError (a different value), and the reference calls or
  reads the changed function or API by its own name;

and no failure is an exception that names none of them. The rule that held is recorded with its evidence.
"""

import ast
import re
from dataclasses import asdict, dataclass

from docs_over_priors.realchange.mined import plain_rst

EXCEPTION_NAMES_CHANGE = "exception_names_change"
ASSERTION_WITH_CHANGED_CALL = "assertion_with_changed_call"
REJECTIONS = (
    "fails_new",
    "passes_old",
    "old_infra",
    "old_syntax_error",
    "diagnostic_unavailable",
    "diagnostic_truncated",
    "old_failure_unrelated",
    "old_failure_not_tied",
)
MARKER = "dop-failing="
ASSERTION = "AssertionError"
SYNTAX_ERRORS = frozenset({"SyntaxError", "IndentationError", "TabError"})
MIN_NAME_CHARS = 3
# Code words of changelog prose that name no API of their own.
COMMON_WORDS = frozenset({"None", "True", "False", "self", "cls", "args", "kwargs", "obj", "value", "object", "str"})
CODE_SPAN = re.compile(r"`([^`]+)`")
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
MAX_FAILURE_CHARS = 60
# Run each top-level test statement on its own (setup statements unguarded), then fail once with every failure, equal
# failures grouped as "<tests> <type>: <message>". `exec` with the tests' own globals keeps definitions visible to later
# statements. Valid on Python 3.6.
DIAGNOSTIC = """\
__dop_failures = []
for __dop_index, __dop_setup, __dop_source in {steps!r}:
    if __dop_setup:
        exec(compile(__dop_source, "<tests>", "exec"), globals())
        continue
    try:
        exec(compile(__dop_source, "<test %d>" % __dop_index, "exec"), globals())
    except Exception as __dop_error:
        __dop_text = " ".join(str(__dop_error)[:{limit}].replace("|", "/").split())
        __dop_key = "%s: %s" % (type(__dop_error).__name__, __dop_text)
        for __dop_group in __dop_failures:
            if __dop_group[1] == __dop_key:
                __dop_group[0].append(str(__dop_index))
                break
        else:
            __dop_failures.append(([str(__dop_index)], __dop_key))
assert not __dop_failures, "{marker}" + " | ".join(",".join(tests) + " " + key for tests, key in __dop_failures)
"""


@dataclass(frozen=True)
class Failure:
    """OLD-side failures of equal type and message: the test numbers (-1 when the reference itself failed to load).

    `error_type` is empty when verify-kit's message limit cut the report before the type.
    """

    tests: tuple[int, ...]
    error_type: str
    message: str


@dataclass(frozen=True)
class GateResult:
    kept: bool
    rule: str
    evidence: str
    names: tuple[str, ...]

    def to_json(self) -> dict:
        return {**asdict(self), "names": list(self.names)}


def diagnostic_tests(tests: str) -> str:
    """`tests` rewritten so every top-level assert runs on its own; raises SyntaxError when they do not parse."""
    tree = ast.parse(tests)
    steps = [
        (index, not isinstance(node, ast.Assert), ast.get_source_segment(tests, node))
        for index, node in enumerate(tree.body)
    ]
    return DIAGNOSTIC.format(steps=steps, limit=MAX_FAILURE_CHARS, marker=MARKER)


def parse_failures(verdict: dict) -> list[Failure]:
    """The failures a diagnostic verdict reports; a failure outside the tests is one failure numbered -1."""
    if verdict["passed"]:
        return []
    message = verdict.get("error_message") or ""
    if verdict.get("error_type") != ASSERTION or not message.startswith(MARKER):
        return [Failure((-1,), verdict.get("error_type") or "", message)]
    failures = []
    for part in message[len(MARKER) :].split(" | "):
        numbers, _, rest = part.partition(" ")
        error_type, separator, text = rest.partition(": ")
        tests = tuple(int(number) for number in numbers.split(",") if number.isdigit())
        failures.append(Failure(tests, error_type if separator else "", text))
    return failures


def _leaves(dotted: str) -> list[str]:
    return [part for part in dotted.split(".") if part]


def _is_exception_name(name: str) -> bool:
    return name.endswith(("Error", "Exception", "Warning"))


@dataclass(frozen=True)
class ChangeNames:
    """`api`: the changed function's and API's last names; `spans`: the other names the entry marks as code."""

    api: tuple[str, ...]
    spans: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.api, *self.spans)))


def change_names(function: str, text: str, *, module: str = "", api: str = "", entry_point: str = "") -> ChangeNames:
    """The names an OLD failure may mention to tie it to the change.

    Left out: a module name (an unrelated missing attribute of the same module would match it), an exception class
    (any error of that class would), and the task's own entry point, which a failing test names whatever goes wrong.
    """
    leaf = _leaves(function)[-1]
    excluded = {*_leaves(module), entry_point, *COMMON_WORDS} - {leaf}

    def keep(names: list[str]) -> tuple[str, ...]:
        stripped = (name.strip("_") for name in names if name not in excluded and not _is_exception_name(name))
        return tuple(dict.fromkeys(name for name in stripped if len(name) >= MIN_NAME_CHARS))

    spans = [identifier for span in CODE_SPAN.findall(plain_rst(text)) for identifier in IDENTIFIER.findall(span)]
    api_names = keep([leaf, *([_leaves(api)[-1]] if api else [])])
    return ChangeNames(api_names, tuple(name for name in keep(spans) if name not in api_names))


def _mentions(text: str, names: tuple[str, ...]) -> str | None:
    for name in names:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", text):
            return name
    return None


def calls_changed(reference: str, names: tuple[str, ...]) -> str | None:
    """A name of `names` the reference reads (attribute, name, import or keyword argument), or None."""
    wanted = set(names)
    for node in ast.walk(ast.parse(reference)):
        found = (
            node.attr
            if isinstance(node, ast.Attribute)
            else node.id
            if isinstance(node, ast.Name)
            else node.arg
            if isinstance(node, ast.keyword)
            else None
        )
        if found is not None and found.strip("_") in wanted:
            return found.strip("_")
        if isinstance(node, ast.ImportFrom | ast.Import):
            for alias in node.names:
                for part in _leaves(alias.name):
                    if part.strip("_") in wanted:
                        return part.strip("_")
    return None


def decide(old: dict, new: dict, diagnostic: dict | None, reference: str, names: ChangeNames) -> GateResult:
    """The gate's verdict from verify-kit's OLD and NEW verdicts and the OLD diagnostic verdict.

    An exception ties when its message names the API or a code name of the entry; an assertion ties only through the
    reference's use of the changed API itself.
    """

    def result(kept: bool, rule: str, evidence: str = "") -> GateResult:
        return GateResult(kept, rule, evidence[:300], names.all)

    if not new["passed"]:
        return result(False, "fails_new", f"{new.get('error_type')}: {new.get('error_message')}")
    if old["passed"]:
        return result(False, "passes_old")
    if old["infra"]:
        return result(False, "old_infra", f"{old.get('error_type')}: {old.get('error_message')}")
    if old.get("error_type") in SYNTAX_ERRORS:
        return result(False, "old_syntax_error", f"{old['error_type']}: {old.get('error_message')}")
    if diagnostic is None or diagnostic["infra"] or diagnostic["passed"]:
        return result(False, "diagnostic_unavailable")
    failures = parse_failures(diagnostic)
    evidence = " | ".join(f"{','.join(map(str, f.tests))} {f.error_type}: {f.message}" for f in failures)
    named = []
    for failure in failures:
        if not failure.error_type:
            return result(False, "diagnostic_truncated", evidence)
        if failure.error_type in SYNTAX_ERRORS:
            return result(False, "old_syntax_error", evidence)
        if failure.error_type == ASSERTION:
            continue
        name = _mentions(failure.message, names.all)
        if name is None:
            return result(False, "old_failure_unrelated", evidence)
        named.append(name)
    if named:
        return result(True, EXCEPTION_NAMES_CHANGE, f"names {named[0]!r}: {evidence}")
    called = calls_changed(reference, names.api)
    if called is None:
        return result(False, "old_failure_not_tied", evidence)
    return result(True, ASSERTION_WITH_CHANGED_CALL, f"reference uses {called!r}: {evidence}")
