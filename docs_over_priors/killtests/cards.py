"""Delta cards: what the changed call gave on OLD and gives on NEW, executed with the item's reference in verify-kit.

The probe wraps the reference's first use of a changed name (a call whose function or keyword is one of the gate's
change names, or such an attribute) in `_hk_probe(lambda: (...))`, runs the tests up to their first assert, and reports
the first probed outcome and the first assert's call result through the AssertionError message. All injected code is
valid on Python 3.6. The card then reads: on OLD `<call>` gave X; per the documentation it now gives Y.
"""

import ast
import json
from dataclasses import dataclass

from docs_over_priors.realchange.mass_items import CLOSING, RELEASE_NAMES, render_notice
from docs_over_priors.realchange.verifykit import Run

MARKER = "@@probe:"
VALUE_CHARS = 110  # two values and the marker stay inside verify-kit's 300-character message
PRELUDE = """_hk_seen = []
def _hk_describe(_hk_f):
    try:
        _hk_v = _hk_f()
    except Exception as _hk_e:
        return "raised %s: %s" % (type(_hk_e).__name__, str(_hk_e)[:{chars}])
    return "returned %s" % (repr(_hk_v)[:{chars}],)
def _hk_probe(_hk_f):
    try:
        _hk_v = _hk_f()
    except Exception as _hk_e:
        if not _hk_seen:
            _hk_seen.append("raised %s: %s" % (type(_hk_e).__name__, str(_hk_e)[:{chars}]))
        raise
    if not _hk_seen:
        _hk_seen.append("returned %s" % (repr(_hk_v)[:{chars}],))
    return _hk_v
""".replace("{chars}", str(VALUE_CHARS))
TESTS = """_hk_entry = None
try:
{setup}
    _hk_entry = _hk_describe(lambda: ({call}))
except Exception as _hk_e:
    _hk_entry = "raised %s: %s" % (type(_hk_e).__name__, str(_hk_e)[:{chars}])
raise AssertionError({marker!r} + repr([_hk_seen[0] if _hk_seen else None, _hk_entry]))
"""


def _terminal(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _offset(source: str, line: int, column: int) -> int:
    """Character offset of an AST position (1-based line, UTF-8 byte column)."""
    lines = source.splitlines(keepends=True)
    head = sum(len(text) for text in lines[: line - 1])
    return head + len(lines[line - 1].encode("utf-8")[:column].decode("utf-8"))


def probe_target(reference: str, names: list[str]) -> tuple[int, int] | None:
    """Character span of the reference's first expression that uses a changed name, or None."""
    wanted = set(names)
    tree = ast.parse(reference)
    # Python before 3.9 accepts only a dotted name, optionally called, as a decorator.
    decorators = {
        id(inner)
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        for expression in node.decorator_list
        for inner in ast.walk(expression)
    }
    found = []
    for node in ast.walk(tree):
        if id(node) in decorators:
            hit = False
        elif isinstance(node, ast.Call):
            hit = _terminal(node.func) in wanted or any(k.arg in wanted for k in node.keywords)
        elif isinstance(node, ast.Attribute):
            hit = node.attr in wanted and isinstance(node.ctx, ast.Load)
        else:
            hit = False
        if hit:
            start = _offset(reference, node.lineno, node.col_offset)
            end = _offset(reference, node.end_lineno, node.end_col_offset)
            found.append((start, -end))
    if not found:
        return None
    start, negative_end = min(found)
    return start, -negative_end


def _future_end(reference: str) -> int:
    """Character offset just past the reference's `from __future__` imports (0 without any)."""
    end = 0
    for node in ast.parse(reference).body:
        if not (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            break
        end = _offset(reference, node.end_lineno, node.end_col_offset)
    return end


def probed_reference(reference: str, names: list[str]) -> tuple[str, str | None]:
    """The reference with the prelude and its probe in place, and the probed expression's source (None: no probe)."""
    span = probe_target(reference, names)
    segment = None
    if span is not None:
        start, end = span
        segment = reference[start:end]
        reference = f"{reference[:start]}_hk_probe(lambda: ({segment})){reference[end:]}"
    cut = _future_end(reference)
    head = reference[:cut] + ("\n" if cut else "")
    return f"{head}{PRELUDE}{reference[cut:]}", segment


def first_assert_call(tests: str) -> tuple[str, str] | None:
    """The statements before the first assert and the call its comparison checks, or None."""
    module = ast.parse(tests)
    for index, node in enumerate(module.body):
        if not isinstance(node, ast.Assert):
            continue
        check = node.test
        call = check.left if isinstance(check, ast.Compare) else check
        if not isinstance(call, ast.Call):
            return None
        setup = [ast.get_source_segment(tests, stmt) for stmt in module.body[:index]]
        return "\n".join(setup), ast.get_source_segment(tests, call)
    return None


def probe_tests(tests: str) -> tuple[str, str] | None:
    """The probe's tests program and the asserted call's source, or None when the tests start with no plain call."""
    found = first_assert_call(tests)
    if found is None:
        return None
    setup, call = found
    body = "\n".join(f"    {line}" for line in [*setup.splitlines(), "pass"])
    return TESTS.format(setup=body, call=call, chars=VALUE_CHARS, marker=MARKER), call


@dataclass(frozen=True)
class Probe:
    item: str
    segment: str | None
    call: str
    old: Run
    new: Run


def build_probe(item: dict) -> Probe | None:
    """The OLD and NEW probe runs of an item, or None when its tests do not start with a plain call."""
    tests = probe_tests(item["tests_code"])
    if tests is None:
        return None
    program, call = tests
    reference, segment = probed_reference(item["reference_code"], item["verification"]["gate"]["names"])
    return Probe(
        item["id"],
        segment,
        call,
        Run(item["runtime_old"], reference, program),
        Run(item["runtime_new"], reference, program),
    )


def read_probe(verdict: dict) -> tuple[str | None, str | None] | None:
    """(probed outcome, asserted call outcome) from a probe verdict; a module-level failure is the call's outcome.

    None when the verdict is an infrastructure failure or carries no readable probe message.
    """
    if verdict.get("infra"):
        return None
    message = verdict.get("error_message") or ""
    if verdict.get("error_type") == "AssertionError" and message.startswith(MARKER):
        try:
            seen, entry = ast.literal_eval(message[len(MARKER) :])
        except (ValueError, SyntaxError):
            return None
        return seen, entry
    if verdict.get("passed"):
        return None
    return None, f"raised {verdict['error_type']}: {message[:VALUE_CHARS]}"


@dataclass(frozen=True)
class Card:
    level: str  # "api": the changed expression differs; "entry": only the asserted call's result does
    text: str


def build_card(item: dict, probe: Probe, old: tuple, new: tuple) -> Card | None:
    """The card of an item from its OLD and NEW probe outcomes, or None when neither level differs."""
    library = RELEASE_NAMES[item["library"]]
    if probe.segment and old[0] and new[0] and old[0] != new[0]:
        return Card(
            "api",
            f"Executed check: with {library} {item['version_old']} (the old release), `{probe.segment}` {old[0]}. "
            f"Per the documentation above, with the installed {library} {item['version_new']} it {new[0]}.",
        )
    if old[1] and new[1] and old[1] != new[1]:
        return Card(
            "entry",
            f"Executed check: a reference solution of this task, run with {library} {item['version_old']} "
            f"(the old release), gave `{probe.call}` {old[1]}. Per the documentation above, with the installed "
            f"{library} {item['version_new']} it {new[1]}.",
        )
    return None


def card_messages(item: dict, card: Card) -> list[dict]:
    """The item's prompt with the card between the update notice and the task."""
    plain = f"{render_notice(item)}\n\n{item['prompt'].strip()}\n\n{CLOSING}"
    if item["messages"][1]["content"] != plain:
        raise ValueError(f"item {item['id']!r}: its prompt is not the standard notice and task")
    user = f"{render_notice(item)}\n\n{card.text}\n\n{item['prompt'].strip()}\n\n{CLOSING}"
    return [item["messages"][0], {"role": "user", "content": user}]


def card_json(card: Card) -> str:
    return json.dumps({"level": card.level, "text": card.text})
