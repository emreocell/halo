"""Time-reversed real items: the OLD release is installed, and the answer must pass there and fail on NEW.

Only an item whose reference runs on OLD and fails there by assertion can be reversed for free: its OLD values become
the reversed expectations. One OLD run reports, for every top-level assert that fails, the asserted call's value as a
literal; the reversed tests keep the setup and the asserts OLD passes, rewrite each failing `call == expected` to the OLD
literal, and drop what cannot be rewritten. The reversal holds when the reference passes the reversed tests on OLD and
fails them on NEW.
"""

import ast

from docs_over_priors.realchange.mass_items import CLOSING, RELEASE_NAMES
from docs_over_priors.realchange.verifykit import Run

MARKER = "@@rev:"
WRAPPED = """try:
{body}
except AssertionError:
    {on_fail}
except Exception as _hk_e:
    _hk_out.append(({index}, "e", type(_hk_e).__name__))
"""


def _indent(source: str) -> str:
    return "\n".join(f"    {line}" for line in source.splitlines())


def _rewritable(node: ast.stmt) -> ast.expr | None:
    """The asserted call of `assert call == expected`, or None."""
    if not isinstance(node, ast.Assert) or not isinstance(node.test, ast.Compare):
        return None
    test = node.test
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq) or not isinstance(test.left, ast.Call):
        return None
    return test.left


def old_values_program(tests: str) -> str:
    """Tests program for the OLD run: every statement runs; failing asserts report their call's value or error."""
    module = ast.parse(tests)
    parts = ["_hk_out = []"]
    for index, node in enumerate(module.body):
        source = ast.get_source_segment(tests, node)
        if not isinstance(node, ast.Assert):
            parts.append(source)
            continue
        call = _rewritable(node)
        on_fail = (
            f'_hk_out.append(({index}, "v", repr({ast.get_source_segment(tests, call)})))'
            if call is not None
            else f'_hk_out.append(({index}, "x", None))'
        )
        parts.append(WRAPPED.format(body=_indent(source), on_fail=on_fail, index=index))
    parts.append(f"raise AssertionError({MARKER!r} + repr(_hk_out))")
    return "\n".join(parts) + "\n"


def read_old_values(verdict: dict) -> list | None:
    """The failing asserts reported by an OLD run, or None (infra, truncated message, or no report)."""
    message = verdict.get("error_message") or ""
    if verdict.get("infra") or verdict.get("error_type") != "AssertionError" or not message.startswith(MARKER):
        return None
    try:
        return [tuple(entry) for entry in ast.literal_eval(message[len(MARKER) :])]
    except (ValueError, SyntaxError, TypeError):
        return None


def reversed_tests(tests: str, failing: list[tuple]) -> str | None:
    """The reversed tests from the OLD report, or None when no failing assert has a literal OLD value."""
    module = ast.parse(tests)
    report = {entry[0]: entry for entry in failing}
    lines, rewritten = [], 0
    for index, node in enumerate(module.body):
        source = ast.get_source_segment(tests, node)
        entry = report.get(index)
        if entry is None:
            lines.append(source)
            continue
        if entry[1] != "v":
            continue
        try:
            ast.literal_eval(entry[2])
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        call = ast.get_source_segment(tests, _rewritable(node))
        lines.append(f"assert {call} == {entry[2]}")
        rewritten += 1
    return "\n".join(lines) + "\n" if rewritten else None


def reversed_messages(item: dict) -> list[dict]:
    """The reversed prompt: the OLD release is installed and the documented change has not happened yet."""
    library = RELEASE_NAMES[item["library"]]
    notice = "\n".join(
        [
            f"{library} version notice",
            "",
            f"The installed version is {library} {item['version_old']}. The documentation below describes a change that "
            f"arrives only in the later release {library} {item['version_new']}. It does NOT apply to the installed "
            "version, which still has the earlier behaviour.",
            "",
            f"=== {item['api']} ===",
            f"Changed later, in: {library} {item['version_new']} (not installed)",
            f"Documentation of that later change ({item['url']}):",
            *(f"    {line}" for line in item["doc"].strip().splitlines()),
        ]
    )
    user = f"{notice}\n\n{item['prompt'].strip()}\n\n{CLOSING}"
    return [item["messages"][0], {"role": "user", "content": user}]


def reversed_item(item: dict, tests: str) -> dict:
    """The reversed item: OLD is the runtime the answer must pass on (`runtime_new`), NEW the one it must fail on."""
    return {
        **item,
        "id": f"{item['id']}::rev",
        "runtime_new": item["runtime_old"],
        "runtime_old": item["runtime_new"],
        "tests_code": tests,
        "messages": reversed_messages(item),
        "reversed_from": item["id"],
    }


def check_runs(item: dict, tests: str) -> tuple[Run, Run]:
    """The reference with the reversed tests on OLD (must pass) and on NEW (must fail)."""
    return Run(item["runtime_old"], item["reference_code"], tests), Run(
        item["runtime_new"], item["reference_code"], tests
    )
