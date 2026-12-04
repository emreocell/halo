"""Triage and drafting of mined changes by the open-weight helper: one JSON reply per change, checked statically.

The helper decides whether a plain-Python task can expose the change; if so it writes a documentation snippet grounded
in the changelog entry, one quoted reason sentence, a task that needs the new behaviour, a reference solution and 4 to 8
assert tests. The reply becomes a draft record (see `mass_items`); nothing here runs drafted code.
"""

import ast
import json
import re
import sys

from docs_over_priors.distill.teachers import request_cost
from docs_over_priors.realchange.helper import DEFAULT_HELPER, HELPERS, parse_json_reply
from docs_over_priors.realchange.mined import (
    CPYTHON,
    LADDER_LIBRARIES,
    NUMPY,
    UNREACHABLE_MODULES,
    MinedChange,
    runtime_pair,
)

MIN_TESTS = 4
MAX_TESTS = 8
MAX_DOC_CHARS = 1200
MAX_ENTRY_CHARS = 6000
FIRST_TASK = 1
SYSTEM_MESSAGE = (
    "You turn documented API changes into small, executable Python training tasks. Reply with one JSON object and "
    "nothing else."
)
# An assumed reply length for the expected drafting cost (about 1,000 tokens of JSON after reasoning), not a measurement;
# the worst case is what the spend meter reserves, the full token limit.
EXPECTED_DRAFT_TOKENS = 3000
LIBRARY_NAMES = {
    CPYTHON: "the Python standard library",
    NUMPY: "NumPy",
    **{name: library.title for name, library in LADDER_LIBRARIES.items()},
}
# The top-level modules besides the standard library a task's code may import.
ALLOWED_IMPORTS = {
    CPYTHON: (),
    NUMPY: ("numpy",),
    **{name: library.imports for name, library in LADDER_LIBRARIES.items()},
}
# Built-ins a task's code may not call: they reach files, the interpreter or other code.
BANNED_CALLS = frozenset({"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "vars"})
STDLIB_MODULES = frozenset(sys.stdlib_module_names)
EXAMPLE = {
    "feasible": True,
    "doc": "Since Python 3.9, `str.removeprefix(prefix)` returns a copy of the string with `prefix` removed from the "
    "start when the string starts with it, and an unchanged copy otherwise.",
    "reason": {"quote": "Added str.removeprefix(prefix) and str.removesuffix(suffix) string methods.", "url": "<url>"},
    "entry_point": "strip_ticket_prefixes",
    "params": ["names", "prefix"],
    "problem": "Return the list of names with the prefix removed from each name that starts with it; other names "
    "stay as they are.",
    "reference_code": "def strip_ticket_prefixes(names, prefix):\n    return [name.removeprefix(prefix) for name in "
    "names]\n",
    "tests": [
        "assert strip_ticket_prefixes(['PX-1', 'AB-3'], 'PX-') == ['1', 'AB-3']",
        "assert strip_ticket_prefixes(['PX-'], 'PX-') == ['']",
        "assert strip_ticket_prefixes([], 'PX-') == []",
        "assert strip_ticket_prefixes(['PX-PX-9'], 'PX-') == ['PX-9']",
    ],
    "runtime_old": "py38",
    "runtime_new": "py39",
}
SPACE = re.compile(r"\s+")


def _squash(text: str) -> str:
    return SPACE.sub(" ", text).strip()


def _instructions(change: MinedChange, old: str, new: str) -> str:
    library = LIBRARY_NAMES[change.library]
    imports = " and ".join(filter(None, (", ".join(ALLOWED_IMPORTS[change.library]), "the standard library")))
    return f"""A change of {library} is described below. Decide whether a deterministic task over plain data can expose it, and if so write one training task for it.

Change: `{change.function}` (module `{change.module}`), {change.change_type.replace("_", " ")}, released in {change.version_new}; the release before it is {change.version_old}.
Changelog entry ({change.url}):
{change.plain_text[:MAX_ENTRY_CHARS]}

The task is checked in two containers: `{old}` (the release before the change) and `{new}` (the release with it). Your reference solution must pass every test on `{new}` and fail on `{old}` BECAUSE of this change: on `{old}` the changed call must raise an error that names it, or return a different value that an assert catches. Do not rely on anything else that is new in {change.version_new} (new syntax, other new functions, changed reprs or warnings).

Reply with a JSON object holding:
- "feasible": false with a short "why" when no deterministic function over plain data can show the difference (it needs files, the network, processes, threads, time, randomness, the terminal, warnings or output text, a C-level crash, or only a performance change); otherwise true and all fields below.
- "doc": two to five sentences of documentation for the change, grounded in the entry above only: what the API does now, how to call it, what changed. Do not invent behaviour the entry does not state.
- "reason": {{"quote": "<one sentence copied verbatim from the entry that says why it changed>", "url": "{change.url}"}}, or null when the entry gives no reason.
- "entry_point": a snake_case function name (not the name of the changed API); "params": its parameter names, in order.
- "problem": what the function must compute, in plain words, precise enough to write it from; do not name the changed API.
- "reference_code": complete Python source of the function, using the NEW behaviour of `{change.function}`. Import only {imports}. No file, network, process or thread access; no open, eval, exec or compile. Return plain values (numbers, strings, bools, None, lists, tuples, dicts); convert NumPy results with .tolist() or int()/float()/bool().
- "tests": {MIN_TESTS} to {MAX_TESTS} strings, each one Python `assert` statement that calls the entry point with literal arguments and compares with a literal result. Work every expected value out with care: a wrong one discards the task.
- "runtime_old": "{old}", "runtime_new": "{new}".

Example of the format (an unrelated change, Python 3.9 str.removeprefix):
{json.dumps(EXAMPLE, indent=1)}"""


def draft_prompt(change: MinedChange) -> list[dict[str, str]]:
    old, new = runtime_pair(change)
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": _instructions(change, old, new)},
    ]


def variant_prompt(change: MinedChange, existing: list[dict]) -> list[dict[str, str]]:
    """The first prompt plus the verified tasks of the change, asking for a different one."""
    shown = "\n".join(f"- {record['entry_point']}: {record['prompt']}" for record in existing)
    return [
        *draft_prompt(change),
        {
            "role": "user",
            "content": f"Verified tasks for this change already exist:\n{shown}\n\nWrite one more, different task for the "
            "same change: another function name, another data shape and different tests, still failing on the old "
            "release because of this change. Reply with one complete JSON object in the same format.",
        },
    ]


def drafting_cost(changes: list[MinedChange], completion_tokens: int) -> float:
    """USD to draft every change once on the default helper, each reply `completion_tokens` long."""
    helper = HELPERS[DEFAULT_HELPER]
    return sum(request_cost(helper, draft_prompt(change), completion_tokens) for change in changes)


def _defines(tree: ast.Module, name: str) -> bool:
    return any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body)


def _code_problem(tree: ast.Module, library: str) -> str | None:
    allowed = set(ALLOWED_IMPORTS[library])
    for node in ast.walk(tree):
        modules = (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
            if isinstance(node, ast.ImportFrom)
            else []
        )
        for module in modules:
            top = module.split(".")[0]
            if top not in allowed and (top not in STDLIB_MODULES or top in UNREACHABLE_MODULES):
                return "code_imports_outside_scope"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            return "code_screened_out"
    return None


def _test_problem(test: object, entry_point: str) -> str | None:
    if not isinstance(test, str):
        return "bad_tests"
    try:
        tree = ast.parse(test.strip())
    except SyntaxError:
        return "bad_tests"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return "bad_tests"
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == entry_point
    ]
    return None if calls else "test_without_entry_point"


def _reason(data: object, change: MinedChange) -> str:
    """`"<quote>" (<url>)` when the quote is a sentence of the entry, else empty: an unverifiable quote is dropped."""
    if not isinstance(data, dict) or not isinstance(data.get("quote"), str):
        return ""
    quote = _squash(data["quote"]).strip('"')
    if len(quote) < 12 or quote not in _squash(change.plain_text):
        return ""
    return f'"{quote}" ({change.url})'


def parse_draft(text: str, change: MinedChange, task: int, helper: str, provider: str) -> tuple[dict | None, str]:
    """The draft record a reply holds, or None and why it was refused (`infeasible` for the helper's own triage)."""
    try:
        data = parse_json_reply(text)
    except ValueError:
        return None, "unparsable"
    if not isinstance(data, dict):
        return None, "unparsable"
    if data.get("feasible") is False:
        return None, "infeasible"
    old, new = runtime_pair(change)
    if (data.get("runtime_old"), data.get("runtime_new")) != (old, new):
        return None, "wrong_runtimes"
    entry_point, params = data.get("entry_point"), data.get("params")
    if not isinstance(entry_point, str) or not entry_point.isidentifier() or entry_point == change.leaf:
        return None, "bad_entry_point"
    if not isinstance(params, list) or not all(isinstance(name, str) and name.isidentifier() for name in params):
        return None, "bad_params"
    doc, problem = data.get("doc"), data.get("problem")
    if not (isinstance(doc, str) and doc.strip() and len(doc) <= MAX_DOC_CHARS):
        return None, "bad_doc"
    if not (isinstance(problem, str) and problem.strip()):
        return None, "no_problem"
    reference = data.get("reference_code")
    if not isinstance(reference, str):
        return None, "code_does_not_parse"
    try:
        tree = ast.parse(reference)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None, "code_does_not_parse"
    if not _defines(tree, entry_point):
        return None, "entry_point_not_defined"
    problem_code = _code_problem(tree, change.library)
    if problem_code:
        return None, problem_code
    tests = data.get("tests")
    if not isinstance(tests, list) or not MIN_TESTS <= len(tests) <= MAX_TESTS:
        return None, "test_count"
    for test in tests:
        found = _test_problem(test, entry_point)
        if found:
            return None, found
    if len({_squash(test) for test in tests}) != len(tests):
        return None, "duplicate_tests"
    record = {
        "id": f"{change.id}-{task}",
        "candidate_id": change.id,
        "library": change.library,
        "module": change.module,
        "function": change.function,
        "api": change.function,
        "change_type": change.change_type,
        "version_old": change.version_old,
        "version_new": change.version_new,
        "runtime_old": old,
        "runtime_new": new,
        "text": change.text,
        "url": change.url,
        "issue_or_pr": change.issue_or_pr,
        "source_file": change.source_file,
        "commit": change.commit,
        "doc": doc.strip(),
        "reason": _reason(data.get("reason"), change),
        "prompt": f"Implement `{entry_point}({', '.join(params)})`.\n\n{problem.strip()}",
        "entry_point": entry_point,
        "reference_code": reference.rstrip() + "\n",
        "tests_code": "\n".join(test.strip() for test in tests) + "\n",
        "helper": helper,
        "helper_provider": provider,
        "task_variant": task,
    }
    return record, "ok"
