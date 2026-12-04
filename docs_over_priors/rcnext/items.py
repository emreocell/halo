"""Pool items: verified real-change items in one shape, whatever pipeline drafted them.

A pool item carries the verify-kit fields (`runtime_old`, `runtime_new`, `reference_code`, `tests_code`), the chat
prompt (`messages`), the update notice that opens its user message (`notice`) and the text after it (`task`), the
changed `api` with both versions, and the change names a probe looks for (`gate_names`). Mass items keep their own
fields. A scale-stdlib or pilot item's stored suite (`tests.cases`, exact compare) becomes one assert per case with the
harness's exact-type match, valid on Python 3.6; its probe call is its first case's call.
"""

import json

from docs_over_priors.harness.wire import decode
from docs_over_priors.realchange.mass_items import render_notice
from docs_over_priors.realchange.mined import CPYTHON

STDLIB_RUNTIMES = {"3.6": "py36", "3.7": "py37", "3.8": "py38", "3.9": "py39", "3.10": "py310", "3.11": "py311"}
MASS, SCALE_STDLIB, RC_PILOT, RUN2 = "mass", "scale-stdlib", "rc-pilot", "mass-run2"
DOC_HEADINGS = ("Documentation (", "Changelog entry (")
DOC_INDENT = "    "
# Python 3.6-safe exact-type structural match, as `docs_over_priors.harness.expectations.matches`.
SUITE_HELPERS = """import math as _hk_math
def _hk_key(k):
    return (tuple, tuple(_hk_key(x) for x in k)) if type(k) is tuple else (type(k), k)
def _hk_matches(a, e):
    if type(a) is not type(e):
        return False
    if type(e) is float:
        return _hk_math.isnan(a) if _hk_math.isnan(e) else _hk_math.isclose(a, e, rel_tol=1e-9, abs_tol=1e-12)
    if type(e) in (list, tuple):
        return len(a) == len(e) and all(_hk_matches(x, y) for x, y in zip(a, e))
    if type(e) is dict:
        ta = {_hk_key(k): v for k, v in a.items()}
        return len(a) == len(e) and all(_hk_key(k) in ta and _hk_matches(ta[_hk_key(k)], v) for k, v in e.items())
    return a == e"""


def _call(entry: str, args: list) -> str:
    return f"{entry}({', '.join(repr(value) for value in decode(args))})"


def suite_tests(tests: dict) -> str:
    """One exact-match assert per stored case; raises ValueError on an unsupported compare mode."""
    if tests["compare"] != "exact":
        raise ValueError(f"compare mode {tests['compare']!r} has no translation")
    lines = [SUITE_HELPERS]
    for index, case in enumerate(tests["cases"]):
        call = _call(tests["entry_point"], case["args"])
        lines.append(f"assert _hk_matches({call}, {decode(case['expected'])!r}), {f'case {index}'!r}")
    return "\n".join(lines) + "\n"


def _split(messages: list[dict], notice: str) -> str:
    user = messages[1]["content"]
    if not user.startswith(notice + "\n\n"):
        raise ValueError("the user message does not open with the item's update notice")
    return user[len(notice) + 2 :]


def mass_item(record: dict, source: str = MASS) -> dict:
    """A mass-pipeline item (run 1 `items.jsonl` row or a gate-kept run 2 draft) as a pool item."""
    notice = render_notice(record)
    return {
        **record,
        "source": source,
        "notice": notice,
        "task": _split(record["messages"], notice),
        "gate_names": list(record["verification"]["gate"]["names"]),
        "probe_call": None,
    }


def stdlib_item(record: dict, source: str) -> dict | None:
    """A scale-stdlib or pilot item as a pool item, or None when verify-kit has no runtime for one of its versions."""
    meta = record["meta"]
    old, new = STDLIB_RUNTIMES.get(meta["old_version"]), STDLIB_RUNTIMES.get(meta["python_version"])
    if old is None or new is None:
        return None
    tests = record["tests"]
    return {
        "id": record["id"],
        "source": source,
        "library": CPYTHON,
        "api": record["function"],
        "version_old": meta["old_version"],
        "version_new": meta["python_version"],
        "runtime_old": old,
        "runtime_new": new,
        "reference_code": record["reference_solution"],
        "tests_code": suite_tests(tests),
        "messages": record["prompt"],
        "notice": record["doc"],
        "task": _split(record["prompt"], record["doc"]),
        "gate_names": [record["function"].rsplit(".", 1)[-1]],
        "probe_call": _call(tests["entry_point"], tests["cases"][0]["args"]),
    }


def with_block(item: dict, text: str) -> list[dict]:
    """The item's prompt with `text` as its own paragraph between the notice and the task."""
    user = f"{item['notice']}\n\n{text}\n\n{item['task']}"
    return [item["messages"][0], {"role": "user", "content": user}]


def with_doc_line(item: dict, text: str) -> list[dict]:
    """The item's prompt with `text` as the last line of its documentation block (the indented lines under the
    notice's `Documentation (...)` or `Changelog entry (...)` heading); raises ValueError when the notice has none."""
    lines = item["notice"].split("\n")
    heading = next((n for n, line in enumerate(lines) if line.startswith(DOC_HEADINGS)), None)
    if heading is None:
        raise ValueError(f"item {item['id']!r}: its notice has no documentation block")
    end = heading + 1
    while end < len(lines) and lines[end].startswith(DOC_INDENT):
        end += 1
    notice = "\n".join([*lines[:end], f"{DOC_INDENT}{text}", *lines[end:]])
    return [item["messages"][0], {"role": "user", "content": f"{notice}\n\n{item['task']}"}]


def json_line(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)
