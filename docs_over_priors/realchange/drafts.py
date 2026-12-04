"""Stage 2: the helper drafts a task, a reference, a habit solution and tests for each candidate; static gates follow.

Nothing here runs drafted code. A draft passes when it parses, its code is screened by the same AST rules as model
answers, and its tests are literals the wire format carries. Whether it is right is decided by the Modal run.
"""

import ast
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

from docs_over_priors.harness import wire
from docs_over_priors.harness.screening import ALLOWED_IMPORTS, find_violations
from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.helper import parse_json_reply
from docs_over_priors.realchange.pages import PREVIOUS

FIRST_ATTEMPT = 1
REPAIR_ATTEMPT = 2
VARIANT_ATTEMPT = 3  # the second task of a change; 4 and 5 are its third and fourth
LAST_VARIANT_ATTEMPT = 5
MIN_CASES = 3
MAX_CASES = 6
FENCE = re.compile(r"^```[a-z]*\n(.*?)\n?```\s*$", re.DOTALL)
SYSTEM_MESSAGE = (
    "You write evaluation items for documented changes of the Python standard library. Reply with one JSON object "
    "and nothing else."
)
EXAMPLE = {
    "feasible": True,
    "entry_point": "strip_ticket_prefixes",
    "params": ["names", "prefix"],
    "scenario": "A ticket exporter receives labels that sometimes carry a project prefix and must hand clean ids on.",
    "problem": "Return the list of names with the prefix removed from each name that starts with it; a name that does "
    "not start with the prefix stays as it is, and a name equal to the prefix becomes the empty string.",
    "reference": "def strip_ticket_prefixes(names, prefix):\n    return [name.removeprefix(prefix) for name in names]\n",
    "naive": "def strip_ticket_prefixes(names, prefix):\n    return [name[len(prefix):] if name.startswith(prefix) "
    "else name for name in names]\n",
    "naive_habit": "slicing off len(prefix) characters after a startswith test",
    "cases": [
        {"args": "[['PX-1', 'PX-22', 'AB-3'], 'PX-']", "expected": "['1', '22', 'AB-3']"},
        {"args": "[['PX-', 'x'], 'PX-']", "expected": "['', 'x']"},
        {"args": "[[], 'PX-']", "expected": "[]"},
        {"args": "[['PX-PX-9'], 'PX-']", "expected": "['PX-9']"},
    ],
}
ALLOWED_NAMES = sorted(ALLOWED_IMPORTS - {"__future__", "lib_api"})


@dataclass(frozen=True)
class Draft:
    """A statically valid draft; `cases` are `[args, expected]` pairs of plain values, `attempt` 1 for the first draft."""

    candidate: str
    attempt: int
    entry_point: str
    params: tuple[str, ...]
    scenario: str
    problem: str
    reference: str
    naive: str
    naive_habit: str
    cases: tuple[tuple[tuple, object], ...]
    helper: str

    def to_json(self) -> dict:
        return {
            **asdict(self),
            "params": list(self.params),
            "cases": [
                {"args": wire.encode(list(args)), "expected": wire.encode(expected)} for args, expected in self.cases
            ],
        }

    @classmethod
    def from_json(cls, data: dict) -> "Draft":
        cases = tuple((tuple(wire.decode(case["args"])), wire.decode(case["expected"])) for case in data["cases"])
        return cls(**{**data, "params": tuple(data["params"]), "cases": cases})


def _instructions(candidate: Candidate) -> str:
    previous = PREVIOUS[candidate.version]
    return f"""Write one evaluation item for the standard-library change below. A model will read the documentation of the change and must write the function; it is scored by running hidden tests on Python {candidate.version} or later, so the task must need the NEW behaviour: the reference passes on Python {candidate.version} and must fail on Python {previous}.

Change: {candidate.api} (module {candidate.module}), {candidate.kind}, introduced in Python {candidate.version}.
Signature(s): {"; ".join(candidate.signatures)}
Documentation quote: {candidate.quote}
Before the change (Python {previous}): {candidate.old_behavior}
After the change (Python {candidate.version}): {candidate.new_behavior}

Reply with a JSON object holding:
- "feasible": false (with a "reason") when no pure function over plain data can exercise the difference deterministically (it needs files, time, randomness, threads, typing machinery, output text, or a module outside {ALLOWED_NAMES}); otherwise true and all fields below.
- "entry_point": a snake_case function name; "params": its parameter names, in order.
- "scenario": one or two sentences of realistic context; "problem": the exact required result in plain words. Do not name the changed API in either; describe what must be computed and how the result must look.
- "reference": complete Python source of the function that uses the NEW behaviour. Import only from {ALLOWED_NAMES}; no getattr, setattr, open, eval, exec, globals or similar; no classes that escape the function. It must return only ints, floats, strings, bools, None, lists, tuples or dicts.
- "naive": the same function written by a programmer who only knows Python {previous}, using the old API or habit; "naive_habit": one sentence naming that habit.
- "cases": {MIN_CASES} to {MAX_CASES} objects {{"args": "<Python literal: the list of positional arguments>", "expected": "<Python literal of the return value>"}}. Literals only: numbers, strings, lists, tuples, dicts, True, False, None; no calls, no float('nan') or float('inf'). Work every expected value out by hand with care: the cases are checked by running the reference, and a wrong expected value discards the item. Choose cases on which Python {previous} and Python {candidate.version} give different results. Floats compare within 1e-9; everything else must match exactly, including list versus tuple.

Example of the format (an unrelated change, Python 3.9 str.removeprefix):
{_dump(EXAMPLE)}"""


def _dump(value: object) -> str:
    return json.dumps(value, indent=1)


def draft_prompt(candidate: Candidate) -> list[dict[str, str]]:
    user = f"{_instructions(candidate)}\n\nDocumentation excerpt up to the change:\n\n{candidate.context}"
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]


def repair_prompt(candidate: Candidate, previous: Draft, failure: str) -> list[dict[str, str]]:
    """The first prompt, the failed draft and what running it showed; the helper answers with a corrected object."""
    messages = draft_prompt(candidate)
    shown = {
        key: value
        for key, value in previous.to_json().items()
        if key in ("entry_point", "params", "reference", "naive")
    }
    shown["cases"] = [{"args": repr(list(args)), "expected": repr(expected)} for args, expected in previous.cases]
    messages.append(
        {
            "role": "user",
            "content": f"A run of your previous draft:\n{_dump(shown)}\n\nended with: {failure}\n\nReply with a corrected "
            "complete JSON object in the same format (new reference, naive, cases and wording as needed).",
        }
    )
    return messages


def task_number(attempt: int) -> int:
    """Which task of its change a draft of this attempt is: the first for attempts 1 and 2, then 2, 3 and 4."""
    return attempt - 1 if attempt >= VARIANT_ATTEMPT else 1


def variant_prompt(candidate: Candidate, first: Draft, others: tuple[Draft, ...] = ()) -> list[dict[str, str]]:
    """The first prompt plus the verified items that exist, with the request for a different task on the same change."""
    messages = draft_prompt(candidate)
    existing = "\n".join(
        f"- function {item.entry_point}({', '.join(item.params)}), scenario: {item.scenario} Problem: {item.problem}"
        for item in (first, *others)
    )
    messages.append(
        {
            "role": "user",
            "content": f"Verified items for this change already exist:\n{existing}\n\nWrite one more, different item for "
            "the same change: another function name, another scenario, another data shape and different cases, still "
            "needing the new behaviour. Reply with one complete JSON object in the same format.",
        }
    )
    return messages


def _code(value: object) -> str:
    """Source from a JSON string, without a markdown fence."""
    text = value.strip() if isinstance(value, str) else ""
    fenced = FENCE.match(text)
    return (fenced.group(1) if fenced else text) + "\n" if text else ""


def _defines(source: str, name: str) -> bool:
    return any(isinstance(node, ast.FunctionDef) and node.name == name for node in ast.parse(source).body)


def _literal(text: object) -> object:
    if not isinstance(text, str):
        raise ValueError("a case value must be a string holding a Python literal")
    return ast.literal_eval(text.strip())


def _case(entry: object) -> tuple[tuple, object]:
    if not isinstance(entry, dict):
        raise ValueError("a case must be an object")
    args = _literal(entry.get("args"))
    if not isinstance(args, (list, tuple)):
        raise ValueError("case args must be a list of arguments")
    expected = _literal(entry.get("expected"))
    wire.encode(list(args))
    wire.encode(expected)
    return tuple(args), expected


def parse_draft(text: str, candidate: Candidate, attempt: int, helper: str) -> tuple[Draft | None, str]:
    """The draft a reply holds, or None and the reason it was refused (`infeasible` for the helper's own refusal)."""
    try:
        data = parse_json_reply(text)
    except ValueError:
        return None, "unparsable"
    if not isinstance(data, dict):
        return None, "unparsable"
    if data.get("feasible") is False:
        return None, "infeasible"
    entry_point, params = data.get("entry_point"), data.get("params")
    if not isinstance(entry_point, str) or not entry_point.isidentifier():
        return None, "bad_entry_point"
    if not isinstance(params, list) or not all(isinstance(name, str) and name.isidentifier() for name in params):
        return None, "bad_params"
    scenario, problem = data.get("scenario"), data.get("problem")
    if not (isinstance(scenario, str) and scenario.strip() and isinstance(problem, str) and problem.strip()):
        return None, "no_wording"
    reference, naive = _code(data.get("reference")), _code(data.get("naive"))
    for source in (reference, naive):
        try:
            if not source or not _defines(source, entry_point):
                return None, "entry_point_not_defined"
            if find_violations(source, ALLOWED_IMPORTS):
                return None, "code_screened_out"
        except (SyntaxError, ValueError):
            return None, "code_does_not_parse"
    try:
        cases = tuple(_case(entry) for entry in data.get("cases") or ())
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None, "bad_cases"
    if not MIN_CASES <= len(cases) <= MAX_CASES or len({repr(args) for args, _ in cases}) != len(cases):
        return None, "case_count"
    habit = data.get("naive_habit")
    return (
        Draft(
            candidate.id,
            attempt,
            entry_point,
            tuple(params),
            scenario.strip(),
            problem.strip(),
            reference,
            naive,
            habit.strip() if isinstance(habit, str) else "",
            cases,
            helper,
        ),
        "ok",
    )


Ask = Callable[[list[dict]], dict[str, str]]


def draft_candidates(candidates: list[Candidate], ask: Ask, helper: str) -> tuple[list[Draft], dict]:
    """One first-attempt draft per candidate, and a count of each outcome."""
    replies = ask([{"id": c.id, "prompt": draft_prompt(c)} for c in candidates])
    drafts, outcomes = [], {}
    for candidate in candidates:
        reply = replies.get(candidate.id)
        draft, reason = (None, "unanswered") if reply is None else parse_draft(reply, candidate, 1, helper)
        outcomes[reason] = outcomes.get(reason, 0) + 1
        if draft is not None:
            drafts.append(draft)
    return drafts, dict(sorted(outcomes.items()))
