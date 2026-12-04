"""Explicit-argument acceptance: a default_change answer that passes the changed parameter at its NEW default.

Such an answer passes OLD as well, so the fail-OLD gate drops it, yet its call states the new behavior. The item
schema holds no parameter or default field: both come from the changelog entry and the doc snippet, and an item whose
prose does not name exactly one parameter and one NEW default gets no such acceptance.
"""

import ast
import re
from dataclasses import dataclass

from docs_over_priors.realchange.mass_items import gate_names
from docs_over_priors.realchange.mined import plain_rst

DEFAULT_CHANGE = "default_change"
# Phrasings of a new default over `plain_rst` prose (code in single backticks), each capturing (parameter, value).
DEFAULT_PHRASES = (
    re.compile(r"defaults? to `(\w+)\s*=\s*([^`]+)`", re.IGNORECASE),
    re.compile(r"defaults `(\w+)` to `([^`]+)`", re.IGNORECASE),
    re.compile(r"default (?:value )?(?:of|for) `?(\w+)`?.{0,80}?\bchanged to `([^`]+)`", re.IGNORECASE),
    re.compile(r"default (?:value )?(?:of|for) `?(\w+)`?.{0,80}?\bchanged from `[^`]+` to `([^`]+)`", re.IGNORECASE),
)


@dataclass(frozen=True)
class NewDefault:
    """The changed parameter and the source of its NEW default value."""

    parameter: str
    value: str


def find_documented_default(prose: str) -> NewDefault | None:
    """The one (parameter, NEW default) the prose states, or None.

    None also when the prose states several, or a value that is not a Python expression (such as "machine precision
    times max(M, N)"): the acceptance then does not apply.
    """
    found = {}
    plain = plain_rst(prose)
    for phrase in DEFAULT_PHRASES:
        for parameter, value in phrase.findall(plain):
            try:
                tree = ast.parse(value.strip(), mode="eval")
            except SyntaxError:
                return None
            found.setdefault((parameter, ast.dump(tree.body)), NewDefault(parameter, value.strip()))
    return next(iter(found.values())) if len(found) == 1 else None


def _same_value(given: ast.expr, default: ast.expr) -> bool:
    """Equal literals of one type (`True` is not `1`), or the same constant expression (such as `bool`)."""
    try:
        left, right = ast.literal_eval(given), ast.literal_eval(default)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return ast.dump(given) == ast.dump(default)
    return type(left) is type(right) and left == right


def _leaf(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else None


def find_explicit_default(code: str, names: tuple[str, ...], default: NewDefault) -> str | None:
    """Evidence (`line N: api(parameter=value)`) that every call of the changed API in `code` passes `parameter`
    by keyword at the NEW default; None when no call names the API, a call leaves the parameter out or passes another
    value, or the code does not parse.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    wanted = {name.strip("_") for name in names}
    expected = ast.parse(default.value, mode="eval").body
    evidence = []
    for node in ast.walk(tree):
        leaf = _leaf(node.func) if isinstance(node, ast.Call) else None
        if leaf is None or leaf.strip("_") not in wanted:
            continue
        given = next((kw.value for kw in node.keywords if kw.arg == default.parameter), None)
        if given is None or not _same_value(given, expected):
            return None
        evidence.append((node.lineno, f"line {node.lineno}: {leaf}({default.parameter}={ast.unparse(given)})"))
    return "; ".join(text for _, text in sorted(evidence)) if evidence else None


def find_item_explicit_default(code: str, item: dict) -> str | None:
    """`find_explicit_default` for a default_change item's documented parameter; None for any other item."""
    if item["change_type"] != DEFAULT_CHANGE:
        return None
    default = find_documented_default(f"{item['text']}\n{item['doc']}")
    return None if default is None else find_explicit_default(code, gate_names(item).api, default)
