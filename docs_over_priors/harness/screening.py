"""AST pre-screen for model-written code, applied before anything is executed.

The screen is an allowlist of imports plus a denylist of names and attributes. It
is a cheap first filter and not a security boundary: Python offers too many ways
to reach an object for a syntactic check to close them all. Reward integrity does
not rest on it (expected values never enter the sandbox), and host isolation at
scale comes from the container the large runs execute in.
"""

import ast

MAX_SOURCE_CHARS = 20_000

# Pure, side-effect-free modules the documented tasks can reasonably need. At run
# time a candidate sees each one through a facade that drops every re-exported module
# outside this set (`typing.sys`, `statistics.random`); `contextlib` is left out
# because its whole purpose is wrapping process state (stdout, cwd).
ALLOWED_IMPORTS = frozenset(
    {
        "__future__",
        "abc",
        "array",
        "bisect",
        "calendar",
        "collections",
        "copy",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "lib_api",
        "math",
        "numbers",
        "operator",
        "re",
        "statistics",
        "string",
        "textwrap",
        "typing",
        "unicodedata",
    }
)

BANNED_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "open",
        "quit",
        "setattr",
        "vars",
    }
)

# attrgetter, methodcaller, Formatter.get_field/vformat and get_type_hints/ForwardRef
# resolve attribute paths or evaluate expressions held in strings at run time, which
# sidesteps the underscore rule below; the rest name the usual routes to process
# state and frames.
BANNED_ATTRIBUTES = frozenset(
    {
        "ForwardRef",
        "Formatter",
        "attrgetter",
        "builtins",
        "environ",
        "f_back",
        "f_globals",
        "f_locals",
        "get_field",
        "get_type_hints",
        "gi_frame",
        "methodcaller",
        "modules",
        "open",
        "os",
        "popen",
        "sys",
        "system",
        "tb_frame",
        "vformat",
        "write",
    }
)

ALLOWED_DUNDERS = frozenset({"__init__", "__name__"})


def find_violations(source: str) -> list[str]:
    """Return a human-readable violation for every banned construct in `source`.

    Raises SyntaxError when the source does not parse and ValueError when it is
    over `MAX_SOURCE_CHARS` or nested too deeply for the parser.
    """
    if len(source) > MAX_SOURCE_CHARS:
        raise ValueError(f"source is longer than {MAX_SOURCE_CHARS} characters")
    try:
        tree = ast.parse(source)
    except (RecursionError, MemoryError) as error:
        raise ValueError("source is nested too deeply to analyze") from error
    violations: list[str] = []
    # ast.walk is iterative, so the walk itself cannot exhaust the stack on a tree the parser accepted.
    for node in ast.walk(tree):
        violations.extend(_check_node(node))
    return violations


def _check_node(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [v for alias in node.names if (v := _check_module(alias.name, node))]
    if isinstance(node, ast.ImportFrom):
        return _check_import_from(node)
    if isinstance(node, ast.Name):
        return _check_name(node)
    if isinstance(node, ast.Attribute):
        return _check_attribute(node)
    return []


def _check_module(name: str, node: ast.AST) -> str:
    root = name.split(".")[0]
    if root in ALLOWED_IMPORTS:
        return ""
    return f"line {node.lineno}: import of '{name}' is not allowed"


def _check_import_from(node: ast.ImportFrom) -> list[str]:
    if node.level:
        return [f"line {node.lineno}: relative imports are not allowed"]
    found = [v for v in (_check_module(node.module or "", node),) if v]
    for alias in node.names:
        if alias.name.startswith("_") or alias.name in BANNED_ATTRIBUTES:
            found.append(f"line {node.lineno}: import of '{alias.name}' is not allowed")
    return found


def _check_name(node: ast.Name) -> list[str]:
    name = node.id
    if name in BANNED_NAMES or name in BANNED_ATTRIBUTES:
        return [f"line {node.lineno}: use of '{name}' is not allowed"]
    if name.startswith("__") and name.endswith("__") and name not in ALLOWED_DUNDERS:
        return [f"line {node.lineno}: use of '{name}' is not allowed"]
    return []


def _check_attribute(node: ast.Attribute) -> list[str]:
    attr = node.attr
    if attr in BANNED_ATTRIBUTES:
        return [f"line {node.lineno}: attribute '{attr}' is not allowed"]
    if attr.startswith("_") and attr not in ALLOWED_DUNDERS:
        return [f"line {node.lineno}: attribute '{attr}' is not allowed"]
    return []
