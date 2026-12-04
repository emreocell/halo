"""AST pre-screen for model-written code, applied before anything is executed.

The screen is an allowlist of imports plus a denylist of names and attributes. It
is a cheap first filter and not a security boundary: Python offers too many ways
to reach an object for a syntactic check to close them all, and the runner's
audit hook and facades are Python-level too. Reward integrity does not rest on it
(expected values never enter the sandbox, and the parent never takes the child's
word for anything), and host isolation at scale comes from the container the large
runs execute in.

Besides names and attributes in code, the screen reads the field names inside
`str.format` / `str.format_map` strings (`"{0.fmean.__globals__}".format(statistics)`
walks attributes at run time with no Attribute node), and reads the other places an AST
carries an attribute or variable name as a plain string: keyword class patterns
(`case object(__globals__=g)`) and the names a pattern binds (`as x`, `*x`,
`**x`). Mapping-pattern keys are values, looked up like any subscript, not attributes.
"""

import ast
import string

from docs_over_priors.harness import numpy_surface, pandas_surface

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

# Modules an item can add to `ALLOWED_IMPORTS` through its suite's `imports`; nothing else is accepted from data.
OPT_IN_IMPORTS = frozenset({numpy_surface.PACKAGE, pandas_surface.PACKAGE})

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

FORMAT_METHODS = frozenset({"format", "format_map"})
# str.format itself refuses a spec nested deeper than this ("Max string recursion exceeded").
MAX_FORMAT_NESTING = 2


def find_violations(source: str, allowed_imports: frozenset[str] = ALLOWED_IMPORTS) -> list[str]:
    """Return a human-readable violation for every banned construct in `source`.

    `allowed_imports` is `ALLOWED_IMPORTS` plus the opt-in modules of the item the source answers.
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
    nodes = list(ast.walk(tree))
    # A format string can reach the call through a variable, so once the module formats at all
    # every string constant is read as a possible format string. A string assembled at run time
    # (("{0." + "__class__}").format(x)) is not seen; it still yields only a string, and the audit hook blocks the rest.
    formats = any(isinstance(node, ast.Attribute) and node.attr in FORMAT_METHODS for node in nodes)
    for node in nodes:
        violations.extend(_check_node(node, allowed_imports))
        if numpy_surface.PACKAGE in allowed_imports:
            violations.extend(_check_numpy(node))
        if pandas_surface.PACKAGE in allowed_imports:
            violations.extend(_check_pandas(node))
        if formats and isinstance(node, ast.Constant) and isinstance(node.value, str):
            violations.extend(_check_format_string(node.value, node))
    return violations


def _check_node(node: ast.AST, allowed_imports: frozenset[str]) -> list[str]:
    if isinstance(node, ast.Import):
        return [v for alias in node.names if (v := _check_module(alias.name, node, allowed_imports))]
    if isinstance(node, ast.ImportFrom):
        return _check_import_from(node, allowed_imports)
    if isinstance(node, ast.Name):
        return _check_name(node.id, node)
    if isinstance(node, ast.Attribute):
        return _check_attribute(node.attr, node)
    if isinstance(node, ast.MatchClass):
        return _check_match_class(node)
    if isinstance(node, ast.MatchAs | ast.MatchStar) and node.name:
        return _check_name(node.name, node)
    if isinstance(node, ast.MatchMapping) and node.rest:
        return _check_name(node.rest, node)
    return []


def _check_format_field(field: str, node: ast.AST) -> list[str]:
    """Apply the attribute rule to `{0.attr[key]}`; a dunder in the argument name or an index is refused too."""
    found: list[str] = []
    for kind, part in _split_format_field(field):
        if kind == "attribute":
            found.extend(_check_attribute(part, node))
        elif "__" in part:
            found.append(f"line {node.lineno}: format field '{field}' is not allowed")
    return found


def _split_format_field(field: str) -> list[tuple[str, str]]:
    """The argument name, `.attribute` and `[index]` parts of a replacement field name, in order."""
    parts: list[tuple[str, str]] = []
    position = 0
    while position < len(field):
        if field[position] == "[":
            end = field.find("]", position)
            end = len(field) if end < 0 else end
            parts.append(("index", field[position + 1 : end]))
            position = end + 1
            continue
        start = position + 1 if field[position] == "." else position
        end = min((i for i in (field.find(".", start), field.find("[", start)) if i >= 0), default=len(field))
        parts.append(("attribute" if field[position] == "." else "name", field[start:end]))
        position = end
    return parts


def _check_format_string(text: str, node: ast.AST) -> list[str]:
    """Format fields whose attribute path breaks the attribute rule are refused; `{0}`, `{0.year}`, `{0[1]}` pass."""
    found: list[str] = []
    pending = [(text, 0)]
    while pending:
        current, depth = pending.pop()
        try:
            parts = list(string.Formatter().parse(current))
        except ValueError:
            continue  # unbalanced braces: str.format raises on it too
        for _literal, field, spec, _conversion in parts:
            if field is not None:
                found.extend(_check_format_field(field, node))
            if spec and "{" in spec and depth < MAX_FORMAT_NESTING:
                pending.append((spec, depth + 1))
            elif spec and "{" in spec:
                found.append(
                    f"line {node.lineno}: format specs nested deeper than {MAX_FORMAT_NESTING} are not allowed"
                )
    return found


def _check_module(name: str, node: ast.AST, allowed_imports: frozenset[str]) -> str:
    root = name.split(".")[0]
    if root in allowed_imports:
        return ""
    return f"line {node.lineno}: import of '{name}' is not allowed"


def _check_import_from(node: ast.ImportFrom, allowed_imports: frozenset[str]) -> list[str]:
    if node.level:
        return [f"line {node.lineno}: relative imports are not allowed"]
    found = [v for v in (_check_module(node.module or "", node, allowed_imports),) if v]
    for alias in node.names:
        if alias.name.startswith("_") or alias.name in BANNED_ATTRIBUTES:
            found.append(f"line {node.lineno}: import of '{alias.name}' is not allowed")
    return found


def _check_match_class(node: ast.MatchClass) -> list[str]:
    """A class pattern reads attributes by name without an Attribute node: `case object(__globals__=g)`.

    Positional sub-patterns read the names in the class's `__match_args__`, which
    candidate code can set to anything (`abc.ABCMeta("C", (), {"__match_args__": ...})`
    plus `register`), and a class name cannot be trusted to be the builtin it spells.
    """
    found = [v for attr in node.kwd_attrs for v in _check_attribute(attr, node)]
    if node.patterns:
        found.append(f"line {node.lineno}: positional class patterns are not allowed, use keyword patterns")
    return found


def _check_name(name: str, node: ast.AST) -> list[str]:
    if name in BANNED_NAMES or name in BANNED_ATTRIBUTES:
        return [f"line {node.lineno}: use of '{name}' is not allowed"]
    if name.startswith("__") and name.endswith("__") and name not in ALLOWED_DUNDERS:
        return [f"line {node.lineno}: use of '{name}' is not allowed"]
    return []


def _check_attribute(attr: str, node: ast.AST) -> list[str]:
    if attr in BANNED_ATTRIBUTES:
        return [f"line {node.lineno}: attribute '{attr}' is not allowed"]
    if attr.startswith("_") and attr not in ALLOWED_DUNDERS:
        return [f"line {node.lineno}: attribute '{attr}' is not allowed"]
    return []


def _check_numpy(node: ast.AST) -> list[str]:
    """The stricter profile of an item that imports numpy.

    Only the top-level module and its allow-listed names; none of the names that reach files or native code through
    an array or a submodule; and no way to give an object an attribute named at run time (`setattr`, `type` with
    three arguments, class statements, metaclass and dataclass constructors), which is how an object would carry
    `__array_interface__`. `getattr`, `setattr`, `delattr` and `vars` are refused for every item already.
    """
    if isinstance(node, ast.Attribute) and node.attr in numpy_surface.BLOCKED_ATTRIBUTES:
        return [f"line {node.lineno}: attribute '{node.attr}' is not allowed"]
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and numpy_surface.PROTOCOL_PREFIX in node.value:
        return [f"line {node.lineno}: strings with '{numpy_surface.PROTOCOL_PREFIX}' are not allowed"]
    if isinstance(node, ast.ClassDef):
        return [f"line {node.lineno}: class statements are not allowed"]
    if isinstance(node, ast.Name) and node.id in numpy_surface.DYNAMIC_ATTRIBUTE_NAMES:
        return [f"line {node.lineno}: use of '{node.id}' is not allowed"]
    if isinstance(node, ast.Import):
        return [
            f"line {node.lineno}: import of '{alias.name}' is not allowed"
            for alias in node.names
            if alias.name.startswith(f"{numpy_surface.PACKAGE}.")
            or alias.name.split(".")[0] in numpy_surface.DYNAMIC_ATTRIBUTE_MODULES
        ]
    if isinstance(node, ast.ImportFrom):
        root = (node.module or "").split(".")[0]
        if root in numpy_surface.DYNAMIC_ATTRIBUTE_MODULES:
            return [f"line {node.lineno}: import from '{node.module}' is not allowed"]
        if root == numpy_surface.PACKAGE:
            return [
                f"line {node.lineno}: import of '{node.module}.{alias.name}' is not allowed"
                for alias in node.names
                if node.module != numpy_surface.PACKAGE or alias.name not in numpy_surface.ALLOWED_NAMES
            ]
    return []


def _is_blocked_pandas_name(name: str) -> bool:
    return name in pandas_surface.BLOCKED_ATTRIBUTES or name.startswith(pandas_surface.BLOCKED_PREFIX)


def _check_pandas(node: ast.AST) -> list[str]:
    """The profile of an item that imports pandas, on top of the numpy one (pandas items import both).

    Only the top-level module and its allow-listed names; none of the names of the removed I/O, evaluation and
    plotting methods, of the modules the facade leaves out, or of the methods that run a supplied function, whether
    as an attribute or as a string a dispatching method would resolve (`agg("query")`).
    """
    if isinstance(node, ast.Attribute) and _is_blocked_pandas_name(node.attr):
        return [f"line {node.lineno}: attribute '{node.attr}' is not allowed"]
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and _is_blocked_pandas_name(node.value):
        return [f"line {node.lineno}: the string '{node.value}' is not allowed"]
    if isinstance(node, ast.Import):
        return [
            f"line {node.lineno}: import of '{alias.name}' is not allowed"
            for alias in node.names
            if alias.name.startswith(f"{pandas_surface.PACKAGE}.")
        ]
    if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == pandas_surface.PACKAGE:
        return [
            f"line {node.lineno}: import of '{node.module}.{alias.name}' is not allowed"
            for alias in node.names
            if node.module != pandas_surface.PACKAGE or alias.name not in pandas_surface.ALLOWED_NAMES
        ]
    return []
