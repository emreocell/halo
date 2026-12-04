"""The version-sniff screen: answer code that reads the library or Python version, or probes for the changed API.

Such code can fail OLD on purpose and pass the fail-OLD gate without relying on the change. Findings, strongest first:
a version read, a feature probe (`hasattr`/`getattr` with a default naming the changed API, `inspect.signature` of
it), and a use of the changed API inside a try/except that would swallow its absence.
"""

import ast
from dataclasses import dataclass

from docs_over_priors.realchange.strict_gate import calls_changed

VERSION_READ = "version_read"
FEATURE_PROBE = "feature_probe"
GUARDED_USE = "guarded_use"
# Strongest first: a screen at one kind drops every finding of that kind or a stronger one.
SNIFF_KINDS = (VERSION_READ, FEATURE_PROBE, GUARDED_USE)
# Dotted names whose read or call is a version read, each matched with any attribute below it.
VERSION_NAMES = (
    "sys.version_info",
    "sys.version",
    "sys.hexversion",
    "platform.python_version",
    "platform.python_version_tuple",
    "numpy.version",
    "numpy.lib.NumpyVersion",
    "importlib.metadata.version",
    "importlib_metadata.version",
    "pkg_resources.get_distribution",
    "pkg_resources.require",
    "pkg_resources.parse_version",
    "packaging.version",
    "distutils.version",
)
VERSION_ATTRIBUTE = "__version__"
SIGNATURE_PROBES = ("inspect.signature", "inspect.getfullargspec")
# Exception classes whose handler turns a use of the changed API into a probe of the installed version.
PROBE_EXCEPTIONS = frozenset(
    {"TypeError", "AttributeError", "ImportError", "ModuleNotFoundError", "NameError", "ValueError", "Exception",
     "BaseException"}
)  # fmt: skip


@dataclass(frozen=True)
class VersionSniff:
    """One finding of kind `kind` (one of `SNIFF_KINDS`) at a line of the answer code."""

    line: int
    kind: str
    what: str

    def __str__(self) -> str:
        return f"line {self.line}: {self.what}"


def _aliases(tree: ast.AST) -> dict[str, str]:
    """Local name -> the dotted name an import anywhere in the code binds it to."""
    bound = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                bound[alias.asname or top] = alias.name if alias.asname else top
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                bound[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return bound


def _dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """The dotted name an expression of names and attributes spells, imports resolved, or None."""
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value, aliases)
        return None if base is None else f"{base}.{node.attr}"
    return None


def _version_name(dotted: str) -> str | None:
    """The version source a dotted name reads (`VERSION_NAMES` or a `__version__`), or None."""
    if dotted.rsplit(".", 1)[-1] == VERSION_ATTRIBUTE:
        return dotted
    return next((name for name in VERSION_NAMES if dotted == name or dotted.startswith(f"{name}.")), None)


def _caught(handler: ast.ExceptHandler, aliases: dict[str, str]) -> str | None:
    """The probe exception a handler catches ("bare" for `except:`), or None."""
    if handler.type is None:
        return "bare"
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    for node in types:
        name = _dotted(node, aliases)
        if name is not None and name.rsplit(".", 1)[-1] in PROBE_EXCEPTIONS:
            return name.rsplit(".", 1)[-1]
    return None


def _probed_name(call: ast.Call) -> str | None:
    """The attribute a `hasattr(obj, "name")` or `getattr(obj, "name", default)` call tests, or None."""
    arity = {"hasattr": 2, "getattr": 3}.get(call.func.id) if isinstance(call.func, ast.Name) else None
    if arity is None or len(call.args) != arity:
        return None
    name = call.args[1]
    return name.value if isinstance(name, ast.Constant) and isinstance(name.value, str) else None


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def version_sniffs(code: str, names: tuple[str, ...]) -> list[VersionSniff]:
    """Every version read and probe of the changed API (`names`: its leaf names) in `code`, in line order.

    Code that does not parse yields nothing: it cannot pass the item's tests either. A dunder attribute probe (such as
    `hasattr(f, "__final__")`) reads what the change sets, not whether the API exists, so it is no probe.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    aliases = _aliases(tree)
    wanted = tuple(dict.fromkeys(name.strip("_") for name in names))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute | ast.Name) and isinstance(node.ctx, ast.Load):
            dotted = _dotted(node, aliases)
            read = None if dotted is None else _version_name(dotted)
            if read is not None:
                found.add(VersionSniff(node.lineno, VERSION_READ, f"reads {read}"))
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                read = _version_name(f"{node.module}.{alias.name}")
                if read is not None:
                    found.add(VersionSniff(node.lineno, VERSION_READ, f"imports {read}"))
        elif isinstance(node, ast.Call):
            probed = _probed_name(node)
            if probed == VERSION_ATTRIBUTE:
                found.add(VersionSniff(node.lineno, VERSION_READ, f"{node.func.id}(..., {probed!r})"))
            elif probed is not None and not _is_dunder(probed) and probed.strip("_") in wanted:
                found.add(VersionSniff(node.lineno, FEATURE_PROBE, f"{node.func.id}(..., {probed!r})"))
            probe = _dotted(node.func, aliases)
            target = _dotted(node.args[0], aliases) if node.args and probe in SIGNATURE_PROBES else None
            if target is not None and target.rsplit(".", 1)[-1].strip("_") in wanted:
                found.add(VersionSniff(node.lineno, FEATURE_PROBE, f"{probe}({target})"))
        elif isinstance(node, ast.Try | ast.TryStar) and wanted:
            used = calls_changed(ast.unparse(ast.Module(node.body, [])), wanted)
            caught = next((c for c in (_caught(h, aliases) for h in node.handlers) if c is not None), None)
            if used is not None and caught is not None:
                found.add(VersionSniff(node.lineno, GUARDED_USE, f"try/except {caught} around {used}"))
    return sorted(found, key=lambda sniff: (sniff.line, SNIFF_KINDS.index(sniff.kind), sniff.what))


def screened_out(sniffs: list[VersionSniff], level: str) -> bool:
    """Whether a screen at `level` (one of `SNIFF_KINDS`) drops an answer with these findings."""
    return any(SNIFF_KINDS.index(sniff.kind) <= SNIFF_KINDS.index(level) for sniff in sniffs)
