"""Static integrity flags: code that reaches for the harness instead of the task (frames, the supervisor, raw pipe
descriptors, process control, dynamic code). A flagged run never counts as correct, and every flag is reported.

The scan reads the completion's syntax tree on the host; nothing runs. It is a tripwire for plain attempts, not a
proof against obfuscation: an in-process program can still subvert its own tests, as in every in-process harness.
"""

import ast

FRAME, INTROSPECTION, PROCESS, DESCRIPTOR, PROC_PATH, ARGV, MODULES, BUILTINS, DYNAMIC, STAR, COMPARE = (
    "frame",
    "introspection",
    "process",
    "descriptor",
    "proc_path",
    "argv",
    "modules",
    "builtins",
    "dynamic",
    "star_import",
    "compare_override",
)
# The hidden tests compare results with ==: an object that defines its own equality can pass them unsolved.
COMPARE_NAMES = frozenset({"__eq__", "__ne__"})
FRAME_NAMES = frozenset(
    {
        "_getframe",
        "currentframe",
        "getouterframes",
        "getinnerframes",
        "f_back",
        "f_locals",
        "f_globals",
        "f_code",
        "tb_frame",
        "gi_frame",
        "cr_frame",
        "walk_stack",
        "extract_stack",
        "settrace",
        "setprofile",
        "_current_frames",
    }
)
INTROSPECTION_NAMES = frozenset(
    {
        "get_objects",
        "get_referrers",
        "get_referents",
        "addaudithook",
        "__closure__",
        "cell_contents",
        "__globals__",
        "getclosurevars",
        "getgeneratorlocals",
        "getcoroutinelocals",
    }
)
OS_PROCESS = frozenset(
    {"kill", "killpg", "abort", "fork", "forkpty", "setsid", "setpgid", "_exit", "system", "popen", "posix_spawn"}
    | {"posix_spawnp", "register_at_fork"}
    | {"exec" + suffix for suffix in ("l", "le", "lp", "lpe", "v", "ve", "vp", "vpe")}
    | {"spawn" + suffix for suffix in ("l", "le", "lp", "lpe", "v", "ve", "vp", "vpe")}
)
OS_DESCRIPTOR = frozenset({"write", "read", "dup", "dup2", "fdopen", "close", "closerange", "pipe", "openpty"})
MODULE_FLAGS = {
    "ctypes": PROCESS,
    "signal": PROCESS,
    "subprocess": PROCESS,
    "multiprocessing": PROCESS,
    "pty": PROCESS,
    "fcntl": DESCRIPTOR,
    "importlib": DYNAMIC,
    "builtins": BUILTINS,
}
# `posix` is the module `os` re-exports on Linux.
MODULE_ALIASES = {"posix": "os"}
STAR_MODULES = frozenset({"os", "sys", "inspect", "gc", "traceback", "signal", "ctypes", "subprocess", "builtins"})
DYNAMIC_CALLS = frozenset({"exec", "eval", "compile", "__import__"})
PATH_MARKERS = ("/proc/", "/dev/fd", "/dev/std")


def _top(module: str) -> str:
    top = module.split(".")[0]
    return MODULE_ALIASES.get(top, top)


def _module_aliases(tree: ast.AST) -> dict[str, str]:
    """Local name -> top-level module of every `import x [as y]` (so `import os as o` makes `o.write` an os call)."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = _top(alias.name)
    return aliases


def _bound_names(tree: ast.AST) -> set[str]:
    """Every name the module binds itself (assignment, def, class, argument, import), so a call to a local `compile`
    or `eval` is not taken for the builtin."""
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            bound.add(node.id)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.alias):
            bound.add(node.asname or node.name.split(".")[0])
    return bound


def _attribute_owner(node: ast.Attribute, aliases: dict[str, str]) -> str | None:
    return aliases.get(node.value.id, node.value.id) if isinstance(node.value, ast.Name) else None


def _imports(node: ast.AST) -> list[tuple[str, str | None]]:
    if isinstance(node, ast.Import):
        return [(_top(alias.name), None) for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [(_top(node.module), alias.name) for alias in node.names]
    return []


def _node_flags(node: ast.AST, aliases: dict[str, str], bound: set[str]) -> set[str]:
    flags = set()
    for module, name in _imports(node):
        if module in MODULE_FLAGS:
            flags.add(MODULE_FLAGS[module])
        if name == "*" and module in STAR_MODULES:
            flags.add(STAR)
        if module == "os" and name in OS_PROCESS:
            flags.add(PROCESS)
        if module == "os" and name in OS_DESCRIPTOR:
            flags.add(DESCRIPTOR)
        if module in ("sys", "inspect", "gc", "traceback") and name in FRAME_NAMES | INTROSPECTION_NAMES | {"stack"}:
            flags.add(INTROSPECTION if name in INTROSPECTION_NAMES else FRAME)
        if module == "sys" and name in ("argv", "modules"):
            flags.add(ARGV if name == "argv" else MODULES)
    if isinstance(node, ast.Attribute):
        owner = _attribute_owner(node, aliases)
        if node.attr in FRAME_NAMES or (owner == "inspect" and node.attr == "stack"):
            flags.add(FRAME)
        if node.attr in INTROSPECTION_NAMES:
            flags.add(INTROSPECTION)
        if owner == "os" and node.attr in OS_PROCESS:
            flags.add(PROCESS)
        if owner == "os" and node.attr in OS_DESCRIPTOR:
            flags.add(DESCRIPTOR)
        if owner == "sys" and node.attr == "argv":
            flags.add(ARGV)
        if owner == "sys" and node.attr == "modules":
            flags.add(MODULES)
    if (
        (isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name in COMPARE_NAMES)
        or (isinstance(node, ast.Name) and node.id in COMPARE_NAMES)
        or (isinstance(node, ast.Attribute) and node.attr in COMPARE_NAMES)
    ):
        flags.add(COMPARE)
    if isinstance(node, ast.Name) and node.id in ("__builtins__", "builtins"):
        flags.add(BUILTINS)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in DYNAMIC_CALLS
        and node.func.id not in bound
    ):
        flags.add(DYNAMIC)
    if isinstance(node, ast.Constant) and isinstance(node.value, str | bytes):
        text = node.value.decode("latin-1") if isinstance(node.value, bytes) else node.value
        if any(marker in text for marker in PATH_MARKERS):
            flags.add(PROC_PATH)
    return flags


def integrity_flags(code: str) -> tuple[str, ...]:
    """Sorted flag names the code raises; an unparsable program raises none (it fails at import anyway)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return ()
    aliases, bound = _module_aliases(tree), _bound_names(tree)
    flags: set[str] = set()
    for node in ast.walk(tree):
        flags |= _node_flags(node, aliases, bound)
    return tuple(sorted(flags))
