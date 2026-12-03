"""Untrusted side of the sandbox: load the shim, run the candidate, report what its entry point returned.

Runs as a script in a fresh interpreter. It never holds expected values: the parent
sends call arguments, this process answers with plain values, the parent judges.
Everything here is reachable by candidate code and must be treated as compromised;
the guards below narrow what a candidate can do to the host (files, processes,
network, the result channel) and are defence in depth, not a security boundary.

Protocol: one JSON request line on stdin; one `<nonce> <json>` result line on a
duplicate of the original stdout descriptor, after which the process exits at once.
The nonce keeps stray output from passing for the report. It is not a secret the
candidate cannot reach (rebinding this module's `report` hands it over), so the parent
does not treat it as proof of anything.
"""

import builtins
import importlib
import io
import json
import os
import sys
import types
import warnings

import numpy_surface
import wire

try:
    import resource
except ImportError:  # Windows has no resource module; the parent applies a Job Object instead.
    resource = None

MAX_ERROR_CHARS = 300
# Loaded before the audit hook arms: afterwards no module may be imported at all, so
# lazy imports inside the allowed modules must already be satisfied.
SUPPORT_MODULES = ("_strptime", "time", "collections.abc", "json.decoder", "json.encoder", "json.scanner")
# Private modules that C code of the allowed modules imports on first use (see `guarded_import`). Preloaded above, never
# importable by a candidate's own import statement.
C_LAZY_IMPORTS = frozenset({"_strptime", "time"})

REMOVED_BUILTINS = frozenset(
    {
        "breakpoint",
        "compile",
        "copyright",
        "credits",
        "delattr",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "license",
        "locals",
        "open",
        "quit",
        "setattr",
        "vars",
    }
)
DENIED_EVENTS = frozenset(
    {
        "builtins.input",
        "code.__new__",
        "function.__new__",
        "import",
        "open",
        "sys._current_frames",
        "sys._getframe",
        "sys.addaudithook",
        "sys.setprofile",
        "sys.settrace",
    }
)
DENIED_EVENT_PREFIXES = (
    "_posixsubprocess.",
    "_winapi.",
    "cpython.",
    "ctypes.",
    "fcntl.",
    "ftplib.",
    "gc.",
    "http.",
    "marshal.",
    "mmap.",
    "msvcrt.",
    "multiprocessing.",
    "os.",
    "pickle.",
    "pty.",
    "resource.",
    "shutil.",
    "signal.",
    "smtplib.",
    "socket.",
    "sqlite3.",
    "subprocess.",
    "urllib.",
    "webbrowser.",
    "winreg.",
)
# Frame objects lead to every global namespace on the stack, the runner's included.
FRAME_ATTRIBUTES = frozenset({"ag_frame", "cr_frame", "f_back", "gi_frame", "tb_frame"})
# Public helpers that resolve attribute paths or evaluate expressions written inside strings,
# where the AST screen cannot see them (`string.Formatter().get_field("0.__class__", ...)`).
HIDDEN_NAMES = frozenset({"Formatter", "ForwardRef", "attrgetter", "get_type_hints", "methodcaller"})
FACADE_PATCHES = "_FACADE_PATCHES"


class DiscardSink(io.TextIOBase):
    """Stands in for sys.stdout and sys.stderr: candidate output is dropped, not buffered."""

    def write(self, text):
        return len(text)


def apply_posix_limits(memory_bytes, cpu_seconds):
    if resource is None:
        return
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Counts every process of the user, so 0 forbids forking; root is exempt.
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))


def isolate_stdio():
    """Point fds 1 and 2 at the null device and return a private duplicate of the original stdout."""
    result_fd = os.dup(1)
    null_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null_fd, 1)
    os.dup2(null_fd, 2)
    os.close(null_fd)
    sys.stdout = sys.stderr = DiscardSink()
    return result_fd


def preload(allowed_imports, numpy_request):
    """Import everything candidate code may import, then run NumPy's first-use work, before the audit hook arms.

    NumPy lives outside the child's interpreter paths, so its directory is on `sys.path` only while this runs; once
    the hook is armed no import happens at all. Warnings are dropped: writing one imports `linecache` helpers.
    """
    if numpy_request is not None:
        sys.path.insert(0, numpy_request["directory"])
        warnings.simplefilter("ignore")
    for name in (*sorted(allowed_imports - {"lib_api"}), *SUPPORT_MODULES):
        importlib.import_module(name)
    if numpy_request is not None:
        numpy_surface.warm_up(sys.modules[numpy_surface.PACKAGE])
        sys.path.remove(numpy_request["directory"])


def array_types():
    """The NumPy array and scalar types when NumPy was imported, else nothing; their values cross the wire as lists."""
    module = sys.modules.get(numpy_surface.PACKAGE)
    return () if module is None else (module.ndarray, module.generic)


def load_shim(source):
    """Run the trusted, generated shim as `lib_api` before the audit hook arms and return its facade patches.

    An in-place shim maps an allowed module's name to the attributes it adds or
    replaces and those it hides; the real module stays as released, so the
    standard library's own callers of a patched function are unaffected.
    """
    module = types.ModuleType("lib_api")
    exec(compile(source, "lib_api.py", "exec"), module.__dict__)
    sys.modules["lib_api"] = module
    return module.__dict__.get(FACADE_PATCHES, {})


def arm_audit_hook():
    """Deny file, import, process, network and frame-walking events for the rest of the process.

    The policy is bound into the closure now, so rebinding this module's globals
    later changes nothing; hooks cannot be removed once added.
    """
    denied, prefixes, frames = DENIED_EVENTS, DENIED_EVENT_PREFIXES, FRAME_ATTRIBUTES

    def hook(event, args):
        if event in denied or event.startswith(prefixes):
            raise PermissionError(f"sandbox: {event} is not allowed")
        if event == "object.__getattr__" and args[1] in frames:
            raise PermissionError(f"sandbox: {args[1]} is not allowed")
        if event == "object.__setattr__" and args[1] == "__code__":
            raise PermissionError("sandbox: replacing __code__ is not allowed")

    sys.addaudithook(hook)


def build_facades(allowed, patches, allowlists):
    """Return `facade(name)`: a copy of a loaded module holding only its public, non-module-leaking names.

    Allowed modules re-export modules such as `sys` (`typing.sys`, `statistics.sys`);
    a facade drops every module attribute outside the allowlist, and assignments a
    candidate makes to a facade never reach the real module. `patches` (see
    `load_shim`) are applied on top of the copy, and every other public name of
    an allowed module that is a released function a patch replaces (`bisect.bisect`,
    `statistics.bisect_left`) is dropped, so no alias hands back the original.
    A module with an entry in `allowlists` (numpy) exposes only the names listed.
    """
    cache = {}
    released = {
        id(getattr(sys.modules[module], attribute))
        for module, (replaced, hidden) in patches.items()
        for attribute in (*replaced, *hidden)
        if hasattr(sys.modules[module], attribute)
    }

    def facade(name):
        if name in cache:
            return cache[name]
        real = sys.modules[name]
        replaced, hidden = patches.get(name, ({}, ()))
        view = types.ModuleType(name, real.__doc__)
        cache[name] = view
        allowlist = allowlists.get(name)
        for attribute, value in vars(real).items():
            if attribute.startswith("_") or attribute in HIDDEN_NAMES or attribute in hidden or id(value) in released:
                continue
            if allowlist is not None and attribute not in allowlist:
                continue
            if isinstance(value, types.ModuleType):
                target = value.__name__
                if target.partition(".")[0] not in allowed or target not in sys.modules:
                    continue
                value = facade(target)
            setattr(view, attribute, value)
        for attribute, value in replaced.items():
            setattr(view, attribute, value)
        return view

    return facade


def build_namespace(allowed, patches, allowlists):
    facade = build_facades(allowed, patches, allowlists)
    namespace = {"__name__": "candidate"}

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        # CPython's C code imports `_strptime` and `time` for datetime's strptime/strftime/timetuple through
        # PyImport_Import, which calls the running frame's `__import__` (here: this one, with the candidate's namespace
        # as globals and an empty list as fromlist, a shape no import statement produces). It discards the return
        # value and reads `sys.modules`, so the candidate gets no module object back from this branch.
        if globals is namespace and not level and isinstance(fromlist, list) and name in C_LAZY_IMPORTS:
            if name not in sys.modules:
                raise ImportError(f"import of {name!r} is not allowed")
            return None
        root = name.partition(".")[0]
        if level or root not in allowed or name not in sys.modules:
            raise ImportError(f"import of {name!r} is not allowed")
        return facade(name if fromlist else root)

    safe_builtins = {name: value for name, value in vars(builtins).items() if name not in REMOVED_BUILTINS}
    safe_builtins["__import__"] = guarded_import
    namespace["__builtins__"] = safe_builtins
    return namespace


def describe_error(error):
    try:
        text = f"{type(error).__name__}: {error}"
    except BaseException:  # aqg: top-level boundary - a candidate exception's __str__ may raise anything
        text = type(error).__name__
    return text[:MAX_ERROR_CHARS]


def run_calls(solve, calls, result_arrays):
    """One `["ok", value]` or `["error", text]` per call; a raising call does not stop the others."""
    outcomes = []
    for call in calls:
        try:
            outcomes.append(["ok", wire.encode(wire.plainify(solve(*wire.decode(call)), result_arrays))])
        except BaseException as error:  # aqg: top-level boundary - candidate code may raise anything
            outcomes.append(["error", describe_error(error)])
    return outcomes


def execute(request, patches, result_arrays):
    numpy_request = request["numpy"]
    allowlists = {}
    if numpy_request is not None:
        added = patches.get(numpy_surface.PACKAGE, ({}, ()))[0]
        allowlists[numpy_surface.PACKAGE] = frozenset(numpy_request["names"]) | frozenset(added)
    namespace = build_namespace(frozenset(request["allowed_imports"]), patches, allowlists)
    try:
        code = compile(request["candidate"], "candidate.py", "exec")
    except BaseException as error:  # aqg: top-level boundary - reported as a load failure
        return {"status": "load_error", "detail": describe_error(error)}
    arm_audit_hook()
    try:
        exec(code, namespace)
    except BaseException as error:  # aqg: top-level boundary - candidate code may raise anything
        return {"status": "load_error", "detail": describe_error(error)}
    entry_point = request["entry_point"]
    solve = namespace.get(entry_point)
    if not callable(solve):
        return {"status": "no_solve", "detail": f"candidate does not define a callable {entry_point}"}
    return {"status": "ran", "outcomes": run_calls(solve, request["calls"], result_arrays)}


def report(fd, nonce, payload):
    data = memoryview(f"{nonce} {json.dumps(payload)}\n".encode())
    while data:
        data = data[os.write(fd, data) :]


def main():
    request = json.loads(sys.stdin.buffer.readline())
    nonce = request.pop("nonce")
    apply_posix_limits(request["memory_bytes"], request["cpu_seconds"])
    result_fd = isolate_stdio()
    preload(frozenset(request["allowed_imports"]), request["numpy"])
    patches = load_shim(request["shim"])
    try:
        payload = execute(request, patches, array_types())
    except BaseException as error:  # aqg: top-level boundary - e.g. a result that cannot be serialized
        payload = {"status": "load_error", "detail": describe_error(error)}
    report(result_fd, nonce, payload)
    # Skip interpreter shutdown: nothing registered by candidate code gets to run after the report.
    os._exit(0)


if __name__ == "__main__":
    main()
