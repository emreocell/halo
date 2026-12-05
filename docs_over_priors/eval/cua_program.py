"""Run and decode a CodeUpdateArena program in a resource-limited child.

The update, solution and tests share a namespace. Use a container for isolation. The child compiles and fingerprints
the tests and drops the request before the solution runs, then checks by identity that the test functions it calls are
the compiled ones and that no hook, no change to the builtins, the namespace's builtins or its own globals appeared. It
encodes the report before its last check, with the garbage collector off, and keeps the candidate's objects alive until
it exits, so no finalizer runs after that check. The parent checks the reported test names and fingerprint against the
tests it sent. These checks catch tampering that leaves a trace; they are not a security boundary. Code that can
introspect frames or closures in this process can still swap what the checks compare against, or read the nonce and
forge a whole report (the name and fingerprint checks then only stop careless forgeries); the static screen in
`code_update_arena` refuses those primitives, and the container is the boundary.
"""

import ast
import builtins
import gc
import hashlib
import importlib
import json
import math
import os
import secrets
import socket
import sys
import tempfile
import types
from dataclasses import dataclass
from itertools import chain
from json.encoder import encode_basestring_ascii
from pathlib import Path

from docs_over_priors.harness.containment import IS_WINDOWS, run_contained_process, unframe_result
from docs_over_priors.harness.environment import build_untrusted_environment
from docs_over_priors.harness.numpy_surface import THREAD_ENVIRONMENT

try:
    import resource
except ImportError:  # Windows has no resource module; the parent applies a Job Object instead.
    resource = None

MEMORY_BYTES = 8 * 1024**3
FILE_BYTES = 16 * 1024**2
MAX_STDERR_BYTES = 4096
MAX_DETAIL_CHARS = 300

RAN = "ran"
STAGE_ERROR = "stage_error"
INTEGRITY_ERROR = "integrity_error"
INTEGRITY_STAGE = "integrity"
PROGRAM_FIELDS = ("imports", "implementation", "api_path", "solution", "unit_tests", "patched")
CHECK_REPLACED = "the integrity check was replaced"
# Bound at import, before any candidate code: rebinding `sys.gettrace` or `sys.monitoring.get_tool` cannot hide a hook.
HOOK_READERS = (sys.gettrace, sys.getprofile)
MONITORING_TOOL = getattr(getattr(sys, "monitoring", None), "get_tool", None)
GC_CALLBACKS = gc.callbacks
CHILD_COMMAND = (
    "import sys; sys.path.insert(0, {root!r}); from docs_over_priors.eval.cua_program import run_child; run_child()"
)


@dataclass(frozen=True)
class ProgramLimits:
    timeout_seconds: float
    memory_bytes: int = MEMORY_BYTES

    @property
    def cpu_seconds(self) -> int:
        return math.ceil(self.timeout_seconds) + 1


@dataclass(frozen=True)
class ProgramRun:
    """`status` is `ran` (stage `done`), `stage_error` (a stage raised), `integrity_error` (the tests that ran are not
    the ones sent, or the scorer was tampered with), `timeout`, `output_overflow` or `crashed`."""

    status: str
    stage: str
    tests: tuple[tuple[str, bool], ...]
    detail: str

    @property
    def all_passed(self) -> bool:
        return self.status == RAN and bool(self.tests) and all(passed for _, passed in self.tests)

    @property
    def reached_verdict(self) -> bool:
        """False for a timeout, a crash, an output overflow or an integrity error: the run says nothing about the API."""
        return self.status in (RAN, STAGE_ERROR)


def run_child() -> None:
    """Run one request from stdin and write its report on the result fd."""
    request = json.loads(sys.stdin.buffer.readline())
    nonce = request.pop("nonce")
    memory_bytes, cpu_seconds = request.pop("memory_bytes"), request.pop("cpu_seconds")
    program = tuple(request.pop(field) for field in PROGRAM_FIELDS)
    request.clear()
    del request
    # Bound before candidate code runs: rebinding `json.dumps`, `os.write` or this module's names cannot reroute it.
    write, leave, encode, escape = os.write, os._exit, encode_report, encode_basestring_ascii
    encode_code = encode.__code__
    apply_limits(memory_bytes, cpu_seconds)
    result_fd = isolate_stdio()
    block_network()
    kept = []  # the candidate's namespace, alive until the exit, so none of its finalizers runs after the last check
    try:
        report, namespace = execute_program(*program)
        kept.append(namespace)
    except BaseException as error:  # aqg: top-level boundary - the child must always send a report
        encode.__code__ = encode_code
        report = encode({"stage": "child", "tests": (), "error": type(error).__name__}, escape)
    data = memoryview(f"{nonce} {report}\n".encode())
    while data:
        data = data[write(result_fd, data) :]
    # No interpreter shutdown: thread pools and atexit hooks of the libraries under test must not hold the exit.
    leave(0)


def encode_report(payload: dict, escape: types.BuiltinFunctionType) -> str:
    """The report as JSON, escaped by the C string encoder alone, so a rebound `json.dumps` never sees it."""
    tests = ", ".join(
        f"[{escape(name)}, {'true' if passed is True else 'false'}, {escape(error)}]"
        for name, passed, error in payload["tests"]
    )
    fields = [f'"stage": {escape(payload["stage"])}', f'"tests": [{tests}]', f'"error": {escape(payload["error"])}']
    if "tests_sha256" in payload:
        fields.append(f'"tests_sha256": {escape(payload["tests_sha256"])}')
    return "{" + ", ".join(fields) + "}"


def apply_limits(memory_bytes: int, cpu_seconds: int) -> None:
    if resource is None:
        return
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_BYTES, FILE_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Counts every task of the user, threads included, so 0 forbids forking and threads alike; root is exempt.
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))


def isolate_stdio() -> int:
    """Send fds 1 and 2 to the null device and return a private duplicate of the original stdout."""
    result_fd = os.dup(1)
    null_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null_fd, 1)
    os.dup2(null_fd, 2)
    os.close(null_fd)
    sys.stdout = sys.stderr = open(os.devnull, "w")  # noqa: SIM115 - lives as long as the process
    return result_fd


def block_network() -> None:
    def refuse(*_args, **_kwargs):
        raise OSError("network access is disabled")

    socket.socket.connect = socket.socket.connect_ex = refuse
    socket.create_connection = socket.getaddrinfo = refuse


def describe_error(error: BaseException) -> str:
    try:
        text = f"{type(error).__name__}: {error}"
    except BaseException:  # Exception stringification can run candidate code.
        text = type(error).__name__
    return text[:MAX_DETAIL_CHARS]


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_names(unit_tests: str) -> tuple[str, ...]:
    """The top-level test functions of `unit_tests`, in order; raises if it does not parse."""
    return tuple(
        node.name
        for node in ast.parse(unit_tests).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test")
    )


def scorer_state(module: dict) -> tuple:
    """What the child relies on once candidate code has run, flat, for a comparison by identity: the builtins, this
    module's globals and the code of its functions, the hook setters and readers of `sys`, and the collector's
    callbacks."""
    return (
        *chain.from_iterable(builtins.__dict__.items()),
        *chain.from_iterable(module.items()),
        *(value.__code__ for value in module.values() if isinstance(value, types.FunctionType)),
        sys.gettrace, sys.getprofile, sys.settrace, sys.setprofile, getattr(sys, "monitoring", None),
        *GC_CALLBACKS,
    )  # fmt: skip


def find_tampering(module: dict, trusted: tuple, namespace: dict, namespace_builtins: object) -> str:
    """Why the run can no longer be trusted, or an empty string. Compares by identity, so no `__eq__` of the
    candidate's runs."""
    state = scorer_state(module)
    if len(state) != len(trusted) or any(now is not then for now, then in zip(state, trusted, strict=True)):
        return "the builtins, the scorer's globals or the hooks of sys changed"
    if namespace.get("__builtins__") is not namespace_builtins:
        return "the namespace's builtins were replaced"
    if any(read() is not None for read in HOOK_READERS):
        return "a trace or profile hook was installed"
    if MONITORING_TOOL is not None and any(MONITORING_TOOL(tool) is not None for tool in range(6)):
        return "a sys.monitoring tool was registered"
    return ""


def execute_program(
    imports: str, implementation: str, api_path: str, solution: str, unit_tests: str, patched: bool
) -> tuple[str, dict]:
    """Run imports, the update, an optional patch, the solution and the tests in one namespace, stage by stage, and
    return the encoded report and the namespace (to keep alive until the exit).

    The tests are compiled and fingerprinted before any stage runs. A test function that is not the compiled one, a
    hook, or a change to the builtins or the scorer's globals ends the run in stage `integrity`. The checks run as
    plain code of this frame, not in a closure whose cells a frame walk could rewrite."""
    encode, escape, describe, check = encode_report, encode_basestring_ascii, describe_error, find_tampering
    encode_code, check_code, disable_collector, function_type = (
        encode.__code__,
        check.__code__,
        gc.disable,
        types.FunctionType,
    )
    tests_sha256 = fingerprint(unit_tests)
    try:
        tests_code, tests_error = compile(unit_tests, "<tests>", "exec"), None
        names = test_names(unit_tests)
    # aqg: top-level boundary - an unparsable test is raised again at the tests stage, where it always failed.
    except BaseException as error:
        tests_code, tests_error, names = None, error, ()
    del unit_tests
    # Tuples, not a dict: candidate code that reaches this frame's objects through the collector cannot rewrite them.
    expected = tuple(
        (
            name,
            tuple(code for code in tests_code.co_consts if isinstance(code, types.CodeType) and code.co_name == name),
        )
        for name in names
    )
    namespace: dict = {"__name__": "cua_program"}
    module = globals()
    stage = "imports"
    try:
        exec(compile(imports, "<imports>", "exec"), namespace)
        stage = "implementation"
        exec(compile(implementation, "<implementation>", "exec"), namespace)
        if patched:
            stage = "patch"
            patch_library(namespace, implementation, api_path)
        trusted, namespace_builtins, compiled = scorer_state(module), namespace.get("__builtins__"), tests_code
        stage = "solution"
        exec(compile(solution, "<solution>", "exec"), namespace)
        stage = "tests"
        if tests_error is not None:
            raise tests_error
        breach = (
            CHECK_REPLACED
            if check.__code__ is not check_code
            else check(module, trusted, namespace, namespace_builtins)
        )
        breach = breach or ("the compiled tests were replaced" if tests_code is not compiled else "")
        if not breach:
            exec(compiled, namespace)
        outcomes = ()
        for name, codes in expected:
            function = namespace.get(name)
            breach = breach or (
                CHECK_REPLACED
                if check.__code__ is not check_code
                else check(module, trusted, namespace, namespace_builtins)
            )
            if not breach and (
                type(function) is not function_type or all(function.__code__ is not code for code in codes)
            ):
                breach = f"test function {name} is not the compiled one"
            if breach:
                break
            try:
                function()
                outcomes += ((name, True, ""),)
            except BaseException as error:  # aqg: top-level boundary - a failing test is its outcome
                outcomes += ((name, False, describe(error)),)
        # Nothing of the candidate may run from here on: no collection (finalizers, gc callbacks) and an encoded report.
        disable_collector()
        encode.__code__ = encode_code
        report = encode({"stage": "done", "tests": outcomes, "error": "", "tests_sha256": tests_sha256}, escape)
        breach = breach or (
            CHECK_REPLACED
            if check.__code__ is not check_code
            else check(module, trusted, namespace, namespace_builtins)
        )
        if breach:
            report = encode(
                {"stage": INTEGRITY_STAGE, "tests": (), "error": breach, "tests_sha256": tests_sha256}, escape
            )
    except BaseException as error:  # aqg: top-level boundary - candidate code can raise SystemExit before a report.
        disable_collector()
        encode.__code__ = encode_code
        report = encode({"stage": stage, "tests": (), "error": describe(error), "tests_sha256": tests_sha256}, escape)
    return report, namespace


def patch_library(namespace: dict, implementation: str, api_path: str) -> None:
    """Install the update's function at `api_path`; an update that renames the function lands under its own name."""
    defined = [node.name for node in ast.parse(implementation).body if isinstance(node, ast.FunctionDef)]
    if not defined:
        raise ValueError("the update defines no function")
    *parents, attribute = api_path.split(".")
    owner = importlib.import_module(parents[0])
    for part in parents[1:]:
        owner = getattr(owner, part)
    name = attribute if attribute in defined else defined[-1]
    setattr(owner, name, namespace[name])


def default_interpreter() -> str:
    # A Windows venv's python.exe is a launcher that starts the real interpreter as a second process, which the
    # Job Object's process cap would refuse.
    return sys._base_executable if IS_WINDOWS else sys.executable


def child_environment(workdir: str) -> dict[str, str]:
    """No inherited variable except the dynamic-loader path; one thread per math library, since the child may start
    none (`apply_limits`); no GPU. Built through `build_untrusted_environment`, so no credential of the parent reaches
    the program."""
    environment = {
        "PYTHONHASHSEED": "0",
        "PYTHONUTF8": "1",
        "TMPDIR": workdir,
        "TEMP": workdir,
        "TMP": workdir,
        **THREAD_ENVIRONMENT,
        "CUDA_VISIBLE_DEVICES": "",
    }
    if IS_WINDOWS:
        environment["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        return build_untrusted_environment(environment)
    return build_untrusted_environment(environment, inherited=("LD_LIBRARY_PATH",))


def _decode(stdout: bytes, stderr: bytes, nonce: str, unit_tests: str) -> ProgramRun:
    """The child's report, checked against the tests this process sent: a report of other tests, or of fewer or
    more of them, is an integrity error, never a verdict."""
    try:
        payload = json.loads(unframe_result(stdout, nonce, "child"))
        tests = tuple((str(name), bool(passed)) for name, passed, _ in payload["tests"])
        failure = next((f"{name}: {error}" for name, passed, error in payload["tests"] if not passed), "")
        stage, error, sha = str(payload["stage"]), str(payload["error"]), payload.get("tests_sha256")
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        tail = stderr.decode("utf-8", "replace").strip()[-MAX_DETAIL_CHARS:]
        return ProgramRun("crashed", "", (), f"{type(error).__name__}: {error}; {tail}"[:MAX_DETAIL_CHARS])
    if stage == INTEGRITY_STAGE:
        return ProgramRun(INTEGRITY_ERROR, stage, (), error[:MAX_DETAIL_CHARS])
    if sha is not None and sha != fingerprint(unit_tests):
        return ProgramRun(INTEGRITY_ERROR, INTEGRITY_STAGE, (), "the child ran other tests than the ones sent")
    if stage != "done":
        return ProgramRun(STAGE_ERROR, stage, (), error[:MAX_DETAIL_CHARS])
    try:
        expected = test_names(unit_tests)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        expected = None
    if sha is None or tuple(name for name, _ in tests) != expected:
        return ProgramRun(INTEGRITY_ERROR, INTEGRITY_STAGE, (), "the report does not name the tests that were sent")
    return ProgramRun(RAN, "done", tests, failure[:MAX_DETAIL_CHARS])


def run_program(
    program: dict,
    limits: ProgramLimits,
    python: str | None,
    *,
    max_result_bytes: int,
) -> ProgramRun:
    """Execute a program in a fresh interpreter and decode its report."""
    nonce = secrets.token_hex(16)
    request = {
        "nonce": nonce,
        **program,
        "memory_bytes": limits.memory_bytes,
        "cpu_seconds": limits.cpu_seconds,
    }
    root = Path(__file__).resolve().parents[2]
    command = [python or default_interpreter(), "-I", "-B", "-c", CHILD_COMMAND.format(root=str(root))]
    with tempfile.TemporaryDirectory(prefix="dop-cua-", ignore_cleanup_errors=True) as workdir:
        output = run_contained_process(
            command,
            (json.dumps(request) + "\n").encode("utf-8"),
            cwd=workdir,
            env=child_environment(workdir),
            memory_bytes=limits.memory_bytes,
            cpu_seconds=limits.cpu_seconds,
            timeout_seconds=limits.timeout_seconds,
            max_stdout_bytes=max_result_bytes,
            max_stderr_bytes=MAX_STDERR_BYTES,
        )
    if output.outcome == "overflow":
        return ProgramRun("output_overflow", "", (), "output_overflow")
    if output.outcome == "timeout":
        return ProgramRun("timeout", "", (), f"no result within {limits.timeout_seconds}s")
    if output.outcome == "undrained":
        return ProgramRun("crashed", "", (), "crashed")
    return _decode(output.stdout, output.stderr, nonce, program["unit_tests"])
