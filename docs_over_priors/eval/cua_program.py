"""Run and decode a CodeUpdateArena program in a resource-limited child.

The update, solution and tests share a namespace. Use a container for isolation.
"""

import ast
import importlib
import json
import math
import os
import secrets
import socket
import sys
import tempfile
from dataclasses import dataclass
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
    """`status` is `ran` (stage `done`), `stage_error` (a stage raised), `timeout`, `output_overflow` or `crashed`."""

    status: str
    stage: str
    tests: tuple[tuple[str, bool], ...]
    detail: str

    @property
    def all_passed(self) -> bool:
        return self.status == RAN and bool(self.tests) and all(passed for _, passed in self.tests)

    @property
    def reached_verdict(self) -> bool:
        """False for a timeout, a crash or an output overflow: the program says nothing about the API."""
        return self.status in (RAN, STAGE_ERROR)


def run_child() -> None:
    """Run one request from stdin and write its report on the result fd."""
    request = json.loads(sys.stdin.buffer.readline())
    nonce = request.pop("nonce")
    apply_limits(request["memory_bytes"], request["cpu_seconds"])
    result_fd = isolate_stdio()
    block_network()
    try:
        payload = execute_program(request)
    except BaseException as error:
        payload = {"stage": "child", "tests": [], "error": describe_error(error)}
    data = memoryview(f"{nonce} {json.dumps(payload)}\n".encode())
    while data:
        data = data[os.write(result_fd, data) :]
    # No interpreter shutdown: thread pools and atexit hooks of the libraries under test must not hold the exit.
    os._exit(0)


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


def execute_program(request: dict) -> dict:
    """Run imports, the update, an optional patch, the solution and the tests in one namespace, stage by stage."""
    namespace: dict = {"__name__": "cua_program"}
    stage = "imports"
    try:
        exec(compile(request["imports"], "<imports>", "exec"), namespace)
        stage = "implementation"
        exec(compile(request["implementation"], "<implementation>", "exec"), namespace)
        if request["patched"]:
            stage = "patch"
            patch_library(namespace, request["implementation"], request["api_path"])
        stage = "solution"
        exec(compile(request["solution"], "<solution>", "exec"), namespace)
        stage = "tests"
        exec(compile(request["unit_tests"], "<tests>", "exec"), namespace)
        outcomes = run_tests(namespace, request["unit_tests"])
    except BaseException as error:  # Candidate code can raise SystemExit before sending a report.
        return {"stage": stage, "tests": [], "error": describe_error(error)}
    return {"stage": "done", "tests": outcomes, "error": ""}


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


def run_tests(namespace: dict, unit_tests: str) -> list[list]:
    names = [
        node.name
        for node in ast.parse(unit_tests).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test")
    ]
    outcomes = []
    for name in names:
        try:
            namespace[name]()
            outcomes.append([name, True, ""])
        except BaseException as error:
            outcomes.append([name, False, describe_error(error)])
    return outcomes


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


def _decode(stdout: bytes, stderr: bytes, nonce: str) -> ProgramRun:
    try:
        payload = json.loads(unframe_result(stdout, nonce, "child"))
        tests = tuple((str(name), bool(passed)) for name, passed, _ in payload["tests"])
        failure = next((f"{name}: {error}" for name, passed, error in payload["tests"] if not passed), "")
        if payload["stage"] != "done":
            return ProgramRun(STAGE_ERROR, str(payload["stage"]), (), str(payload["error"])[:MAX_DETAIL_CHARS])
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        tail = stderr.decode("utf-8", "replace").strip()[-MAX_DETAIL_CHARS:]
        return ProgramRun("crashed", "", (), f"{type(error).__name__}: {error}; {tail}"[:MAX_DETAIL_CHARS])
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
    return _decode(output.stdout, output.stderr, nonce)
