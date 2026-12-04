"""Run candidate calls in a resource-limited subprocess.

The child reports values without knowing the expected answers. Its Python guards
require a container or sandbox for isolation during evaluation.
"""

import importlib.metadata
import importlib.util
import json
import math
import os
import secrets
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from docs_over_priors.harness import numpy_surface, pandas_surface, wire
from docs_over_priors.harness.containment import IS_WINDOWS, run_contained_process, unframe_result
from docs_over_priors.harness.containment import CappedReader as CappedReader
from docs_over_priors.harness.environment import build_untrusted_environment
from docs_over_priors.harness.expectations import DEFAULT_ENTRY_POINT
from docs_over_priors.harness.screening import ALLOWED_IMPORTS, OPT_IN_IMPORTS

RUNNER_PATH = Path(__file__).with_name("sandbox_runner.py")
DEFAULT_MEMORY_BYTES = 512 * 1024 * 1024
MAX_RESULT_BYTES = 1024 * 1024
MAX_STDERR_BYTES = 4096
MAX_DETAIL_CHARS = 300
# The PYTHON* variables the child's interpreter reads (no -E, see `_command`); the hash seed is pinned so candidate
# behaviour that depends on set order is repeatable.
CHILD_ENVIRONMENT = {"PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}


RAN = "ran"
CHILD_STATUSES = frozenset({RAN, "load_error", "no_solve"})


@dataclass(frozen=True)
class SandboxLimits:
    timeout_seconds: float = 10.0
    memory_bytes: int = DEFAULT_MEMORY_BYTES
    max_result_bytes: int = MAX_RESULT_BYTES

    @property
    def cpu_seconds(self) -> int:
        """CPU-time cap of the child: just above the wall clock, so a busy loop dies even if the parent stalls."""
        return math.ceil(self.timeout_seconds) + 1


DEFAULT_LIMITS = SandboxLimits()


@dataclass(frozen=True)
class CallOutcome:
    """What one entry-point call produced: a decoded plain value, or the error it raised."""

    ok: bool
    value: object = None
    error: str = ""


@dataclass(frozen=True)
class SandboxResult:
    """`status` is `ran` (every call has an outcome) or why no outcomes exist.

    The other statuses: `load_error` and `no_solve` (reported by the child),
    `timeout`, `output_overflow` (the result exceeded its byte cap) and `crashed`
    (the child died or answered with something that is not a valid result).
    """

    status: str
    detail: str
    outcomes: tuple[CallOutcome, ...]
    duration_seconds: float


def run_in_sandbox(
    candidate_source: str,
    shim_source: str,
    calls: list[list],
    limits: SandboxLimits = DEFAULT_LIMITS,
    entry_point: str = DEFAULT_ENTRY_POINT,
    imports: tuple[str, ...] = (),
) -> SandboxResult:
    """Call the candidate's `entry_point(*args)` once per entry of `calls` in a fresh, contained subprocess.

    `imports` names the opt-in modules (`OPT_IN_IMPORTS`) the candidate may import besides `ALLOWED_IMPORTS`;
    pandas comes only with numpy, which it is built on. This does not screen the source: callers that handle model
    output run `find_violations` first (see `scoring`).
    """
    if not set(imports) <= OPT_IN_IMPORTS:
        raise ValueError(f"imports {imports!r} are not opt-in modules")
    if pandas_surface.PACKAGE in imports and numpy_surface.PACKAGE not in imports:
        raise ValueError(f"imports {imports!r} name pandas without numpy, which pandas items import too")
    if numpy_surface.PACKAGE in imports:
        require_container()
    nonce = secrets.token_hex(16)
    request = {
        "nonce": nonce,
        "shim": shim_source,
        "candidate": candidate_source,
        "entry_point": entry_point,
        "calls": [wire.encode(list(args)) for args in calls],
        "memory_bytes": limits.memory_bytes,
        "cpu_seconds": limits.cpu_seconds,
        "allowed_imports": sorted(ALLOWED_IMPORTS | set(imports)),
        "numpy": _numpy_request(imports),
        "pandas": _pandas_request(imports),
    }
    payload = (json.dumps(request) + "\n").encode("utf-8")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="dop-sandbox-", ignore_cleanup_errors=True) as workdir:
        status, detail, outcomes = _execute(
            workdir, payload, nonce, limits, len(calls), numpy_surface.PACKAGE in imports
        )
    return SandboxResult(status, detail[:MAX_DETAIL_CHARS], outcomes, time.monotonic() - started)


def require_container(items: str = "numpy and pandas items") -> None:
    """Require the outer container boundary for code that must not run on the host; the child's own guards are not
    enough for numpy and pandas items, which can reach raw process memory."""
    if os.environ.get(numpy_surface.CONTAINER_MARKER) != "1":
        raise RuntimeError(
            f"{items} run only inside the locked sandbox container (no network, read-only root filesystem, no "
            "secrets, unprivileged user). Score them there and set "
            f"{numpy_surface.CONTAINER_MARKER}=1 in its environment; the Modal images and HF Jobs set it already."
        )


def _package_directory(package: str) -> str:
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"{package} is not installed, but the item needs it")
    return str(Path(next(iter(spec.submodule_search_locations))).parent)


@cache
def numpy_directory() -> str:
    """The directory holding the host's `numpy` package; the child starts with no site directories of its own."""
    return _package_directory(numpy_surface.PACKAGE)


@cache
def pandas_directory() -> str:
    """The directory holding the host's `pandas` package; raises RuntimeError unless pandas and numpy are the pinned
    releases, since expected values were computed with that pair."""
    directory = _package_directory(pandas_surface.PACKAGE)
    pins = {pandas_surface.PACKAGE: pandas_surface.VERSION, numpy_surface.PACKAGE: pandas_surface.NUMPY_VERSION}
    installed = {package: importlib.metadata.version(package) for package in pins}
    if installed != pins:
        found = ", ".join(f"{package} {version}" for package, version in installed.items())
        wanted = " ".join(f"{package}=={version}" for package, version in pins.items())
        raise RuntimeError(f"{found} installed, but pandas items are built and scored with {wanted}; install {wanted}")
    return directory


def _numpy_request(imports: tuple[str, ...]) -> dict | None:
    if numpy_surface.PACKAGE not in imports:
        return None
    return {"directory": numpy_directory(), "names": sorted(numpy_surface.ALLOWED_NAMES)}


def _pandas_request(imports: tuple[str, ...]) -> dict | None:
    if pandas_surface.PACKAGE not in imports:
        return None
    return {"directory": pandas_directory(), "names": sorted(pandas_surface.ALLOWED_NAMES)}


def child_environment(numpy: bool = False) -> dict[str, str]:
    """The child's whole environment, built from `CHILD_ENVIRONMENT` and never inherited, so no credential of the
    parent reaches it. No PATH, TMPDIR or locale: the child starts no program and opens no file, and the C locale in
    UTF-8 mode keeps results independent of the host."""
    environment = dict(CHILD_ENVIRONMENT)
    if numpy:
        environment.update(numpy_surface.THREAD_ENVIRONMENT)
    if IS_WINDOWS:
        # Python cannot start on Windows without it; it holds no secret.
        environment["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return build_untrusted_environment(environment)


def _command() -> list[str]:
    # The base interpreter, not a venv launcher, which would run the real interpreter as an
    # unconstrained grandchild. No -P: the runner imports `wire` from its own directory. No -E:
    # it would drop PYTHONHASHSEED too, and the environment is already built from scratch.
    return [sys._base_executable, "-S", "-s", "-B", str(RUNNER_PATH)]


def _execute(workdir: str, request: bytes, nonce: str, limits: SandboxLimits, expected_calls: int, numpy: bool):
    output = run_contained_process(
        _command(),
        request,
        cwd=workdir,
        env=child_environment(numpy),
        memory_bytes=limits.memory_bytes,
        cpu_seconds=limits.cpu_seconds,
        timeout_seconds=limits.timeout_seconds,
        max_stdout_bytes=limits.max_result_bytes,
        max_stderr_bytes=MAX_STDERR_BYTES,
    )
    if output.outcome == "overflow":
        return "output_overflow", f"result exceeded {limits.max_result_bytes} bytes", ()
    if output.outcome == "timeout":
        return "timeout", f"no result within {limits.timeout_seconds}s", ()
    if output.outcome == "undrained":
        return "crashed", "result pipe still open after the process tree was killed", ()
    return _parse(output.stdout, output.stderr, nonce, output.returncode, expected_calls)


def _parse(stdout: bytes, stderr: bytes, nonce: str, returncode: int, expected_calls: int):
    try:
        payload = json.loads(unframe_result(stdout, nonce, "runner"))
        status = payload["status"]
        if status not in CHILD_STATUSES:
            raise ValueError(f"unknown status {status!r}")
        if status != RAN:
            return status, str(payload["detail"]), ()
        outcomes = tuple(decode_outcome(entry) for entry in payload["outcomes"])
        if len(outcomes) != expected_calls:
            raise ValueError(f"{len(outcomes)} outcomes for {expected_calls} calls")
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        tail = stderr.decode("utf-8", "replace").strip()[-MAX_DETAIL_CHARS:]
        return "crashed", f"exit code {returncode}: {type(error).__name__}: {error}; {tail}", ()
    return RAN, "", outcomes


def decode_outcome(entry) -> CallOutcome:
    """One `["ok", value]` or `["error", text]` entry of the runner's answer; raises ValueError when malformed."""
    if type(entry) is not list or len(entry) != 2:
        raise ValueError("malformed outcome")
    kind, body = entry
    if kind == "ok":
        return CallOutcome(True, wire.decode(body))
    if kind == "error" and type(body) is str:
        return CallOutcome(False, error=body)
    raise ValueError("malformed outcome")
