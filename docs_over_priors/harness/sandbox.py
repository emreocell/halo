"""Run untrusted candidate code in a separate, resource-limited process and collect what its entry point returned.

Trust split: the child receives the shim, the candidate and the call arguments,
never an expected value. It answers with plain values on a pipe that the parent
reads under a byte cap and a wall-clock timeout, killing the whole process tree on
either; the caller then judges the decoded values. A candidate that takes over the
child can therefore at most report values it computed itself: it passes only by
producing the expected outputs. The per-run nonce only tells the runner's line from
stray output. A candidate that reaches the runner's module globals can read it and
forge a report, so nothing is trusted because the nonce matches: a report is
structurally validated and its values are judged like any other.

What protects the host is the process layer (`containment`), a throwaway working
directory, an empty environment and those in-process guards. The guards are
Python-level and not a security boundary: training and evaluation runs at scale
belong inside a container or a Modal sandbox.
"""

import json
import math
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.harness import wire
from docs_over_priors.harness.containment import IS_WINDOWS, ContainedProcess
from docs_over_priors.harness.expectations import DEFAULT_ENTRY_POINT
from docs_over_priors.harness.screening import ALLOWED_IMPORTS

RUNNER_PATH = Path(__file__).with_name("sandbox_runner.py")
DEFAULT_MEMORY_BYTES = 512 * 1024 * 1024
MAX_RESULT_BYTES = 1024 * 1024
MAX_STDERR_BYTES = 4096
MAX_DETAIL_CHARS = 300
READ_CHUNK_BYTES = 65536
# How long to wait for the pipes to drain after the tree kill; only a process that
# escaped the kill can hold them open longer.
DRAIN_SECONDS = 2.0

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


class CappedReader:
    """Drain one pipe on a thread, keeping at most `cap` bytes.

    With `on_overflow`, crossing the cap calls it once and stops reading; without,
    the excess is read and dropped so the child never blocks on a full pipe.
    """

    def __init__(self, stream, cap: int, on_overflow=None):
        self.data = bytearray()
        self.overflowed = False
        self._stream, self._cap, self._on_overflow = stream, cap, on_overflow
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        while chunk := self._stream.read1(READ_CHUNK_BYTES):
            room = self._cap - len(self.data)
            if len(chunk) <= room:
                self.data += chunk
                continue
            self.data += chunk[:room]
            self.overflowed = True
            if self._on_overflow is not None:
                self._on_overflow()
                return

    def join(self, seconds: float) -> bool:
        self._thread.join(seconds)
        return not self._thread.is_alive()


def run_in_sandbox(
    candidate_source: str,
    shim_source: str,
    calls: list[list],
    limits: SandboxLimits = DEFAULT_LIMITS,
    entry_point: str = DEFAULT_ENTRY_POINT,
) -> SandboxResult:
    """Call the candidate's `entry_point(*args)` once per entry of `calls` in a fresh, contained subprocess.

    This does not screen the source: callers that handle model output run
    `find_violations` first (see `scoring`).
    """
    nonce = secrets.token_hex(16)
    request = {
        "nonce": nonce,
        "shim": shim_source,
        "candidate": candidate_source,
        "entry_point": entry_point,
        "calls": [wire.encode(list(args)) for args in calls],
        "memory_bytes": limits.memory_bytes,
        "cpu_seconds": limits.cpu_seconds,
        "allowed_imports": sorted(ALLOWED_IMPORTS),
    }
    payload = (json.dumps(request) + "\n").encode("utf-8")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="dop-sandbox-", ignore_cleanup_errors=True) as workdir:
        status, detail, outcomes = _execute(workdir, payload, nonce, limits, len(calls))
    return SandboxResult(status, detail[:MAX_DETAIL_CHARS], outcomes, time.monotonic() - started)


def _clean_environment() -> dict[str, str]:
    # The only PYTHON* variables the child sees, so the interpreter must read them: no -E (see _command).
    # The hash seed is pinned so candidate behavior that depends on set order is repeatable.
    environment = {"PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}
    if IS_WINDOWS:
        # Python cannot start on Windows without it; it holds no secret.
        environment["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return environment


def _command() -> list[str]:
    # The base interpreter, not a venv launcher, which would run the real interpreter as an
    # unconstrained grandchild. No -P: the runner imports `wire` from its own directory. No -E:
    # it would drop PYTHONHASHSEED too, and the environment is already built from scratch.
    return [sys._base_executable, "-S", "-s", "-B", str(RUNNER_PATH)]


def _feed(stdin, request: bytes) -> None:
    try:
        stdin.write(request)
        stdin.close()
    except OSError:
        pass  # the child died or closed its stdin; its exit status and output tell the story


def _execute(workdir: str, request: bytes, nonce: str, limits: SandboxLimits, expected_calls: int):
    child = ContainedProcess(_command(), workdir, _clean_environment(), limits.memory_bytes, limits.cpu_seconds)
    timed_out = False
    try:
        stdout = CappedReader(child.process.stdout, limits.max_result_bytes, on_overflow=child.kill)
        stderr = CappedReader(child.process.stderr, MAX_STDERR_BYTES)
        threading.Thread(target=_feed, args=(child.process.stdin, request), daemon=True).start()
        try:
            child.process.wait(timeout=limits.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
    finally:
        child.close()
    drained = stdout.join(DRAIN_SECONDS) and stderr.join(DRAIN_SECONDS)
    if drained:
        child.process.stdout.close()
        child.process.stderr.close()
    if stdout.overflowed:
        return "output_overflow", f"result exceeded {limits.max_result_bytes} bytes", ()
    if timed_out:
        return "timeout", f"no result within {limits.timeout_seconds}s", ()
    if not drained:
        return "crashed", "result pipe still open after the process tree was killed", ()
    return _parse(bytes(stdout.data), bytes(stderr.data), nonce, child.process.returncode, expected_calls)


def _parse(stdout: bytes, stderr: bytes, nonce: str, returncode: int, expected_calls: int):
    try:
        text = stdout.decode("utf-8")
        prefix = f"{nonce} "
        if not text.startswith(prefix) or text.count("\n") != 1 or not text.endswith("\n"):
            raise ValueError("the result channel does not hold exactly one line from the runner")
        payload = json.loads(text[len(prefix) :])
        status = payload["status"]
        if status not in CHILD_STATUSES:
            raise ValueError(f"unknown status {status!r}")
        if status != RAN:
            return status, str(payload["detail"]), ()
        outcomes = tuple(_outcome(entry) for entry in payload["outcomes"])
        if len(outcomes) != expected_calls:
            raise ValueError(f"{len(outcomes)} outcomes for {expected_calls} calls")
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        tail = stderr.decode("utf-8", "replace").strip()[-MAX_DETAIL_CHARS:]
        return "crashed", f"exit code {returncode}: {type(error).__name__}: {error}; {tail}", ()
    return RAN, "", outcomes


def _outcome(entry) -> CallOutcome:
    if type(entry) is not list or len(entry) != 2:
        raise ValueError("malformed outcome")
    kind, body = entry
    if kind == "ok":
        return CallOutcome(True, wire.decode(body))
    if kind == "error" and type(body) is str:
        return CallOutcome(False, error=body)
    raise ValueError("malformed outcome")
