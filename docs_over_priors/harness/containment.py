"""Exchange bounded pipe data with a child inside a killable process tree.

Windows uses a Job Object. POSIX children set their own limits, and process-group
cleanup covers only processes that stay in the group, so POSIX runs belong in a container.
"""

import contextlib
import os
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import Literal

from docs_over_priors.harness.windows_job import JobObject

IS_WINDOWS = sys.platform == "win32"
READ_CHUNK_BYTES = 65536
DRAIN_SECONDS = 2.0


@dataclass(frozen=True)
class ProcessOutput:
    stdout: bytes
    stderr: bytes
    returncode: int
    outcome: Literal["exited", "overflow", "timeout", "undrained"]


class ContainedProcess:
    """A `subprocess.Popen` with binary pipes whose whole process tree `kill` ends."""

    def __init__(
        self,
        command: list[str],
        cwd: str,
        env: dict[str, str],
        memory_bytes: int,
        cpu_seconds: float,
        max_processes: int = 1,
    ):
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0,
            start_new_session=not IS_WINDOWS,
        )
        self._job = None
        if IS_WINDOWS:
            try:
                self._job = JobObject(memory_bytes, cpu_seconds, max_processes)
                # The child blocks on its stdin request before running anything untrusted,
                # so joining the job after the spawn leaves no unconstrained window.
                self._job.assign(self.process.pid)
            except BaseException:
                self.process.kill()
                self.process.wait()
                raise

    def kill(self) -> None:
        """Kill the child and everything it spawned; safe to call repeatedly."""
        if self._job is not None:
            self._job.terminate()
        else:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.process.pid, signal.SIGKILL)
        with contextlib.suppress(OSError):
            self.process.kill()

    def close(self) -> None:
        self.kill()
        self.process.wait()
        if self._job is not None:
            self._job.close()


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


def _feed(stdin, request: bytes) -> None:
    with contextlib.suppress(OSError):
        stdin.write(request)
        stdin.close()


def run_contained_process(
    command: list[str],
    request: bytes,
    *,
    cwd: str,
    env: dict[str, str],
    memory_bytes: int,
    cpu_seconds: float,
    timeout_seconds: float,
    max_stdout_bytes: int,
    max_stderr_bytes: int,
) -> ProcessOutput:
    """Return bounded output, exit code and transport outcome for one request."""
    child = ContainedProcess(command, cwd, env, memory_bytes, cpu_seconds)
    timed_out = False
    try:
        stdout = CappedReader(child.process.stdout, max_stdout_bytes, on_overflow=child.kill)
        stderr = CappedReader(child.process.stderr, max_stderr_bytes)
        threading.Thread(target=_feed, args=(child.process.stdin, request), daemon=True).start()
        try:
            child.process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
    finally:
        child.close()
    drained = stdout.join(DRAIN_SECONDS) and stderr.join(DRAIN_SECONDS)
    if drained:
        child.process.stdout.close()
        child.process.stderr.close()
    if stdout.overflowed:
        outcome = "overflow"
    elif timed_out:
        outcome = "timeout"
    elif not drained:
        outcome = "undrained"
    else:
        outcome = "exited"
    return ProcessOutput(bytes(stdout.data), bytes(stderr.data), child.process.returncode, outcome)


def unframe_result(stdout: bytes, nonce: str, sender: str) -> str:
    """Return the body of a single nonce-prefixed UTF-8 line."""
    text = stdout.decode("utf-8")
    prefix = f"{nonce} "
    if not text.startswith(prefix) or text.count("\n") != 1 or not text.endswith("\n"):
        raise ValueError(f"the result channel does not hold exactly one line from the {sender}")
    return text[len(prefix) :]
