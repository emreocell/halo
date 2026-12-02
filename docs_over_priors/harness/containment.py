"""Start a child process inside a killable process tree.

Windows: the child joins a Job Object (memory, CPU time and live-process caps;
terminating the job kills every member). POSIX: the child leads a new session, its
rlimits are set by the child itself (see `sandbox_runner`), and the tree is killed
through its process group. A POSIX process that leaves the group with `setsid` is
out of reach of `killpg`; the child's process-count rlimit and audit hook are what
stop it from forking at all, and neither binds a root user, so POSIX runs belong in
a container.
"""

import contextlib
import os
import signal
import subprocess
import sys

from docs_over_priors.harness.windows_job import JobObject

IS_WINDOWS = sys.platform == "win32"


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
