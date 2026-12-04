"""The users scored children run as: each contained child gets a uid of its own, leased from a fixed range for its
lifetime, and every process of that uid dies before the uid is leased again. Different uids keep one candidate from
signalling, tracing or opening the /proc fds of another; the kill keeps any of them from outliving its run.
"""

import contextlib
import functools
import os
import signal
import stat
import tempfile
import time
from collections.abc import Collection, Iterator
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows has no fcntl; it has no uid pool either (`UidPool` refuses to start there).
    fcntl = None

# Set by the parent of local children that must each run as a pool user (HF Jobs); the first uid of the pool.
UID_BASE_ENV = "DOP_SANDBOX_UID_BASE"
# Above the uids images and hosts hand out (1000-60000) and below nobody (65534); no file outside a child's own
# working directory belongs to these.
DEFAULT_UID_BASE = 61000
# More than the parallel children of one evaluator (`--workers`) or of one sandbox service.
UID_COUNT = 64
LEASE_WAIT_SECONDS = 600.0
LEASE_POLL_SECONDS = 0.05
KILL_WAIT_SECONDS = 10.0
KILL_POLL_SECONDS = 0.02
PROC_ROOT = Path("/proc")
# A process in one of these states runs no code again: a zombie waits for its parent, a dead task for its reaper.
FINISHED_STATES = frozenset({"Z", "X"})


def pool_uids(base: int = DEFAULT_UID_BASE) -> range:
    return range(base, base + UID_COUNT)


def find_uid_processes(uids: Collection[int], proc_root: Path = PROC_ROOT) -> list[int]:
    """Pids of the live processes whose real, effective, saved or filesystem uid is in `uids`."""
    wanted = {str(uid) for uid in uids}
    found = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            status = (entry / "status").read_text(encoding="utf-8", errors="replace")
        except OSError:  # the process is gone
            continue
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        state = fields.get("State", "").split()[:1]
        if state and state[0] in FINISHED_STATES:
            continue
        if wanted & set(fields.get("Uid", "").split()):
            found.append(int(entry.name))
    return sorted(found)


def kill_uid_processes(uids: Collection[int], proc_root: Path = PROC_ROOT, kill=os.kill) -> None:
    """SIGKILL every process of `uids` until none is left; RuntimeError when one survives `KILL_WAIT_SECONDS`, since
    a survivor could still answer for a later child."""
    deadline = time.monotonic() + KILL_WAIT_SECONDS
    while pids := find_uid_processes(uids, proc_root):
        if time.monotonic() > deadline:
            raise RuntimeError(f"processes {pids} of the sandbox users survive SIGKILL; stop scoring on this host")
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                kill(pid, signal.SIGKILL)
        time.sleep(KILL_POLL_SECONDS)


def _private_directory(path: Path) -> Path:
    """`path` as a directory only this user can enter, created if missing; RuntimeError when someone else owns it or
    can enter it (another user could have made it first to steal the leases)."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise RuntimeError(f"{path} is not a directory that only uid {os.geteuid()} can enter; remove it")
    return path


class UidPool:
    """Leases of the uids `base`..`base + count - 1`, exclusive across threads and processes (an flock on one file per
    uid in a directory only root can enter); needs root, which alone can start a child as another user."""

    def __init__(self, base: int = DEFAULT_UID_BASE, lock_dir: Path | None = None):
        if fcntl is None or os.geteuid() != 0:
            raise RuntimeError("running each scored child as a user of its own needs root on a POSIX host")
        self.uids = pool_uids(base)
        default = Path(tempfile.gettempdir()) / f"dop-sandbox-uids-{base}"
        self.lock_dir = _private_directory(default if lock_dir is None else lock_dir)

    @contextlib.contextmanager
    def lease(self) -> Iterator[int]:
        """A uid no other child holds and no process runs as; RuntimeError when none frees up within
        `LEASE_WAIT_SECONDS`."""
        deadline = time.monotonic() + LEASE_WAIT_SECONDS
        while (held := self._acquire()) is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"all {len(self.uids)} sandbox users stayed busy for {LEASE_WAIT_SECONDS:.0f}s")
            time.sleep(LEASE_POLL_SECONDS)
        uid, handle = held
        try:
            # A child of an evaluator that died may still run as this uid.
            kill_uid_processes((uid,))
            yield uid
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
            os.close(handle)

    def _acquire(self) -> tuple[int, int] | None:
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        for uid in self.uids:
            handle = os.open(self.lock_dir / str(uid), flags, 0o600)
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(handle)
                continue
            return uid, handle
        return None


@functools.cache
def uid_pool(base: int) -> UidPool:
    """The process's pool for `base`; built on first use, before its first child starts."""
    return UidPool(base)
