"""Exchange bounded pipe data with a child inside a killable process tree, here or in the sandbox service.

Windows uses a Job Object. POSIX children set their own limits (no fork, no thread); run from root, each child is a
user of its own (`sandbox_users`) and every process of that user dies with it. With DOP_SANDBOX_SOCKET set, every child
runs in the sandbox service behind that unix socket (`sandbox_service`), a container with no network and no
credentials, and a reply counts only when the kernel shows it comes from the service's user.
"""

import base64
import contextlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Literal, get_args

from docs_over_priors.harness.sandbox_users import UID_BASE_ENV, kill_uid_processes, uid_pool
from docs_over_priors.harness.windows_job import JobObject

IS_WINDOWS = sys.platform == "win32"
READ_CHUNK_BYTES = 65536
DRAIN_SECONDS = 2.0
SERVICE_ENV = "DOP_SANDBOX_SOCKET"
# The user the sandbox service runs as; no scored child ever does, so only the service can answer at its socket.
SERVICE_UID = 0
# Pending connections the sandbox service queues; above it a client waits in `connect`.
SERVICE_BACKLOG = 128
# Stands for the child's working directory in an environment sent to the service, which runs the child in a directory
# of its own; NUL cannot occur in a real environment value.
WORKDIR_PLACEHOLDER = "\0workdir\0"
LIMIT_NAMES = ("memory_bytes", "cpu_seconds", "timeout_seconds", "max_stdout_bytes", "max_stderr_bytes")
MAX_SERVICE_REQUEST_BYTES = 64 * 1024 * 1024
SERVICE_REPLY_SLACK_SECONDS = 30.0
SERVICE_WAIT_SECONDS = 120.0
SERVICE_POLL_SECONDS = 0.5
# How long a client waits for room in the service's accept queue before the evaluation fails.
SERVICE_CONNECT_SECONDS = 120.0
SERVICE_CONNECT_POLL_SECONDS = 0.05
# struct ucred: pid, uid, gid.
PEER_CREDENTIALS = struct.Struct("3i")

Outcome = Literal["exited", "overflow", "timeout", "undrained"]


@dataclass(frozen=True)
class ProcessOutput:
    stdout: bytes
    stderr: bytes
    returncode: int
    outcome: Outcome


class ContainedProcess:
    """A `subprocess.Popen` with binary pipes whose whole process tree `kill` ends.

    With `uid` (POSIX, from root) the child runs as that user and group with no supplementary group and owns `cwd`,
    so it can neither read root's process environments nor write a file root later imports, and `kill` ends every
    process of that user, one that left the process group included.
    """

    def __init__(
        self,
        command: list[str],
        cwd: str,
        env: dict[str, str],
        memory_bytes: int,
        cpu_seconds: float,
        max_processes: int = 1,
        uid: int | None = None,
    ):
        identity = {}
        self._uid = uid
        if uid is not None:
            if IS_WINDOWS:
                raise RuntimeError(f"running a child as another user ({UID_BASE_ENV}) needs a POSIX host")
            os.chown(cwd, uid, uid)
            identity = {"user": uid, "group": uid, "extra_groups": []}
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0,
            start_new_session=not IS_WINDOWS,
            **identity,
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
        if self._uid is not None:
            kill_uid_processes((self._uid,))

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


def run_local_process(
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
    uid: int | None = None,
) -> ProcessOutput:
    """Return bounded output, exit code and transport outcome for one request, running the child in this process
    (as `uid` when given, see `ContainedProcess`)."""
    child = ContainedProcess(command, cwd, env, memory_bytes, cpu_seconds, uid=uid)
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


def _json_line(message: dict) -> bytes:
    return (json.dumps(message) + "\n").encode("utf-8")


def encode_service_request(
    command: list[str], request: bytes, *, cwd: str, env: dict[str, str], limits: dict
) -> bytes:
    """One request line for the sandbox service; `cwd` inside an environment value becomes `WORKDIR_PLACEHOLDER`."""
    return _json_line(
        {
            "command": list(command),
            "request": base64.b64encode(request).decode("ascii"),
            "env": {name: value.replace(cwd, WORKDIR_PLACEHOLDER) for name, value in env.items()},
            "limits": {name: limits[name] for name in LIMIT_NAMES},
        }
    )


def decode_service_request(line: bytes) -> tuple[list[str], bytes, dict[str, str], dict]:
    """(command, request, env, limits) of a request line; raises ValueError on a malformed one."""
    message = json.loads(line)
    command, env, limits = message["command"], message["env"], message["limits"]
    if not command or not all(isinstance(part, str) for part in command):
        raise ValueError("the command must be a non-empty list of strings")
    if not all(isinstance(name, str) and isinstance(value, str) for name, value in env.items()):
        raise ValueError("the environment must map strings to strings")
    if set(limits) != set(LIMIT_NAMES) or not all(type(limits[name]) in (int, float) for name in LIMIT_NAMES):
        raise ValueError(f"the limits must be exactly the numbers {', '.join(LIMIT_NAMES)}")
    return command, base64.b64decode(message["request"], validate=True), env, limits


def encode_service_reply(output: ProcessOutput) -> bytes:
    return _json_line(
        {
            "stdout": base64.b64encode(output.stdout).decode("ascii"),
            "stderr": base64.b64encode(output.stderr).decode("ascii"),
            "returncode": output.returncode,
            "outcome": output.outcome,
        }
    )


def decode_service_reply(line: bytes, limits: dict) -> ProcessOutput:
    """The child's output from a reply line; raises ValueError when it is malformed or exceeds the caps sent."""
    message = json.loads(line)
    stdout = base64.b64decode(message["stdout"], validate=True)
    stderr = base64.b64decode(message["stderr"], validate=True)
    returncode, outcome = message["returncode"], message["outcome"]
    if len(stdout) > limits["max_stdout_bytes"] or len(stderr) > limits["max_stderr_bytes"]:
        raise ValueError("the reply exceeds the output caps of the request")
    if type(returncode) is not int or outcome not in get_args(Outcome):
        raise ValueError("the reply holds no valid exit code and outcome")
    return ProcessOutput(stdout, stderr, returncode, outcome)


def read_line(connection: socket.socket, cap: int) -> bytes:
    """Everything the peer sends before closing its side: empty, or one newline-terminated line of at most `cap`
    bytes (ValueError otherwise)."""
    data = bytearray()
    while chunk := connection.recv(READ_CHUNK_BYTES):
        data += chunk
        if len(data) > cap:
            raise ValueError(f"the peer sent more than {cap} bytes")
    if data and (not data.endswith(b"\n") or data.count(b"\n") != 1):
        raise ValueError("the peer did not send exactly one line")
    return bytes(data)


def verify_service_peer(connection: socket.socket) -> None:
    """Raise ValueError unless the process listening at the other end of `connection` runs as `SERVICE_UID`, by the
    credentials the kernel recorded for it (SO_PEERCRED): a scored child that bound a socket of its own at the
    service's path could otherwise answer every later request."""
    option = getattr(socket, "SO_PEERCRED", None)
    if option is None:
        raise ValueError("the sandbox service needs SO_PEERCRED (Linux) to show who answers at its socket")
    _, uid, _ = PEER_CREDENTIALS.unpack(connection.getsockopt(socket.SOL_SOCKET, option, PEER_CREDENTIALS.size))
    if uid != SERVICE_UID:
        raise ValueError(f"uid {uid}, not the service's uid {SERVICE_UID}, listens at the sandbox socket")


def exchange(connection: socket.socket, request_line: bytes, limits: dict) -> ProcessOutput:
    """Client side of one service call over a connected socket: send the request, read and check the reply."""
    connection.sendall(request_line)
    connection.shutdown(socket.SHUT_WR)
    # base64 grows the outputs by a third; the rest is the reply's framing.
    reply = read_line(connection, 2 * (limits["max_stdout_bytes"] + limits["max_stderr_bytes"]) + 4096)
    if not reply:
        raise ValueError("the service closed the connection without a reply")
    return decode_service_reply(reply, limits)


def _unix_socket() -> socket.socket:
    family = getattr(socket, "AF_UNIX", None)
    if family is None:
        raise RuntimeError(f"{SERVICE_ENV} needs a host with unix sockets; unset it to run children locally")
    return socket.socket(family, socket.SOCK_STREAM)


def connect_service(address: str, seconds: float = SERVICE_CONNECT_SECONDS) -> socket.socket:
    """A socket connected to `address`; TimeoutError when the accept queue stays full for `seconds`, any other OSError
    at once."""
    deadline = time.monotonic() + seconds
    while True:
        connection = _unix_socket()
        connection.settimeout(seconds)
        try:
            connection.connect(address)
            return connection
        except BlockingIOError:  # a unix socket with a timeout refuses at once while the accept queue is full
            connection.close()
            if time.monotonic() > deadline:
                raise TimeoutError(f"the accept queue at {address} stayed full for {seconds:.0f}s") from None
            time.sleep(SERVICE_CONNECT_POLL_SECONDS)
        except BaseException:
            connection.close()
            raise


def run_in_service(address: str, command: list[str], request: bytes, *, cwd: str, env: dict, limits: dict):
    """Run one child in the sandbox service at `address`; raises RuntimeError when the service does not answer, or
    something other than the service does (`verify_service_peer`), so a lost or replaced service fails the evaluation
    instead of scoring every candidate as crashed or as the impostor says."""
    line = encode_service_request(command, request, cwd=cwd, env=env, limits=limits)
    try:
        with connect_service(address) as connection:
            verify_service_peer(connection)
            connection.settimeout(limits["timeout_seconds"] + 2 * DRAIN_SECONDS + SERVICE_REPLY_SLACK_SECONDS)
            return exchange(connection, line, limits)
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f"the sandbox service at {address} failed: {type(error).__name__}: {error}") from error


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
    """Return bounded output, exit code and transport outcome for one request: in the sandbox service when
    DOP_SANDBOX_SOCKET names one, else here, as a user of its own from the pool DOP_SANDBOX_UID_BASE starts when that
    is set."""
    limits = {
        "memory_bytes": memory_bytes,
        "cpu_seconds": cpu_seconds,
        "timeout_seconds": timeout_seconds,
        "max_stdout_bytes": max_stdout_bytes,
        "max_stderr_bytes": max_stderr_bytes,
    }
    if address := os.environ.get(SERVICE_ENV):
        return run_in_service(address, command, request, cwd=cwd, env=env, limits=limits)
    if base := os.environ.get(UID_BASE_ENV):
        with uid_pool(int(base)).lease() as uid:
            return run_local_process(command, request, cwd=cwd, env=env, uid=uid, **limits)
    return run_local_process(command, request, cwd=cwd, env=env, **limits)


def wait_for_service(address: str, seconds: float = SERVICE_WAIT_SECONDS) -> None:
    """Return once the sandbox service at `address` accepts connections; RuntimeError after `seconds`, ValueError at
    once when the listener is not the service's user (`verify_service_peer`)."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            with connect_service(address, max(deadline - time.monotonic(), SERVICE_POLL_SECONDS)) as probe:
                verify_service_peer(probe)
            return
        except OSError as error:
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"no sandbox service accepted connections at {address} within {seconds:.0f}s"
                ) from error
            time.sleep(SERVICE_POLL_SECONDS)


def unframe_result(stdout: bytes, nonce: str, sender: str) -> str:
    """Return the body of a single nonce-prefixed UTF-8 line."""
    text = stdout.decode("utf-8")
    prefix = f"{nonce} "
    if not text.startswith(prefix) or text.count("\n") != 1 or not text.endswith("\n"):
        raise ValueError(f"the result channel does not hold exactly one line from the {sender}")
    return text[len(prefix) :]
