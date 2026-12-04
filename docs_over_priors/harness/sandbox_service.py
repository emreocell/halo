"""The sandbox service: runs the contained children of a client that sets DOP_SANDBOX_SOCKET, so model-written code
executes in a container of its own (no network, no credentials, no GPU) while generation and judging stay in the
client. The service is root with only the capabilities it needs to run each child as a pool user of its own
(`sandbox_users`); one request line per connection, one reply line back; `containment` holds the protocol.

    python -m docs_over_priors.harness.sandbox_service --socket /run/dop-sandbox/sandbox.sock
"""

import argparse
import os
import socket
import socketserver
import stat
import sys
import tempfile
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

from docs_over_priors.harness.containment import (
    MAX_SERVICE_REQUEST_BYTES,
    SERVICE_BACKLOG,
    SERVICE_UID,
    WORKDIR_PLACEHOLDER,
    decode_service_request,
    encode_service_reply,
    read_line,
    run_local_process,
)
from docs_over_priors.harness.environment import reject_credentials, verify_credentials_unreachable
from docs_over_priors.harness.sandbox_users import DEFAULT_UID_BASE, UidPool, pool_uids

NETWORK_INTERFACES = Path("/sys/class/net")
PROCESS_STATUS = Path("/proc/self/status")
# Exactly the capabilities the service holds (name: bit): start each child as its pool user in a directory it owns,
# kill every process of that user, and create its socket and clean the children's directories in folders it does not
# own. The container is started with these and no other (`build_sandbox_command`).
SERVICE_CAPABILITIES = {"CHOWN": 0, "DAC_OVERRIDE": 1, "FOWNER": 3, "KILL": 5, "SETGID": 6, "SETUID": 7}

Lease = Callable[[], AbstractContextManager[int | None]]


def serve_connection(connection: socket.socket, lease: Lease) -> None:
    """Run the one child a connection asks for, as the uid `lease` hands out, and send its output back; an empty
    request (a readiness probe) gets no reply. Raises ValueError on a malformed request, a command that is not this
    interpreter or a credential in the child's environment."""
    connection.settimeout(None)
    line = read_line(connection, MAX_SERVICE_REQUEST_BYTES)
    if not line:
        return
    command, request, env, limits = decode_service_request(line)
    interpreters = {os.path.realpath(sys.executable), os.path.realpath(sys._base_executable)}
    if os.path.realpath(command[0]) not in interpreters:
        raise ValueError(f"the service runs only its own interpreter, not {command[0]!r}")
    reject_credentials(env)
    with lease() as uid, tempfile.TemporaryDirectory(prefix="dop-service-", ignore_cleanup_errors=True) as workdir:
        env = {name: value.replace(WORKDIR_PLACEHOLDER, workdir) for name, value in env.items()}
        output = run_local_process(command, request, cwd=workdir, env=env, uid=uid, **limits)
    connection.sendall(encode_service_reply(output))


class ConnectionHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        serve_connection(self.request, self.server.lease)


def _status_field(status: str, name: str) -> str:
    for line in status.splitlines():
        key, _, value = line.partition(":")
        if key == name:
            return value.strip()
    raise RuntimeError(f"the process status has no {name} line")


def verify_isolated(interfaces: Path = NETWORK_INTERFACES, status_file: Path = PROCESS_STATUS) -> None:
    """Raise unless this process is the service's user holding exactly `SERVICE_CAPABILITIES` under no_new_privs,
    with loopback as its only network interface and no credential its children could read
    (`verify_credentials_unreachable`)."""
    if os.geteuid() != SERVICE_UID:
        raise RuntimeError("the sandbox service runs each child as a user of its own; start its container as root")
    status = status_file.read_text(encoding="utf-8")
    wanted = sum(1 << bit for bit in SERVICE_CAPABILITIES.values())
    held = int(_status_field(status, "CapEff"), 16)
    if held != wanted:
        raise RuntimeError(
            f"the sandbox service holds capabilities {held:#x}, not {wanted:#x}; start its container with "
            f"--cap-drop ALL and --cap-add for each of {', '.join(SERVICE_CAPABILITIES)}"
        )
    if _status_field(status, "NoNewPrivs") != "1":
        raise RuntimeError("the sandbox service runs without no_new_privs; start it with no-new-privileges")
    names = sorted(path.name for path in interfaces.iterdir())
    if names != ["lo"]:
        raise RuntimeError(
            f"the sandbox service sees network interfaces {names}; start its container with --network none"
        )
    verify_credentials_unreachable(uid=DEFAULT_UID_BASE)


def verify_socket_folder(folder: Path, uids: range) -> None:
    """Raise unless no pool user can create, replace or remove an entry of `folder`: one that could would bind its own
    listener at the service's path."""
    info = os.stat(folder)
    writable = (
        info.st_uid in uids
        or bool(info.st_mode & stat.S_IWOTH)
        or (info.st_gid in uids and bool(info.st_mode & stat.S_IWGRP))
    )
    if writable:
        raise RuntimeError(
            f"a sandbox user could write {folder} (owner {info.st_uid}, group {info.st_gid}, mode "
            f"{stat.S_IMODE(info.st_mode):o}); make it 0755 and owned by a user outside {uids.start}-{uids.stop - 1}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--socket", type=Path, required=True, help="unix socket path to listen on")
    args = parser.parse_args(argv)
    verify_isolated()
    verify_socket_folder(args.socket.parent, pool_uids(DEFAULT_UID_BASE))
    pool = UidPool(DEFAULT_UID_BASE)
    args.socket.unlink(missing_ok=True)
    with socketserver.ThreadingUnixStreamServer(
        str(args.socket), ConnectionHandler, bind_and_activate=False
    ) as server:
        server.daemon_threads = True
        server.lease = pool.lease
        # The default queue of 5 is below the evaluator's parallel sandbox runs.
        server.request_queue_size = SERVICE_BACKLOG
        server.server_bind()
        args.socket.chmod(0o600)
        server.server_activate()
        sys.stdout.write(f"sandbox service listening on {args.socket}\n")
        sys.stdout.flush()
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
