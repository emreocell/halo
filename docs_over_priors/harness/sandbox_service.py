"""The sandbox service: runs the contained children of a client that sets DOP_SANDBOX_SOCKET, so model-written code
executes in a container of its own (no network, no credentials, no GPU, an unprivileged user) while generation and
judging stay in the client. One request line per connection, one reply line back; `containment` holds the protocol.

    python -m docs_over_priors.harness.sandbox_service --socket /run/dop-sandbox/sandbox.sock
"""

import argparse
import os
import socket
import socketserver
import sys
import tempfile
from pathlib import Path

from docs_over_priors.harness.containment import (
    MAX_SERVICE_REQUEST_BYTES,
    SERVICE_BACKLOG,
    WORKDIR_PLACEHOLDER,
    decode_service_request,
    encode_service_reply,
    read_line,
    run_local_process,
)
from docs_over_priors.harness.environment import reject_credentials, verify_credentials_unreachable

NETWORK_INTERFACES = Path("/sys/class/net")


def serve_connection(connection: socket.socket) -> None:
    """Run the one child a connection asks for and send its output back; an empty request (a readiness probe) gets no
    reply. Raises ValueError on a malformed request, a command that is not this interpreter or a credential in the
    child's environment."""
    connection.settimeout(None)
    line = read_line(connection, MAX_SERVICE_REQUEST_BYTES)
    if not line:
        return
    command, request, env, limits = decode_service_request(line)
    interpreters = {os.path.realpath(sys.executable), os.path.realpath(sys._base_executable)}
    if os.path.realpath(command[0]) not in interpreters:
        raise ValueError(f"the service runs only its own interpreter, not {command[0]!r}")
    reject_credentials(env)
    with tempfile.TemporaryDirectory(prefix="dop-service-", ignore_cleanup_errors=True) as workdir:
        env = {name: value.replace(WORKDIR_PLACEHOLDER, workdir) for name, value in env.items()}
        output = run_local_process(command, request, cwd=workdir, env=env, **limits)
    connection.sendall(encode_service_reply(output))


class ConnectionHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        serve_connection(self.request)


def verify_isolated(interfaces: Path = NETWORK_INTERFACES) -> None:
    """Raise unless this process runs as an unprivileged user with loopback as its only network interface and no
    credential readable in any process environment (`verify_credentials_unreachable`)."""
    if os.geteuid() == 0:
        raise RuntimeError("the sandbox service runs as root; start its container with --user 65534:65534")
    names = sorted(path.name for path in interfaces.iterdir())
    if names != ["lo"]:
        raise RuntimeError(
            f"the sandbox service sees network interfaces {names}; start its container with --network none"
        )
    verify_credentials_unreachable()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--socket", type=Path, required=True, help="unix socket path to listen on")
    args = parser.parse_args(argv)
    verify_isolated()
    args.socket.unlink(missing_ok=True)
    with socketserver.ThreadingUnixStreamServer(
        str(args.socket), ConnectionHandler, bind_and_activate=False
    ) as server:
        server.daemon_threads = True
        # The default queue of 5 is below the evaluator's parallel sandbox runs.
        server.request_queue_size = SERVICE_BACKLOG
        server.server_bind()
        server.server_activate()
        sys.stdout.write(f"sandbox service listening on {args.socket}\n")
        sys.stdout.flush()
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
