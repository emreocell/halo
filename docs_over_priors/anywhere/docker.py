"""Docker commands for the stages and the runner that executes them, streaming masked output to a log."""

import shlex
import subprocess
import sys
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TextIO

from docs_over_priors.anywhere.credentials import mask_secrets
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.sandbox_service import SERVICE_CAPABILITIES
from docs_over_priors.hf_jobs.stages import HALO_WORKSPACE
from docs_over_priors.training_overrides import KEY_PATTERN

PACKAGE_ROOT = PurePosixPath("/opt/dop")
INPUT_ROOT = PurePosixPath("/opt/dop-input")
# Where both containers of an evaluation see its sandbox socket: short, since a unix socket path holds 107 bytes.
SANDBOX_SOCKET_ROOT = PurePosixPath("/run/dop-sandbox")
SANDBOX_SERVICE_MODULE = "docs_over_priors.harness.sandbox_service"
# Processes and threads of a sandbox container: room for every parallel child, a cap on a fork bomb.
SANDBOX_PIDS = 4096
TIMEOUT_EXIT_CODE = 124
PULL_TIMEOUT_SECONDS = 3600


@dataclass(frozen=True)
class Mount:
    host: str
    container: str
    read_only: bool = True

    def to_flag(self) -> str:
        return f"{self.host}:{self.container}" + (":ro" if self.read_only else "")


@dataclass(frozen=True)
class DockerConfig:
    image: str
    shm_size: str
    runtime: str | None
    forwarded: tuple[str, ...]


@dataclass(frozen=True)
class Job:
    """One command to run: a docker invocation, its log, and how long it may take."""

    label: str
    argv: tuple[str, ...]
    log: Path
    timeout: int
    container: str | None = None
    prefix: str = ""


Runner = Callable[[Job, Mapping[str, str], Collection[str]], int]


def _login_shell(inner: Sequence[str]) -> list[str]:
    # The package folder joins the image's own PYTHONPATH rather than replacing it.
    return ["bash", "-lc", f"export PYTHONPATH={PACKAGE_ROOT}${{PYTHONPATH:+:$PYTHONPATH}}; exec {shlex.join(inner)}"]


def _environment_flags(environment: Mapping[str, str]) -> list[str]:
    flags = []
    for variable, setting in environment.items():
        if not KEY_PATTERN.fullmatch(variable):
            raise ValueError(f"cannot set {variable!r}")
        flags += ["-e", f"{variable}={setting}"]
    return flags


def build_run_command(
    config: DockerConfig,
    *,
    name: str,
    gpu: int | None,
    mounts: Sequence[Mount],
    inner: Sequence[str],
    environment: Mapping[str, str] | None = None,
    forward_secrets: bool = False,
) -> list[str]:
    """`docker run` for one stage: the Halo image's standard flags, one GPU or none, `environment` (no secret), the
    mounts and `inner` in a login shell so `python` and `halo` resolve as in the image. With `forward_secrets` the
    configured secrets are passed by name; docker reads their values from the environment of the process that runs
    this command, and only a step that runs no model-written code may take them."""
    command = ["docker", "run", "--rm", "--name", name]
    if gpu is not None:
        command += ["--gpus", f"device={gpu}"]
    if config.runtime:
        command += [f"--runtime={config.runtime}"]
    command += [
        "--ipc=host",
        "--ulimit",
        "memlock=-1",
        "--ulimit",
        "stack=67108864",
        f"--shm-size={config.shm_size}",
        "--cap-add=SYS_PTRACE",
        *_environment_flags({CONTAINER_MARKER: "1", **(environment or {})}),
    ]
    for variable in config.forwarded if forward_secrets else ():
        if not KEY_PATTERN.fullmatch(variable):
            raise ValueError(f"cannot forward {variable!r}")
        command += ["-e", variable]
    for mount in mounts:
        command += ["-v", mount.to_flag()]
    return [*command, "-w", HALO_WORKSPACE, config.image, *_login_shell(inner)]


def build_sandbox_command(config: DockerConfig, *, name: str, mounts: Sequence[Mount], socket: str) -> list[str]:
    """`docker run -d` for the sandbox service of one evaluation: the container that runs every piece of model-written
    code. No network, no secret, no GPU, a private /tmp, and root with only `SERVICE_CAPABILITIES` under
    no-new-privileges, which runs each child as a pool user of its own; the service checks all of it before it
    listens on `socket`. `--init` reaps a process the service kills after its parent is gone. The stack and shared-memory sizes are the eval container's, so programs see the limits they
    were scored under before; no `--rm`, so the service's log outlives it (`build_logs_command`, then
    `build_remove_command`)."""
    command = ["docker", "run", "-d", "--init", "--name", name, "--network", "none", "--user", "0:0"]
    command += ["--cap-drop", "ALL"]
    for capability in SERVICE_CAPABILITIES:
        command += ["--cap-add", capability]
    command += ["--security-opt", "no-new-privileges", "--tmpfs", "/tmp"]
    command += ["--ulimit", "stack=67108864", f"--shm-size={config.shm_size}", "--pids-limit", str(SANDBOX_PIDS)]
    command += _environment_flags({CONTAINER_MARKER: "1"})
    for mount in mounts:
        command += ["-v", mount.to_flag()]
    inner = ["python", "-m", SANDBOX_SERVICE_MODULE, "--socket", socket]
    return [*command, "-w", "/tmp", config.image, *_login_shell(inner)]


def build_logs_command(name: str) -> list[str]:
    return ["docker", "logs", name]


def build_remove_command(name: str) -> list[str]:
    return ["docker", "rm", "-f", name]


def build_pull_command(image: str) -> list[str]:
    return ["docker", "pull", image]


def format_command(argv: Sequence[str]) -> str:
    return shlex.join(argv)


_console_lock = threading.Lock()


def run_streaming(
    job: Job, environment: Mapping[str, str], secrets: Collection[str], *, console: TextIO | None = None
) -> int:
    """Run `job`, writing its output masked to the log and the console; kill its container after the timeout."""
    console = console if console is not None else sys.stdout
    job.log.parent.mkdir(parents=True, exist_ok=True)
    timed_out = threading.Event()
    with (
        job.log.open("a", encoding="utf-8") as log,
        subprocess.Popen(
            job.argv,
            env=dict(environment),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process,
    ):

        def stop() -> None:
            if job.container:
                subprocess.run(["docker", "kill", job.container], capture_output=True, check=False)
            process.kill()

        def expire() -> None:
            timed_out.set()
            stop()

        timer = threading.Timer(job.timeout, expire)
        timer.start()
        try:
            for line in process.stdout:
                masked = mask_secrets(line, secrets)
                log.write(masked)
                log.flush()
                with _console_lock:
                    console.write(f"{job.prefix}{masked}")
                    console.flush()
            code = process.wait()
        except BaseException:
            stop()
            raise
        finally:
            timer.cancel()
    return TIMEOUT_EXIT_CODE if timed_out.is_set() else code
