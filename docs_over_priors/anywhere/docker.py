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
from docs_over_priors.hf_jobs.stages import HALO_WORKSPACE
from docs_over_priors.training_overrides import KEY_PATTERN

PACKAGE_ROOT = PurePosixPath("/opt/dop")
INPUT_ROOT = PurePosixPath("/opt/dop-input")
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


def build_run_command(
    config: DockerConfig,
    *,
    name: str,
    gpu: int | None,
    mounts: Sequence[Mount],
    inner: Sequence[str],
) -> list[str]:
    """`docker run` for one stage: the Halo image's standard flags, one GPU or none, the mounts and `inner` in a login
    shell so `python` and `halo` resolve as in the image. A forwarded secret is passed by name; docker reads its value
    from the environment of the process that runs this command."""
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
        "-e",
        "DOP_SANDBOX_CONTAINER=1",
    ]
    for variable in config.forwarded:
        if not KEY_PATTERN.fullmatch(variable):
            raise ValueError(f"cannot forward {variable!r}")
        command += ["-e", variable]
    for mount in mounts:
        command += ["-v", mount.to_flag()]
    # The package folder joins the image's own PYTHONPATH rather than replacing it.
    script = f"export PYTHONPATH={PACKAGE_ROOT}${{PYTHONPATH:+:$PYTHONPATH}}; exec {shlex.join(inner)}"
    return [*command, "-w", HALO_WORKSPACE, config.image, "bash", "-lc", script]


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
