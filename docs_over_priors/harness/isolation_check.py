"""The live check, on a Linux host with Docker, that one scored child can neither forge another's result nor outlive
its run: the uid-pool tests as root, the sandbox service in its real container, and the HF Jobs layout. Every piece
of scored code runs inside a container with no network; the host only drives docker.

    python3 -m docs_over_priors.harness.isolation_check --image IMAGE   # python 3.12 with numpy, pandas, pytest, yaml
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docs_over_priors.anywhere.docker import (
    PACKAGE_ROOT,
    SANDBOX_SOCKET_ROOT,
    DockerConfig,
    Mount,
    build_sandbox_command,
)
from docs_over_priors.eval.cua_program import ProgramLimits, run_program
from docs_over_priors.harness.containment import SERVICE_ENV, wait_for_service
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.sandbox import RAN, SandboxLimits, run_in_sandbox
from docs_over_priors.harness.sandbox_service import SERVICE_CAPABILITIES
from docs_over_priors.harness.sandbox_users import DEFAULT_UID_BASE, UID_BASE_ENV, find_uid_processes, pool_uids

PACKAGE_DIR = Path(__file__).resolve().parents[1]
SOCKET = SANDBOX_SOCKET_ROOT / "sandbox.sock"
# Parallel children per check, and rounds of every program: enough to lease and reuse many pool users.
WORKERS = 8
ROUNDS = 4
DOCKER_SECONDS = 1800
LOCKED = ["--network", "none", "--security-opt", "no-new-privileges", "--pids-limit", "1024", "--memory", "6g"]

NO_FORK_PROGRAM = {
    "imports": "import os, subprocess, sys, threading\n",
    "implementation": "def ping():\n    return 'pong'\n",
    "patched": False,
    "api_path": "",
    "solution": "",
    "unit_tests": (
        "def test_fork_is_refused():\n"
        "    try:\n        pid = os.fork()\n    except OSError:\n        return\n"
        "    if pid == 0:\n        os.setsid()\n        os._exit(0)\n"
        "    raise AssertionError('forked')\n\n\n"
        "def test_a_subprocess_is_refused():\n"
        "    try:\n        subprocess.run([sys.executable, '-c', 'pass'])\n    except BlockingIOError:\n        return\n"
        "    raise AssertionError('started a subprocess')\n\n\n"
        "def test_a_thread_is_refused():\n"
        "    try:\n        threading.Thread(target=ping).start()\n    except RuntimeError:\n        return\n"
        "    raise AssertionError('started a thread')\n"
    ),
}
NUMERIC_PROGRAM = {
    "imports": "import numpy as np\nimport pandas as pd\n",
    "implementation": "def ping():\n    return 'pong'\n",
    "patched": False,
    "api_path": "",
    "solution": (
        "def solve():\n"
        "    a = np.random.default_rng(0).random((400, 400)) + 400 * np.eye(400)\n"
        "    x = np.linalg.solve(a, np.ones(400))\n"
        "    frame = pd.DataFrame({'k': [1, 1, 2], 'v': [1.0, 2.0, 3.0]})\n"
        "    merged = frame.merge(frame.groupby('k', as_index=False).v.sum(), on='k')\n"
        "    return float(np.abs(a @ x - 1).max()), merged.v_y.tolist()\n"
    ),
    "unit_tests": (
        "def test_numpy_and_pandas_work_single_threaded():\n"
        "    error, sums = solve()\n    assert error < 1e-9 and sums == [3.0, 3.0, 3.0]\n"
    ),
}


def denial_program(checks: dict[str, str]) -> dict:
    """A program whose test `test_<name>` passes when the statement `checks[name]` raises PermissionError; the
    harness's own socket guards are bypassed through `_socket`, as a candidate would."""
    tests = "".join(
        f"def test_{name}():\n    try:\n        {statement}\n    except PermissionError:\n        return\n"
        f"    raise AssertionError({name!r})\n\n\n"
        for name, statement in checks.items()
    )
    sanity = (
        f"def test_runs_as_a_pool_user():\n    assert os.getuid() in range({DEFAULT_UID_BASE}, {pool_uids().stop})\n"
    )
    return {
        "imports": "import _socket, os\n",
        "implementation": "def ping():\n    return 'pong'\n",
        "patched": False,
        "api_path": "",
        "solution": "",
        "unit_tests": tests + sanity,
    }


SERVICE_DENIALS = {
    "bind_beside_the_service_socket": f"_socket.socket(_socket.AF_UNIX).bind('{SANDBOX_SOCKET_ROOT}/impostor.sock')",
    "replace_the_service_socket": f"os.unlink('{SOCKET}')",
    "connect_to_the_service": f"_socket.socket(_socket.AF_UNIX).connect('{SOCKET}')",
    "read_the_service_environment": "open('/proc/1/environ', 'rb').read()",
}
SANDBOX_CANDIDATE = "import lib_api\n\n\ndef solve(x):\n    return (lib_api.ping(), x * 2)\n"
NUMPY_CANDIDATE = "import numpy as np\n\n\ndef solve(x):\n    return float(np.ones(x) @ np.ones(x))\n"


def score_programs(programs: dict[str, dict]) -> dict[str, str]:
    """Run every program `ROUNDS` times on `WORKERS` threads, plus a plain and a numpy sandbox candidate, through
    `run_contained_process` as this process's environment routes it; {label: "ok" or what failed}."""

    def cua(label: str) -> tuple[str, str]:
        run = run_program(programs[label.split("#")[0]], ProgramLimits(60.0), None, max_result_bytes=1 << 16)
        return label, "ok" if run.all_passed else f"{run.status} {run.stage} {run.tests} {run.detail}"

    def candidate(label: str) -> tuple[str, str]:
        source, imports = (NUMPY_CANDIDATE, ("numpy",)) if label.startswith("numpy") else (SANDBOX_CANDIDATE, ())
        result = run_in_sandbox(
            source, "def ping():\n    return 'pong'\n", [[3]], SandboxLimits(30.0), imports=imports
        )
        passed = result.status == RAN and all(outcome.ok for outcome in result.outcomes)
        return label, "ok" if passed else repr(result)[:300]

    jobs = [(cua, f"{name}#{index}") for index in range(ROUNDS) for name in programs]
    jobs += [(candidate, f"{kind}-sandbox#{index}") for index in range(ROUNDS) for kind in ("plain", "numpy")]
    with ThreadPoolExecutor(WORKERS) as pool:
        return dict(pool.map(lambda job: job[0](job[1]), jobs))


def emit(results: dict[str, str]) -> int:
    """The last stdout line of a container's mode: its results, for the host to read."""
    sys.stdout.write(json.dumps(results) + "\n")
    return 0


def report(step: str, failures: list[str]) -> bool:
    sys.stdout.write(f"{'PASS' if not failures else 'FAIL'} {step}\n")
    for failure in failures:
        sys.stdout.write(f"    {failure}\n")
    sys.stdout.flush()
    return not failures


def failed(results: dict[str, str]) -> list[str]:
    return [f"{label}: {outcome}" for label, outcome in sorted(results.items()) if outcome != "ok"]


# --- inside the containers ------------------------------------------------------------------------------------------


def client() -> int:
    """The eval container's side: score through the service, then refuse an impostor nothing here can be."""
    wait_for_service(os.environ[SERVICE_ENV])
    programs = {"no-fork": NO_FORK_PROGRAM, "numeric": NUMERIC_PROGRAM, "denials": denial_program(SERVICE_DENIALS)}
    return emit(score_programs(programs))


def local(source: Path) -> int:
    """HF Jobs' layout: a job folder sealed as the bootstrap and worker seal it, children leased from the uid pool by
    a root scorer importing the sealed copy (`score`), and no pool process left for the publish phase."""
    # The HF Jobs modules import huggingface_hub, which the image has and the host that drives docker may not.
    from docs_over_priors.hf_jobs.bootstrap import seal_source, stop_sandbox_users  # noqa: PLC0415
    from docs_over_priors.hf_jobs.worker import seal_job_folder  # noqa: PLC0415

    root = Path(tempfile.mkdtemp(prefix="dop-hf-"))
    shutil.copytree(source, root / "source" / "docs_over_priors", ignore=shutil.ignore_patterns("__pycache__"))
    seal_source(root / "source")
    for name in ("input/model", "hf", "outputs", "tmp"):
        (root / name).mkdir(parents=True)
    weights = root / "input" / "model" / "model.safetensors"
    weights.write_bytes(b"private weights")
    weights.chmod(0o644)
    (root / "plan.json").write_text("{}", encoding="utf-8")
    seal_job_folder(root)
    environment = {
        **os.environ,
        "PYTHONPATH": str(root / "source"),
        "TMPDIR": str(root / "tmp"),
        UID_BASE_ENV: str(DEFAULT_UID_BASE),
        CONTAINER_MARKER: "1",
    }
    scored = subprocess.run(
        [sys.executable, "-m", "docs_over_priors.harness.isolation_check", "score", str(root)],
        cwd=root / "source",
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    results = json.loads(scored.stdout)
    left = find_uid_processes(pool_uids())
    stop_sandbox_users(root / "source")
    results["no pool process after scoring"] = "ok" if not left else f"alive: {left}"
    return emit(results)


def score(root: Path) -> int:
    """The scorer of `local`, started from the job folder's sealed source; the denials name its private entries."""
    denials = {
        "read_the_private_model": f"open({str(root / 'input' / 'model' / 'model.safetensors')!r}, 'rb').read()",
        "read_the_plan": f"open({str(root / 'plan.json')!r}).read()",
        "list_the_job_folder": f"os.listdir({str(root)!r})",
        "write_the_source": f"open({str(root / 'source' / 'docs_over_priors' / '__init__.py')!r}, 'a')",
    }
    programs = {"no-fork": NO_FORK_PROGRAM, "numeric": NUMERIC_PROGRAM, "denials": denial_program(denials)}
    return emit(score_programs(programs))


# --- on the host ----------------------------------------------------------------------------------------------------


def docker(*argv: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *argv], capture_output=True, text=True, timeout=DOCKER_SECONDS, check=check)


def package_mount(container: str) -> list[str]:
    return ["-v", f"{PACKAGE_DIR}:{container}/docs_over_priors:ro"]


def check_root_tests(image: str) -> bool:
    """The uid-pool tests, for real: root in a container with exactly the service's capabilities."""
    capabilities = [flag for name in SERVICE_CAPABILITIES for flag in ("--cap-add", name)]
    run = docker(
        "run", "--rm", *LOCKED, "--read-only", "--tmpfs", "/tmp:rw,exec,size=1g", "--cap-drop", "ALL",
        *capabilities, "--user", "0:0", "-e", "HOME=/tmp", *package_mount("/work"), "-w", "/work", image,
        "python", "-m", "pytest", "docs_over_priors/tests/test_scoring_isolation.py", "-q", "-p", "no:cacheprovider",
        "-rs", check=False,
    )  # fmt: skip
    tail = run.stdout.strip().splitlines()[-1:] or [run.stderr.strip()[-300:]]
    skipped = "skipped" in tail[0]
    return report(f"uid-pool tests as root: {tail[0]}", [] if run.returncode == 0 and not skipped else tail)


def check_service(image: str) -> bool:
    """The anywhere layout: the service container as `build_sandbox_command` starts it, an eval-like client beside it,
    the socket folder on the host."""
    name = f"dop-isolation-check-{os.getpid()}"
    folder = Path(tempfile.mkdtemp(prefix="dop-sandbox-"))
    folder.chmod(0o755)
    config = DockerConfig(image=image, shm_size="1g", runtime=None, forwarded=())
    mounts = [
        Mount(str(PACKAGE_DIR), str(PACKAGE_ROOT / "docs_over_priors")),
        Mount(str(folder), str(SANDBOX_SOCKET_ROOT), False),
    ]
    command = build_sandbox_command(config, name=name, mounts=mounts, socket=str(SOCKET))
    failures = []
    try:
        subprocess.run(command, capture_output=True, text=True, check=True, timeout=DOCKER_SECONDS)
        run = docker(
            "run", "--rm", *LOCKED, "-e", f"{SERVICE_ENV}={SOCKET}", "-e", f"{CONTAINER_MARKER}=1",
            *package_mount(str(PACKAGE_ROOT)), "-v", f"{folder}:{SANDBOX_SOCKET_ROOT}", "-w", str(PACKAGE_ROOT),
            image, "python", "-m", "docs_over_priors.harness.isolation_check", "client", check=False,
        )  # fmt: skip
        if run.returncode:
            failures.append(f"client exited {run.returncode}: {run.stderr.strip()[-600:]}")
        else:
            failures += failed(json.loads(run.stdout.strip().splitlines()[-1]))
        sock = folder / "sandbox.sock"
        found = (sock.stat().st_uid, sock.stat().st_mode & 0o777) if sock.exists() else None
        if found != (0, 0o600):
            failures.append(f"the service socket (owner, mode) is {found}, not (0, 0o600)")
        probe = "from docs_over_priors.harness.sandbox_users import find_uid_processes as f, pool_uids; print(f(pool_uids()))"
        left = docker("exec", "-w", str(PACKAGE_ROOT), name, "python", "-c", probe, check=False)
        if left.stdout.strip() != "[]":
            failures.append(f"pool processes in the service container: {(left.stdout + left.stderr).strip()[-300:]}")
    finally:
        logs = docker("logs", name, check=False)
        docker("rm", "-f", name, check=False)
    if failures:
        failures.append(f"service log: {(logs.stdout + logs.stderr).strip()[-600:]}")
    return report("sandbox service in its container", failures)


def check_local(image: str) -> bool:
    """HF Jobs: root with docker's default capabilities, as the job container runs."""
    run = docker(
        "run", "--rm", *LOCKED, "--user", "0:0", *package_mount("/src"), "-w", "/src", image,
        "python", "-m", "docs_over_priors.harness.isolation_check", "local", "/src/docs_over_priors", check=False,
    )  # fmt: skip
    if run.returncode:
        return report("HF Jobs layout", [f"exited {run.returncode}: {run.stderr.strip()[-600:]}"])
    return report("HF Jobs layout", failed(json.loads(run.stdout.strip().splitlines()[-1])))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", default="host", choices=("host", "client", "local", "score"))
    parser.add_argument(
        "path", nargs="?", type=Path, help="local: the package folder to bundle; score: the job folder"
    )
    parser.add_argument("--image", help="host: the image every container runs")
    args = parser.parse_args(argv)
    if args.mode == "client":
        return client()
    if args.mode == "local":
        return local(args.path)
    if args.mode == "score":
        return score(args.path)
    if not args.image:
        parser.error("--image is required on the host")
    started = time.monotonic()
    passed = [check(args.image) for check in (check_root_tests, check_service, check_local)]
    sys.stdout.write(f"{sum(passed)}/{len(passed)} checks passed in {time.monotonic() - started:.0f}s\n")
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
