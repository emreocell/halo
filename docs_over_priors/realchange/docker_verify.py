"""Run container-driver jobs in the local verify-kit images, the key-free counterpart of `modal_verify`.

    python -m docs_over_priors.realchange.docker_verify --jobs DIR/jobs-N.json --out DIR/runs-N.json [--only 3.12]

Each interpreter's jobs go, in chunks, to a `verifykit/pyXY` container under verify-kit's lockdown, with more memory
and CPU for the driver's eight sandboxed jobs at a time; the output matches `modal_verify`'s.
"""

import argparse
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

from docs_over_priors.realchange.verification import INTERPRETERS as VERSIONS

HARNESS = Path(__file__).resolve().parents[1] / "harness"
DRIVER = Path(__file__).resolve().with_name("container_driver.py")
LEGACY_RUNNER = Path(__file__).resolve().with_name("legacy_runner.py")
HARNESS_FILES = ("sandbox_runner.py", "wire.py", "numpy_surface.py", "pandas_surface.py")
REMOTE = "/verify"
INTERPRETERS = {version: f"verifykit/py{version.replace('.', '')}" for version in VERSIONS}
CHUNK = 150
CHUNK_TIMEOUT_SECONDS = 1800
LOCKDOWN = (
    "--rm", "-i", "--pull", "never", "--network", "none", "--read-only",
    "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=256m", "--memory", "4g", "--memory-swap", "4g", "--cpus", "8",
    "--pids-limit", "64", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
)  # fmt: skip


def docker_command(image: str, container: str) -> list[str]:
    mounts = [HARNESS / name for name in HARNESS_FILES] + [LEGACY_RUNNER, DRIVER]
    volumes = [part for source in mounts for part in ("-v", f"{source}:{REMOTE}/{source.name}:ro")]
    return ["docker", "run", "--name", container, *LOCKDOWN, *volumes, image, "python", f"{REMOTE}/{DRIVER.name}"]


def run_under(version: str, jobs: list[dict], chunk: int = CHUNK) -> tuple[str, list[dict]]:
    """The driver's Python version and its run of every job, in chunks; raises RuntimeError when a chunk fails."""
    runs, python = [], ""
    for start in range(0, len(jobs), chunk):
        container = f"dop-driver-{uuid.uuid4().hex[:12]}"
        try:
            process = subprocess.run(
                docker_command(INTERPRETERS[version], container),
                input=json.dumps(jobs[start : start + chunk]).encode("utf-8"),
                capture_output=True,
                timeout=CHUNK_TIMEOUT_SECONDS,
                check=False,
            )
        finally:
            # `--rm` removes a container that exits; one the timeout left running is removed here.
            subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=False)
        if process.returncode != 0:
            raise RuntimeError(f"driver failed under {version}: {process.stderr.decode('utf-8', 'replace')[-500:]}")
        answer = json.loads(process.stdout)
        python = answer["python"]
        runs.extend(answer["runs"])
    return python, runs


def run_jobs(jobs: list[dict], only: str = "", chunk: int = CHUNK) -> dict[str, dict]:
    """{version: {"python", "runs", "seconds"}} for every interpreter a job asks for (all of them without a list)."""
    results = {}
    for version in INTERPRETERS:
        if only and version != only:
            continue
        wanted = [job for job in jobs if version in job.get("interpreters", INTERPRETERS)]
        if not wanted:
            continue
        started = time.monotonic()
        python, runs = run_under(version, wanted, chunk)
        results[version] = {"python": python, "runs": runs, "seconds": round(time.monotonic() - started, 1)}
        sys.stdout.write(f"{version}: {len(runs)} runs on Python {python} in {results[version]['seconds']}s\n")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.realchange.docker_verify", description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", default="", help="run only this interpreter's jobs")
    parser.add_argument("--chunk", type=int, default=CHUNK, help="jobs per container")
    args = parser.parse_args(argv)
    results = run_jobs(json.loads(args.jobs.read_text(encoding="utf-8")), args.only, args.chunk)
    args.out.write_text(json.dumps(results), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
