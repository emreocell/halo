"""Modal transport of the verification: each job runs under the interpreters it names (3.6 to 3.12) in network-less sandboxes.

Judging happens on the workstation (`python -m docs_over_priors.realchange prepare|judge`); this file only moves jobs and
runs them. Modal Functions need a Python of 3.11 or newer in the image, so each interpreter is an official
`python:<exact version>-slim-bookworm` image (pinned by digest) started as a Modal Sandbox with the network blocked and
the CPU and memory of `docs_over_priors/modal/score_batch.py`.

    modal run docs_over_priors/realchange/modal_verify.py --jobs jobs.json --out runs.json [--only 3.12]
"""

import json
import sys
import time
from pathlib import Path

import modal

HARNESS = Path(__file__).resolve().parents[1] / "harness"
DRIVER = Path(__file__).resolve().with_name("container_driver.py")
LEGACY_RUNNER = Path(__file__).resolve().with_name("legacy_runner.py")
REMOTE = "/root/verify"
CPU_CORES = 8
MEMORY_MB = 4096
SANDBOX_TIMEOUT = 1800
INTERPRETERS = {
    "3.6": "python:3.6.15-slim-bullseye@sha256:28028f6c3ce569a6405909ca76e85469fbb85c9ee93acd2fe5fe13f5e5e2c412",
    "3.7": "python:3.7.17-slim-bookworm@sha256:b53f496ca43e5af6994f8e316cf03af31050bf7944e0e4a308ad86c001cf028b",
    "3.8": "python:3.8.20-slim-bookworm@sha256:1d52838af602b4b5a831beb13a0e4d073280665ea7be7f69ce2382f29c5a613f",
    "3.9": "python:3.9.25-slim-bookworm@sha256:a02e9c5406c416c504d6c9a1a306ff4080c3173f1008d192f953bd20382a2d5c",
    "3.10": "python:3.10.22-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370",
    "3.11": "python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1",
    "3.12": "python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64",
}

app = modal.App("halo-dop-realchange-verify")


def _image(reference):
    image = modal.Image.from_registry(reference)
    for name in ("sandbox_runner.py", "wire.py", "numpy_surface.py", "pandas_surface.py"):
        image = image.add_local_file(str(HARNESS / name), f"{REMOTE}/{name}")
    image = image.add_local_file(str(LEGACY_RUNNER), f"{REMOTE}/legacy_runner.py")
    return image.add_local_file(str(DRIVER), f"{REMOTE}/container_driver.py")


def run_under(version, jobs, chunk):
    """The driver's answer for every chunk of `jobs`, run one after the other in one network-less sandbox."""
    sandbox = modal.Sandbox.create(
        "sleep",
        str(SANDBOX_TIMEOUT),
        image=_image(INTERPRETERS[version]),
        app=app,
        cpu=CPU_CORES,
        memory=MEMORY_MB,
        timeout=SANDBOX_TIMEOUT,
        block_network=True,
    )
    try:
        runs, python = [], ""
        for start in range(0, len(jobs), chunk):
            process = sandbox.exec("python", f"{REMOTE}/container_driver.py", timeout=SANDBOX_TIMEOUT - 60)
            process.stdin.write(json.dumps(jobs[start : start + chunk]).encode("utf-8"))
            process.stdin.write_eof()
            process.stdin.drain()
            output = process.stdout.read()
            if process.wait() != 0:
                raise RuntimeError(f"driver failed under {version}: {process.stderr.read()[-500:]}")
            answer = json.loads(output)
            python = answer["python"]
            runs.extend(answer["runs"])
        return python, runs
    finally:
        sandbox.terminate()


@app.local_entrypoint()
def main(jobs: str, out: str, only: str = "", chunk: int = 150):
    """Run the jobs under every interpreter (or `only` one); `out` gets {version: {"python", "runs", "seconds"}}."""
    source = json.loads(Path(jobs).read_text(encoding="utf-8"))
    results = {}
    for version in INTERPRETERS:
        if only and version != only:
            continue
        # A job without `interpreters` (the pilot's) runs under every interpreter asked for.
        wanted = [job for job in source if version in job.get("interpreters", INTERPRETERS)]
        if not wanted:
            continue
        started = time.monotonic()
        python, runs = run_under(version, wanted, chunk)
        results[version] = {"python": python, "runs": runs, "seconds": round(time.monotonic() - started, 1)}
        sys.stdout.write(f"{version}: {len(runs)} runs on Python {python} in {results[version]['seconds']}s\n")
    Path(out).write_text(json.dumps(results), encoding="utf-8")
