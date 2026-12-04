"""Run sandbox requests under THIS interpreter inside a verification container; standard library only, Python 3.6+.

    python container_driver.py < jobs.json > runs.json

`jobs` is a JSON list of {"job", "candidate", "shim", "entry_point", "calls", "allowed_imports", "timeout_seconds",
"memory_bytes"}. Each one starts a fresh interpreter on the harness's `sandbox_runner.py` (next to this file's copy of the
harness), which applies the same guards and resource limits as `docs_over_priors.harness.sandbox`, and reports what the
runner answered. The parent never sees expected values: judging happens on the workstation.
"""

import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
# Copied next to this file in the container; in the repository it lives in the harness package.
# Python 3.6 to 3.8 cannot read the runner's annotations (and 3.6, 3.7 have no audit hook): `legacy_runner.py` starts it.
RUNNER_NAME = "sandbox_runner.py" if sys.version_info >= (3, 9) else "legacy_runner.py"
RUNNER = next(
    path
    for path in (
        os.path.join(HERE, RUNNER_NAME),
        os.path.join(HERE, os.pardir, "harness", RUNNER_NAME),
        os.path.join(HERE, os.pardir, "realchange", RUNNER_NAME),
    )
    if os.path.exists(path)
)
WORKERS = 8
MAX_RESULT_BYTES = 1024 * 1024
MAX_DETAIL_CHARS = 300


def _result(job, status, detail="", outcomes=None):
    return {"job": job["job"], "status": status, "detail": detail[:MAX_DETAIL_CHARS], "outcomes": outcomes or []}


def _kill(process):
    try:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_job(job):
    nonce = secrets.token_hex(16)
    timeout = float(job["timeout_seconds"])
    request = {
        "nonce": nonce,
        "shim": job["shim"],
        "candidate": job["candidate"],
        "entry_point": job["entry_point"],
        "calls": job["calls"],
        "memory_bytes": job["memory_bytes"],
        "cpu_seconds": int(timeout) + 2,
        "allowed_imports": job["allowed_imports"],
        "numpy": None,
        "pandas": None,
    }
    environment = {"PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}
    with tempfile.TemporaryDirectory(prefix="realchange-") as workdir:
        process = subprocess.Popen(
            [sys.executable, "-S", "-s", "-B", RUNNER],
            cwd=workdir,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate((json.dumps(request) + "\n").encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill(process)
            process.communicate()
            return _result(job, "timeout", f"no result within {timeout}s")
        finally:
            _kill(process)
    prefix = (nonce + " ").encode("ascii")
    framed = [line for line in stdout[:MAX_RESULT_BYTES].splitlines() if line.startswith(prefix)]
    if len(framed) != 1:
        tail = stderr.decode("utf-8", "replace").strip()[-MAX_DETAIL_CHARS:]
        return _result(job, "crashed", f"exit code {process.returncode}: no result line; {tail}")
    try:
        payload = json.loads(framed[0][len(prefix) :])
    except ValueError as error:
        return _result(job, "crashed", f"malformed result: {error}")
    return _result(job, payload["status"], str(payload.get("detail", "")), payload.get("outcomes"))


def run_jobs(jobs):
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(run_job, jobs))


def main():
    jobs = json.load(sys.stdin)
    runs = run_jobs(jobs)
    json.dump({"python": sys.version.split()[0], "runs": runs}, sys.stdout)


if __name__ == "__main__":
    main()
