"""Run code in the locked verify-kit containers, one journaled verdict per (runtime, code, tests).

verify-kit (`verify.py`, outside the repository) owns the container command; this module loads its `run_one` from the
kit directory and journals every verdict, so a rerun sends only what has no verdict yet. Code never runs on the host.
"""

import hashlib
import importlib.util
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from docs_over_priors.data_pipeline.jsonl import read_jsonl

RUNNER_FILE = "verify.py"
# The kit's README measures about 174 items a minute at 8 parallel containers on this class of host.
WORKERS = 8

RunOne = Callable[[str, str, str], dict]


@dataclass(frozen=True)
class Run:
    """One container run: `reference` is the code under test, `tests` the assert statements that exercise it."""

    runtime: str
    reference: str
    tests: str

    @property
    def key(self) -> str:
        digest = hashlib.sha256("\0".join((self.runtime, self.reference, self.tests)).encode("utf-8"))
        return digest.hexdigest()[:32]


def load_runner(kit: Path) -> RunOne:
    """verify-kit's `run_one(runtime, reference_code, tests_code)`; raises FileNotFoundError when the kit is absent."""
    path = kit / RUNNER_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no {RUNNER_FILE} in {kit}: pass the verify-kit directory")
    spec = importlib.util.spec_from_file_location("verifykit_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_one


def read_verdicts(journal: Path) -> dict[str, dict]:
    """The last journaled verdict of each run key; infrastructure failures are kept but rerun (see `run_all`)."""
    return {row["key"]: row["verdict"] for row in read_jsonl(journal)} if journal.exists() else {}


def run_all(runs: list[Run], journal: Path, run_one: RunOne, *, workers: int = WORKERS) -> dict[str, dict]:
    """A verdict (`passed`, `error_type`, `error_message`, `infra`) per run key.

    A run with a journaled verdict that is not an infrastructure failure is not sent again.
    """
    done = read_verdicts(journal)
    todo = list({run.key: run for run in runs if run.key not in done or done[run.key]["infra"]}.values())
    journal.parent.mkdir(parents=True, exist_ok=True)
    lock = Lock()

    def one(run: Run) -> None:
        verdict = run_one(run.runtime, run.reference, run.tests)
        with lock, journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"key": run.key, "runtime": run.runtime, "verdict": verdict}) + "\n")
            done[run.key] = verdict

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(one, todo))
    return {run.key: done[run.key] for run in runs}
