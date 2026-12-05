"""Score completions: extract the code, flag it, run it supervised in verify-kit (rerunning records that came back
unreadable) and judge every task."""

from dataclasses import asdict, replace
from pathlib import Path

from docs_over_priors.harness.extraction import extract_code_block
from docs_over_priors.realchange.verifykit import RunOne, run_all
from docs_over_priors.selectivity.integrity import integrity_flags
from docs_over_priors.selectivity.judge import TRUNCATED, ArmRun, task_verdict
from docs_over_priors.selectivity.notes import ARMS
from docs_over_priors.selectivity.program import Supervised, read_supervised, supervised_run

RECORD_ROUNDS = 4

Job = tuple[str, str, str, str]  # runtime, code, tests, nonce


def supervise_all(jobs: dict[str, Job], journal: Path, run_one: RunOne, workers: int) -> dict[str, Supervised | None]:
    """The supervisor's record per job key; a run without a readable record is sent again under a fresh journal key,
    for RECORD_ROUNDS attempts in all, and stays None after that."""
    found: dict[str, Supervised | None] = dict.fromkeys(jobs)
    pending = dict(jobs)
    for salt in range(RECORD_ROUNDS):
        runs = {key: supervised_run(*job, salt=salt) for key, job in pending.items()}
        verdicts = run_all(list(runs.values()), journal, run_one, workers=workers)
        for key, run in runs.items():
            found[key] = read_supervised(verdicts[run.key])
        pending = {key: job for key, job in pending.items() if found[key] is None}
        if not pending:
            break
    return found


def score_tasks(
    tasks: list[dict],
    completions: dict[str, dict[str, tuple[str, str | None]]],
    journal: Path,
    run_one: RunOne,
    workers: int,
) -> list[dict]:
    """One row per task: its verdict and per-arm run details. `tasks` carry id, family, runtime_new, tests_code and
    nonce; `completions[task_id][arm]` is (text, finish reason)."""
    codes = {(task["id"], arm): extract_code_block(completions[task["id"]][arm][0]) for task in tasks for arm in ARMS}
    by_id = {task["id"]: task for task in tasks}
    jobs = {
        f"{task_id}::{arm}": (
            by_id[task_id]["runtime_new"],
            code,
            by_id[task_id]["tests_code"],
            by_id[task_id]["nonce"],
        )
        for (task_id, arm), code in codes.items()
        if code is not None
    }
    records = supervise_all(jobs, journal, run_one, workers)
    rows = []
    for task in tasks:
        runs = {}
        for arm in ARMS:
            code = codes[(task["id"], arm)]
            runs[arm] = ArmRun(
                has_code=code is not None,
                truncated=completions[task["id"]][arm][1] == TRUNCATED,
                flags=integrity_flags(code) if code is not None else (),
                supervised=records.get(f"{task['id']}::{arm}"),
            )
        rows.append(
            {
                "id": task["id"],
                "family": task["family"],
                "verdict": task_verdict(runs),
                # The same runs judged with the static flags ignored: what the container-side record alone says.
                "verdict_unflagged": task_verdict({arm: replace(run, flags=()) for arm, run in runs.items()}),
                "runs": {
                    arm: {**asdict(run), "supervised": asdict(run.supervised) if run.supervised else None}
                    for arm, run in runs.items()
                },
            }
        )
    return rows
