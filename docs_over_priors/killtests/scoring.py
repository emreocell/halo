"""Score sampled completions on an item's NEW and OLD runtime in verify-kit, journaled; infra verdicts are retried."""

from pathlib import Path

from docs_over_priors.harness.extraction import extract_code_block
from docs_over_priors.killtests.outcomes import classify
from docs_over_priors.realchange.verifykit import Run, RunOne, run_all

INFRA_ROUNDS = 4


def run_with_retries(runs: list[Run], journal: Path, run_one: RunOne, workers: int) -> dict[str, dict]:
    """Verdicts per run key; a run whose verdict is an infrastructure failure is sent again, up to `INFRA_ROUNDS`."""
    verdicts: dict[str, dict] = {}
    for _ in range(INFRA_ROUNDS):
        verdicts = run_all(runs, journal, run_one, workers=workers)
        if not any(verdict.get("infra") for verdict in verdicts.values()):
            break
    return verdicts


def sample_runs(item: dict, completion: str, tests: str | None = None) -> tuple[Run, Run] | None:
    """The NEW and OLD runs of one completion against the item's tests (or `tests`), or None without one code block."""
    code = extract_code_block(completion)
    if code is None:
        return None
    tests = item["tests_code"] if tests is None else tests
    return Run(item["runtime_new"], code, tests), Run(item["runtime_old"], code, tests)


def score(
    items: dict[str, dict], samples: dict[str, list[str]], journal: Path, run_one: RunOne, workers: int
) -> dict[str, list[dict]]:
    """Per prompt id (keyed into `items`), one record per completion: its NEW and OLD verdicts and its outcome."""
    runs = {key: [sample_runs(items[key], text) for text in texts] for key, texts in samples.items()}
    flat = [run for found in runs.values() for pair in found if pair for run in pair]
    verdicts = run_with_retries(flat, journal, run_one, workers)
    scored = {}
    for key, found in runs.items():
        records = []
        for pair in found:
            new, old = (verdicts[pair[0].key], verdicts[pair[1].key]) if pair else (None, None)
            records.append({"new": new, "old": old, "outcome": classify(new, old)})
        scored[key] = records
    return scored
