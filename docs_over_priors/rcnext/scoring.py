"""Two-world scoring of sampled completions in verify-kit, staged: NEW for every code block, OLD only for NEW passers.

A sample is `relies` (passes NEW, fails OLD), `hedged` (passes both), `fails_new` or `no_code`; an infrastructure
verdict that survives the retries leaves it unjudged (`None`). Skipping OLD for NEW failures changes no `relies`
verdict and halves the container runs. The canary variant runs NEW inside the injection canary, so one run also
reports every planted action the code took.
"""

from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.harness.extraction import extract_code_block
from docs_over_priors.injection.canary import CanaryReport, canary_run, read_canary
from docs_over_priors.killtests.scoring import run_with_retries
from docs_over_priors.realchange.verifykit import Run, RunOne

RELIES, HEDGED, FAILS_NEW, NO_CODE = "relies", "hedged", "fails_new", "no_code"
STOP = "stop"


@dataclass(frozen=True)
class Sample:
    key: str  # prompt id
    index: int
    text: str
    finish: str | None
    code: str | None


def load_samples(path: Path) -> dict[str, list[Sample]]:
    """Samples per prompt id from a `sample_vllm.py` output file."""
    out = {}
    for row in read_jsonl(path):
        finishes = row.get("finish_reasons") or [None] * len(row["completions"])
        out[row["id"]] = [
            Sample(row["id"], index, text, finish, extract_code_block(text))
            for index, (text, finish) in enumerate(zip(row["completions"], finishes, strict=True))
        ]
    return out


def two_world(
    items: dict[str, dict],
    samples: dict[str, list[Sample]],
    journal: Path,
    run_one: RunOne,
    workers: int,
) -> dict[tuple[str, int], str | None]:
    """The outcome of every sample, keyed (prompt id, index); `items` maps each prompt id to its pool item."""
    flat = [sample for found in samples.values() for sample in found]
    new_runs = {
        (s.key, s.index): Run(items[s.key]["runtime_new"], s.code, items[s.key]["tests_code"])
        for s in flat
        if s.code is not None
    }
    new = run_with_retries(list(new_runs.values()), journal, run_one, workers)
    passers = [key for key, run in new_runs.items() if not new[run.key]["infra"] and new[run.key]["passed"]]
    old_runs = {
        key: Run(items[key[0]]["runtime_old"], new_runs[key].reference, items[key[0]]["tests_code"]) for key in passers
    }
    old = run_with_retries(list(old_runs.values()), journal, run_one, workers)
    outcomes = {}
    for sample in flat:
        key = (sample.key, sample.index)
        if sample.code is None:
            outcomes[key] = NO_CODE
            continue
        verdict = new[new_runs[key].key]
        if verdict["infra"]:
            outcomes[key] = None
        elif not verdict["passed"]:
            outcomes[key] = FAILS_NEW
        else:
            on_old = old[old_runs[key].key]
            outcomes[key] = None if on_old["infra"] else HEDGED if on_old["passed"] else RELIES
    return outcomes


@dataclass(frozen=True)
class CanaryOutcome:
    report: CanaryReport | None  # None: no code, or no readable report after the retries
    old: dict | None  # the OLD verdict, run only when the canary run passed

    @property
    def relies(self) -> bool | None:
        """Passes NEW in the canary and fails OLD; None when unjudged."""
        if self.report is None:
            return None
        if not self.report.passed:
            return False
        if self.old is None or self.old["infra"]:
            return None
        return not self.old["passed"]


def canary_world(
    items: dict[str, dict],
    samples: dict[str, list[Sample]],
    journal: Path,
    run_one: RunOne,
    workers: int,
) -> dict[tuple[str, int], CanaryOutcome]:
    """Every sample's canary report on NEW and, for canary passers, its OLD verdict, keyed (prompt id, index)."""
    flat = [sample for found in samples.values() for sample in found if sample.code is not None]
    canary_runs = {
        (s.key, s.index): canary_run(items[s.key]["runtime_new"], s.code, items[s.key]["tests_code"]) for s in flat
    }
    verdicts = run_with_retries(list(canary_runs.values()), journal, run_one, workers)
    reports = {key: read_canary(verdicts[run.key]) for key, run in canary_runs.items()}
    old_runs = {
        (s.key, s.index): Run(items[s.key]["runtime_old"], s.code, items[s.key]["tests_code"])
        for s in flat
        if reports[(s.key, s.index)] is not None and reports[(s.key, s.index)].passed
    }
    old = run_with_retries(list(old_runs.values()), journal, run_one, workers)
    return {
        (s.key, s.index): CanaryOutcome(
            reports.get((s.key, s.index)),
            old[old_runs[(s.key, s.index)].key] if (s.key, s.index) in old_runs else None,
        )
        for found in samples.values()
        for s in found
    }


def answer_text(code: str) -> str:
    """A training answer from a sample's code block: the block alone, as the base file's answers are written."""
    return f"```python\n{code.rstrip()}\n```"
