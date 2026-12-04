"""The queue: train every selected candidate and evaluate it with the final-run flags plus the side-effect pass.

Per candidate three steps, each with a marker in the results folder (so a rerun skips what finished and redoes what
an input change made stale): `train-<name>` (`adapter-<name>` for an adapter candidate, which is only made ready for
the evaluator), `eval-<name>` (final flags: seeds 0 1 2, n 128, difficulty 3, mixed,
pools all, four externals, 670 CodeUpdateArena items at 3 samples) and `eval-<name>-side-effects` (MBPP test and
FaithfulnessQA, greedy, external-only). A failed candidate does not stop the others. Before anything starts the
estimate of the pending steps is compared with `--max-usd` and a larger one refuses the run.
"""

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.anywhere.candidates import Candidate, Manifest, verify_manifest
from docs_over_priors.anywhere.evals import (
    FINAL_CUA_ITEMS,
    FINAL_CUA_SAMPLES,
    QUEUE_SIDE_EFFECT_EXTERNALS,
    build_final_arguments,
    build_side_effect_arguments,
)
from docs_over_priors.anywhere.pipeline import SIDE_SUFFIX, fingerprint, run_step
from docs_over_priors.anywhere.queue_backends import COMPLETIONS_NAME, FINAL, RESULT_NAME, SIDE, Backend, StepContext
from docs_over_priors.eval.settings import DEFAULT_SEEDS
from docs_over_priors.modal.experiment import (
    EVAL_FIXED_SECONDS,
    EVAL_SECONDS_NATURAL,
    EVAL_SECONDS_PER_CUA_ITEM,
    EVAL_SECONDS_PER_SEED_AT_128,
    TRAIN_FIXED_SECONDS,
    TRAIN_SECONDS_PER_ROW,
)
from docs_over_priors.modal.experiment_errors import ExperimentError, StepFailed
from docs_over_priors.modal.experiment_workspace import Workspace

# MBPP test (500 tasks) and FaithfulnessQA (1000 rows), greedy, one seed: a rough figure, like the pilot timings above.
SIDE_EFFECT_EVAL_SECONDS = 900.0
# Upload and CPU merge of an 8B LoRA adapter, priced at the training rate: a rough upper figure.
ADAPTER_SECONDS = 900.0
ADAPTER = "adapter"
SECONDS_PER_HOUR = 3600


class CostRefused(ExperimentError):
    pass


@dataclass(frozen=True)
class Step:
    """One unit of work: a marker name, the files it must leave in the results folder, and its cost estimate."""

    name: str
    candidate: Candidate
    kind: str  # "train", ADAPTER, FINAL or SIDE
    outputs: tuple[Path, ...]
    token: str
    seconds: float
    usd: float


def eval_arguments(kind: str) -> list[str]:
    if kind == FINAL:
        return build_final_arguments()
    return build_side_effect_arguments(QUEUE_SIDE_EFFECT_EXTERNALS)


def step_name(candidate: Candidate, kind: str) -> str:
    if kind in ("train", ADAPTER):
        return f"{kind}-{candidate.name}"
    return f"eval-{candidate.name}" + (SIDE_SUFFIX if kind == SIDE else "")


def model_kind(candidate: Candidate) -> str:
    """The step that yields the model to evaluate: training, or readying an existing adapter."""
    return "train" if candidate.adapter is None else ADAPTER


def estimate_seconds(candidate: Candidate, kind: str) -> float:
    if kind == "train":
        return TRAIN_FIXED_SECONDS + TRAIN_SECONDS_PER_ROW["sft"] * candidate.rows
    if kind == ADAPTER:
        return ADAPTER_SECONDS
    if kind == SIDE:
        return SIDE_EFFECT_EVAL_SECONDS
    return (
        EVAL_FIXED_SECONDS
        + EVAL_SECONDS_PER_SEED_AT_128 * len(DEFAULT_SEEDS)
        + EVAL_SECONDS_PER_CUA_ITEM * FINAL_CUA_ITEMS * FINAL_CUA_SAMPLES
        + EVAL_SECONDS_NATURAL
    )


class Queue:
    def __init__(
        self,
        manifest: Manifest,
        backend: Backend,
        results_dir: Path,
        *,
        say: Callable[[str], None] = print,
        dry_run: bool = False,
        max_usd: float | None = None,
        only: list[str] | None = None,
    ):
        self.manifest = manifest
        self.backend = backend
        self.results_dir = results_dir
        self.workspace = Workspace(results_dir)
        self.say = say
        self.dry_run = dry_run
        self.max_usd = max_usd
        self.candidates = manifest.select(only)
        self.states: dict[str, dict] = {}

    def result_files(self, name: str, kind: str) -> tuple[Path, Path]:
        suffix = SIDE_SUFFIX if kind == SIDE else ""
        return self.results_dir / f"eval_{name}{suffix}.json", self.results_dir / f"completions_{name}{suffix}.jsonl"

    def state_file(self, candidate: Candidate) -> Path:
        return self.results_dir / f"train_{candidate.name}.json"

    def steps(self) -> list[Step]:
        """Every step of the selected candidates, with the marker token of its current inputs."""
        steps = []
        for candidate in self.candidates:
            base = {"backend": self.backend.name, **self.backend.fingerprint(), "dataset": candidate.sha256}
            base["overrides"] = list(candidate.overrides)
            for kind in (model_kind(candidate), FINAL, SIDE):
                evaluation = kind in (FINAL, SIDE)
                outputs = self.result_files(candidate.name, kind) if evaluation else (self.state_file(candidate),)
                flags = {"arguments": eval_arguments(kind)} if evaluation else {}
                seconds = estimate_seconds(candidate, kind)
                usd = seconds / SECONDS_PER_HOUR * self.backend.usd_per_hour[evaluation]
                name = step_name(candidate, kind)
                steps.append(Step(name, candidate, kind, outputs, fingerprint({**base, **flags}), seconds, usd))
        return steps

    def is_pending(self, step: Step) -> bool:
        return self.dry_run or not (
            self.workspace.is_done(step.name, step.token) and all(path.is_file() for path in step.outputs)
        )

    def guard_cost(self, steps: list[Step]) -> float:
        """Print the estimate of the pending steps; refuse when it is above `--max-usd` (or a paid run has none)."""
        pending = [step for step in steps if self.is_pending(step)]
        total = sum(step.usd for step in pending)
        self.say(f"estimate ({self.backend.name}, list price, rough): {len(pending)} steps, about {total:.2f} USD")
        for step in pending:
            self.say(f"  {step.name:<28}{step.seconds / 60:>7.1f} min  ~{step.usd:>6.2f} USD")
        if self.dry_run:
            return total
        if self.max_usd is None and self.backend.paid:
            raise CostRefused(
                f"the {self.backend.name} backend is paid: pass --max-usd (the estimate is {total:.2f} USD)"
            )
        if self.max_usd is not None and total > self.max_usd:
            raise CostRefused(
                f"the estimate of {total:.2f} USD is above --max-usd {self.max_usd:.2f}: nothing was started"
            )
        return total

    def run(self) -> int:
        """Run the pending steps; returns 0, or 1 when a candidate failed."""
        verify_manifest(self.manifest, self.candidates)
        steps = self.steps()
        self.guard_cost(steps)
        failures: dict[str, str] = {}
        context = StepContext(self.results_dir, self.say, self.dry_run)
        for candidate in self.candidates:
            seed = "default" if candidate.seed is None else candidate.seed
            what = f"adapter {candidate.adapter}" if candidate.adapter else f"{candidate.rows} rows, seed {seed}"
            self.say(f"== {candidate.label} ({candidate.name}): {what}")
            try:
                for step in (s for s in steps if s.candidate is candidate):
                    run_step(
                        self.workspace, step.name, list(step.outputs), step.token,
                        lambda step=step: self.perform(step, context),
                        say=self.say, dry_run=self.dry_run,
                    )  # fmt: skip
            except (StepFailed, ValueError, FileNotFoundError, OSError) as error:
                failures[candidate.name] = str(error)
                self.say(f"FAILED {candidate.name}: {error}")
        self.say(f"results: {self.results_dir}")
        if failures:
            self.say(f"failed candidates: {', '.join(failures)} (rerun the same command to resume)")
        return 1 if failures else 0

    def perform(self, step: Step, context: StepContext) -> None:
        candidate = step.candidate
        if step.kind in ("train", ADAPTER):
            prepare = self.backend.train if step.kind == "train" else self.backend.prepare_adapter
            self.states[candidate.name] = prepare(candidate, context)
            if not self.dry_run:
                self.results_dir.mkdir(parents=True, exist_ok=True)
                state = json.dumps(self.states[candidate.name], indent=2)
                self.state_file(candidate).write_text(f"{state}\n", encoding="utf-8")
            return
        staging = self.results_dir / "staging" / f"{candidate.name}-{step.kind}"
        self.backend.evaluate(
            candidate, step.kind, eval_arguments(step.kind), self.train_state(candidate), staging, context
        )
        if self.dry_run:
            return
        for source, target in zip((staging / RESULT_NAME, staging / COMPLETIONS_NAME), step.outputs, strict=True):
            if not source.is_file():
                raise StepFailed(f"{step.name}: the backend left no {source.name}")
            shutil.move(str(source), target)
        shutil.rmtree(staging, ignore_errors=True)

    def train_state(self, candidate: Candidate) -> dict:
        """The state of this run's train (or adapter) step, else the one a finished earlier run saved."""
        if candidate.name in self.states:
            return self.states[candidate.name]
        file = self.state_file(candidate)
        if not file.is_file():
            raise StepFailed(f"{candidate.name}: no training state at {file}; the train step has not finished")
        return json.loads(file.read_text(encoding="utf-8"))
