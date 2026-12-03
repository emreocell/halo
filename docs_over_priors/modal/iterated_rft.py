r"""Iterated rejection fine-tuning, the Docs-over-Priors final recipe, as one resumable command.

Round 1 samples the base model on the train prompts, round r > 1 samples the adapter of round r - 1 on the same
prompts. Each round scores its samples in the Modal score_batch container, mixes its replay file into its RFT rows and
trains a LoRA adapter from the base model on Hugging Face Jobs. `--replay` takes one file for every round or exactly
one file per round. The base model and every round's adapter are then evaluated on Hugging Face Jobs and compared item
by item. Outputs, logs and markers share one results folder outside the repository, so a re-run with the same
arguments skips every finished stage.

    python -m docs_over_priors.modal.iterated_rft --name final-recipe --replay general_sft.jsonl general_sft_v2.jsonl

The submitted model ("wide-rationale") adds a final stage to the last round, from two published files and no API key:
`--teacher-rows` appends verified teacher rows to the round's RFT rows before the replay is mixed in, and `--rationale`
then prefixes each answer it knows with its rationale comment (see `docs_over_priors.modal.final_rows`). A file made
for other items is refused before the first GPU stage, and the manifest records the sha256 of each file:

    python -m docs_over_priors.modal.iterated_rft --name final-recipe \
        --replay general_sft.jsonl general_sft_v2.jsonl \
        --teacher-rows teacher_rows.jsonl --rationale rationale_annotations.jsonl

`docs_over_priors.distill` lists the commands that wrote the two files from the teacher API.
"""

import argparse
import json
import math
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.build.generation import MIXED, PRESENTATION_CHOICES
from docs_over_priors.build.splits import BOTH_POOLS, POOL_CHOICES
from docs_over_priors.catalog import LEVELS
from docs_over_priors.data_pipeline.cli import REJECTION_SFT_FILE
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.data_pipeline.records import load_items
from docs_over_priors.eval import general_slice, humaneval
from docs_over_priors.eval.paired import compare_runs, format_report
from docs_over_priors.eval.run_eval import EXTERNAL_EVALS, ExternalNames
from docs_over_priors.eval.settings import DEFAULT_BATCH_SIZE, DEFAULT_ITEMS, DEFAULT_SEEDS
from docs_over_priors.hf_jobs.stages import ARTIFACT_URI
from docs_over_priors.modal import experiment as exp
from docs_over_priors.modal import final_rows
from docs_over_priors.modal.experiment_errors import ExperimentError, StepFailed
from docs_over_priors.modal.experiment_workspace import file_digest, validate_extra_sft
from docs_over_priors.modal.replay_datasets import finalize_datasets, load_replay_rows

HF_CLIENT = (
    "uv",
    "run",
    "--no-project",
    "--with",
    "huggingface_hub==2.5.0",
    "python",
    "-m",
    "docs_over_priors.hf_jobs",
)
RFT_METHOD = "rft"
FINAL_REPORT = "final_stage.json"
BASE_LABEL = "base"
MODAL_SAMPLER, HF_SAMPLER = "modal", "hf"
RECIPE_EXTERNAL = (exp.EXTERNAL_EVAL, exp.NATURAL_EVAL, general_slice.NAME, humaneval.NAME)
ADAPTER_URI = re.compile(re.escape(ARTIFACT_URI) + r"\S+/outputs/adapter")
# Rough H200 timings of the HF jobs that ran this recipe; the cost guard needs only their order of magnitude.
HF_SAMPLE_FIXED_SECONDS = 300.0
HF_SAMPLE_COMPLETIONS_PER_SECOND = 60.0
HF_TRAIN_FIXED_SECONDS = 120.0
HF_TRAIN_SECONDS_PER_ROW = 0.27
HF_EVAL_FIXED_SECONDS = 300.0
HF_EVAL_SECONDS_PER_SEED_AT_128 = 200.0
HF_EVAL_SECONDS_PER_CUA_SAMPLE = 1.15
HF_EVAL_SECONDS_PER_EXTERNAL = {exp.NATURAL_EVAL: 60.0, general_slice.NAME: 120.0, humaneval.NAME: 180.0}


@dataclass(frozen=True)
class HfFlavor:
    gpu: str
    usd_per_hour: float
    speed: float  # throughput relative to an H200, rough


HF_FLAVORS = {"h200": HfFlavor("H200", 5.0, 1.0), "l40sx1": HfFlavor("L40S", 1.8, 0.4)}
TRAIN_FLAVORS = ("h200",)


@dataclass(frozen=True)
class RecipeSettings:
    """The experiment settings the shared stages read, plus what only the rounds and the HF jobs need."""

    experiment: exp.Settings
    rounds: int
    replays: tuple[Path, ...]  # round r mixes in replays[r - 1]
    first_sampler: str
    external: tuple[str, ...]
    eval_batch_size: int
    hf_repo: str | None
    sample_flavor: str
    eval_flavor: str
    train_flavor: str
    sample_timeout: int
    eval_timeout: int
    max_job_cost: float
    estimate_only: bool = False
    teacher_rows: Path | None = None  # appended to the last round's RFT rows
    rationale: Path | None = None  # comments for the last round's non-replay answers
    rationale_min_coverage: float = final_rows.DEFAULT_MIN_COVERAGE

    @property
    def round_numbers(self) -> range:
        return range(1, self.rounds + 1)

    @property
    def replay_differs_by_round(self) -> bool:
        return len(set(self.replays)) > 1

    def replay_for(self, number: int) -> Path:
        return self.replays[number - 1]

    def replay_by_round(self) -> list[dict]:
        """The replay file each round mixes in, with its content hash."""
        return [
            {"round": number, "name": path.name, "sha256": file_digest(path)}
            for number, path in zip(self.round_numbers, self.replays, strict=True)
        ]

    def final_stage_manifest(self) -> dict:
        """Name and content hash of each final-stage file; empty when the recipe has no final stage."""
        entries = {
            key: {"name": path.name, "sha256": file_digest(path)}
            for key, path in (("teacher_rows", self.teacher_rows), ("rationale", self.rationale))
            if path
        }
        if self.rationale:
            entries["rationale"]["min_coverage"] = self.rationale_min_coverage
        return entries

    def manifest(self) -> dict:
        extra = {"replay_by_round": self.replay_by_round()} if self.replay_differs_by_round else {}
        if final_stage := self.final_stage_manifest():
            extra["final_stage"] = final_stage
        return {
            **self.experiment.manifest(),
            "rounds": self.rounds,
            "first_sampler": self.first_sampler,
            "external": list(self.external),
            "eval_batch_size": self.eval_batch_size,
            "hf_repo": self.hf_repo,
            **extra,
        }


def round_label(number: int) -> str:
    """`base` for round 0, the model before any training, else `r<number>`."""
    return f"r{number}" if number else BASE_LABEL


def job_cap_usd(flavor: str, timeout: int) -> float:
    """The most a job can bill, as the HF Jobs CLI computes it before it submits."""
    return math.ceil(timeout / 60) * HF_FLAVORS[flavor].usd_per_hour / 60


def resolve_replays(paths: Sequence[Path], rounds: int) -> tuple[Path, ...]:
    """One resolved replay file per round from one file (every round) or exactly `rounds` files."""
    if len(paths) not in (1, rounds):
        raise ExperimentError(f"--replay takes 1 file or one per round: got {len(paths)} files for --rounds {rounds}")
    files = validate_extra_sft(paths)
    return files * rounds if len(files) == 1 else files


def settings_from_args(args: argparse.Namespace) -> RecipeSettings:
    """Check every argument and every replay file before anything runs; raises `ExperimentError` on the first problem."""
    if args.rounds < 1:
        raise ExperimentError("--rounds must be at least 1")
    replays = resolve_replays(args.replay, args.rounds)
    external = tuple(args.external or RECIPE_EXTERNAL)
    shared = argparse.Namespace(
        **vars(args),
        methods=[RFT_METHOD],
        extra_sft=list(dict.fromkeys(replays)),
        replay_fraction=None,
        max_steps=0,
        attempt=1,
        train_override=[],
        external_natural=exp.NATURAL_EVAL in external,
        modal_scripts=None,
    )
    experiment = exp.settings_from_args(shared)
    for path in experiment.extra_sft:
        if not load_replay_rows([path], set()):
            raise ExperimentError(f"--replay {path.name} holds no rows")
    if args.eval_batch_size < 1 or args.max_job_cost <= 0:
        raise ExperimentError("--eval-batch-size and --max-job-cost must be positive")
    if not 0 < args.rationale_min_coverage <= 1:
        raise ExperimentError("--rationale-min-coverage must be in (0, 1]")
    final_files = {
        flag: final_rows.resolve_input(path, flag)
        for flag, path in (("--teacher-rows", args.teacher_rows), ("--rationale", args.rationale))
        if path
    }
    for stage, flavor, timeout in (
        ("train", args.train_flavor, args.train_timeout),
        ("sample", args.sample_flavor, args.sample_timeout),
        ("eval", args.eval_flavor, args.eval_timeout),
    ):
        # The HF CLI refuses such a job only when it is submitted, after the earlier stages have spent.
        if job_cap_usd(flavor, timeout) > args.max_job_cost:
            raise ExperimentError(f"the {stage} timeout can bill more than --max-job-cost on {flavor}")
    return RecipeSettings(
        experiment=experiment,
        rounds=args.rounds,
        replays=replays,
        first_sampler=args.first_sampler,
        external=external,
        eval_batch_size=args.eval_batch_size,
        hf_repo=args.hf_repo,
        sample_flavor=args.sample_flavor,
        eval_flavor=args.eval_flavor,
        train_flavor=args.train_flavor,
        sample_timeout=args.sample_timeout,
        eval_timeout=args.eval_timeout,
        max_job_cost=args.max_job_cost,
        estimate_only=args.estimate_only,
        teacher_rows=final_files.get("--teacher-rows"),
        rationale=final_files.get("--rationale"),
        rationale_min_coverage=args.rationale_min_coverage,
    )


class IteratedRft(exp.Experiment):
    """The recipe's stages on the experiment's markers, logs, Modal launches and item generation."""

    def __init__(
        self,
        recipe: RecipeSettings,
        runner: exp.Runner = exp.run_subprocess,
        confirm: Callable[[str], bool] = exp.ask_confirmation,
        out: Callable[[str], None] = exp.write_flushed,
        sleep: Callable[[float], None] = time.sleep,
    ):
        super().__init__(recipe.experiment, runner, confirm, out, sleep)
        self.recipe = recipe

    def run_recipe(self) -> int:
        """Run every pending stage and return the exit code: 0, or 1 when a stage failed."""
        recipe = self.recipe
        costs = self.pending_costs()
        if recipe.estimate_only:
            self.say(exp.format_estimate(costs) if costs else "nothing left to run")
            return 0
        self.workspace.bind(recipe.manifest())
        self._guard_cost(costs)
        item_files = self._generate_items()
        self._check_final_files(item_files)
        eval_files = self._generate_eval_items()
        prompts = self._write_prompts(item_files)
        # The base eval needs nothing from the rounds, so it runs beside them.
        failures = exp.run_parallel(
            {
                f"eval-{BASE_LABEL}": lambda: self.evaluate(0),
                "rounds": lambda: self.run_rounds(item_files, eval_files, prompts),
            }
        )
        if "rounds" not in failures:
            failures |= exp.run_parallel(
                {f"eval-{round_label(n)}": (lambda n=n: self.evaluate(n)) for n in recipe.round_numbers}
            )
        if not failures:
            self.step("report", [self.report_path("paired.txt")], self.write_report, self._report_token())
        for name, error in failures.items():
            self.say(f"FAILED {name}: {error}")
        self.finish()
        return 1 if failures else 0

    def round_path(self, number: int, *parts: str) -> Path:
        return self.workspace.path(f"round{number}", *parts)

    def eval_paths(self, number: int) -> tuple[Path, Path]:
        label, folder = round_label(number), self.workspace.path("evals")
        return folder / f"eval_{label}.json", folder / f"completions_{label}.jsonl"

    def report_path(self, *parts: str) -> Path:
        return self.workspace.path("report", *parts)

    def adapter_uri(self, number: int) -> str | None:
        """The adapter round `number` trained, once its train stage has finished."""
        path = self.round_path(number, "adapter.txt")
        if not self.workspace.is_done(f"train-r{number}", self.source_token(number) or "") or not path.is_file():
            return None
        return path.read_text(encoding="utf-8").strip()

    def source_token(self, number: int) -> str | None:
        """What round `number` samples: the base model, else the previous adapter (None until it exists).

        Every stage of the round carries it as its marker token, so a retrained adapter redoes the rounds after it.
        """
        return BASE_LABEL if number == 1 else self.adapter_uri(number - 1)

    def _check_final_files(self, item_files: list[Path]) -> None:
        """Refuse a final-stage file made for other items before any GPU stage has run."""
        recipe = self.recipe
        if recipe.teacher_rows or recipe.rationale:
            items = load_items(item_files)
            if recipe.teacher_rows:
                final_rows.load_teacher_rows(recipe.teacher_rows, items)
            if recipe.rationale:
                final_rows.load_annotations(recipe.rationale, items)

    def _has_comments(self, number: int) -> bool:
        return number == self.recipe.rounds and self.recipe.rationale is not None

    def train_dataset(self, number: int) -> Path:
        """The file round `number` trains on: its finalized rows, or the annotated ones when the last round has comments."""
        if self._has_comments(number):
            return self.round_path(number, "final", REJECTION_SFT_FILE)
        return self.round_path(number, "datasets", REJECTION_SFT_FILE)

    def _write_prompts(self, item_files: list[Path]) -> Path:
        prompts = self.workspace.path("prompts.jsonl")
        argv = [
            sys.executable, "-m", "docs_over_priors.data_pipeline", "prompts",
            "--items", *map(str, item_files), "--out", str(prompts),
        ]  # fmt: skip
        self.step("prompts", [prompts], lambda: self.execute("prompts", argv))
        return prompts

    def run_rounds(self, item_files: list[Path], eval_files: list[Path], prompts: Path) -> None:
        for number in self.recipe.round_numbers:
            self.run_round(number, item_files, eval_files, prompts)

    def run_round(self, number: int, item_files: list[Path], eval_files: list[Path], prompts: Path) -> None:
        settings, token = self.settings, self.source_token(number)
        if token is None:
            raise StepFailed(f"round {number - 1} left no adapter to sample round {number} from")
        samples, score_input, scores = (
            self.round_path(number, name) for name in ("samples.jsonl", "score_input.jsonl", "scores.jsonl")
        )
        pipeline, datasets = self.round_path(number, "pipeline"), self.round_path(number, "datasets")
        # The Modal CLIs write into the folder but do not create it.
        self.round_path(number).mkdir(parents=True, exist_ok=True)
        items = [str(path) for path in item_files]
        self._sample(number, prompts, samples, token)
        self.step(
            f"score-input-r{number}",
            [score_input],
            lambda: self.execute(
                f"score-input-r{number}",
                [
                    sys.executable,
                    "-m",
                    "docs_over_priors.data_pipeline",
                    "score-input",
                    "--items",
                    *items,
                    "--samples",
                    str(samples),
                    "--out",
                    str(score_input),
                ],  # fmt: skip
            ),
            token,
        )
        # Model code runs only in the Modal container, never on this machine.
        self.step(
            f"score-r{number}",
            [scores],
            lambda: self.execute(
                f"score-r{number}",
                self.modal_script("score_batch.py", "--input-path", str(score_input), "--output-path", str(scores)),
                creates_app=True,
            ),
            token,
        )
        self.step(
            f"datasets-r{number}",
            [pipeline / REJECTION_SFT_FILE],
            lambda: self.execute(
                f"datasets-r{number}", self.datasets_argv(item_files, eval_files, samples, scores, pipeline)
            ),
            token,
        )
        last = number == self.recipe.rounds
        teachers = self.round_path(number, "teachers")
        if last and self.recipe.teacher_rows:
            self.step(
                f"teachers-r{number}",
                [teachers / REJECTION_SFT_FILE],
                lambda: self._add_teacher_rows(pipeline, teachers, item_files),
                token,
            )
        self.step(
            f"finalize-r{number}",
            [datasets / REJECTION_SFT_FILE],
            lambda: finalize_datasets(
                teachers if last and self.recipe.teacher_rows else pipeline,
                datasets,
                [REJECTION_SFT_FILE],
                eval_files=eval_files,
                extra_sft=[self.recipe.replay_for(number)],
                fraction=None,
                seed=settings.seed_base,
            ),
            token,
        )
        if self._has_comments(number):
            final = self.train_dataset(number).parent
            self.step(
                f"rationale-r{number}",
                [final / REJECTION_SFT_FILE, final / FINAL_REPORT],
                lambda: self._annotate(number, datasets / REJECTION_SFT_FILE, final, item_files),
                token,
            )
        summary, adapter = self.round_path(number, "training_summary.json"), self.round_path(number, "adapter.txt")
        self.step(
            f"train-r{number}",
            [summary, adapter],
            lambda: self._train(number, self.train_dataset(number), summary, adapter),
            token,
        )

    def _add_teacher_rows(self, pipeline: Path, target: Path, item_files: list[Path]) -> None:
        """Write the round's RFT rows followed by the teacher rows, in the file's order."""
        teacher_rows = final_rows.load_teacher_rows(self.recipe.teacher_rows, load_items(item_files))
        rows = [*read_jsonl(pipeline / REJECTION_SFT_FILE), *teacher_rows]
        write_jsonl(target / REJECTION_SFT_FILE, rows)
        self.say(f"teacher rows appended: {len(teacher_rows)} to {len(rows) - len(teacher_rows)} RFT rows")

    def _annotate(self, number: int, dataset: Path, target: Path, item_files: list[Path]) -> None:
        """Write the finalized rows with every known answer prefixed by its comment, and what matched."""
        recipe = self.recipe
        annotations = final_rows.load_annotations(recipe.rationale, load_items(item_files))
        replay_rows = load_replay_rows([recipe.replay_for(number)], set())
        rows, report = final_rows.annotate_rows(
            read_jsonl(dataset), replay_rows, annotations, recipe.rationale_min_coverage
        )
        write_jsonl(target / REJECTION_SFT_FILE, rows)
        digest = file_digest(target / REJECTION_SFT_FILE)
        report = {**report, "rows": len(rows), "sha256": digest, **recipe.final_stage_manifest()}
        (target / FINAL_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        self.say(f"rationale: {report['annotated']} of {report['task_rows']} answers annotated, sha256 {digest}")

    def _sample(self, number: int, prompts: Path, samples: Path, token: str) -> None:
        settings, recipe = self.settings, self.recipe
        if number == 1 and recipe.first_sampler == MODAL_SAMPLER:
            remote = f"samples_{settings.name}-r1.jsonl"
            self.step(
                "sample-r1",
                [],
                lambda: self.execute(
                    "sample-r1",
                    self.modal_script(
                        "sample_vllm.py",
                        "--stage",
                        "sample",
                        "--input-path",
                        str(prompts),
                        "--output-name",
                        remote,
                        "--num-samples",
                        str(settings.k),
                        "--seed",
                        str(settings.seed_base),
                    ),  # fmt: skip
                    creates_app=True,
                ),
                token,
            )
            self.step(
                "fetch-samples-r1",
                [samples],
                lambda: self.execute(
                    "fetch-samples-r1",
                    self.modal_argv(
                        "volume", "get", exp.SAMPLING_VOLUME, f"outputs/{remote}", str(samples), "--force"
                    ),
                ),
                token,
            )
            return
        arguments = [
            "--model", "base", "--input-path", str(prompts), "--num-samples", str(settings.k),
            "--seed", str(settings.seed_base), "--output-name", f"{settings.name}-r{number}-sample", "--out", str(samples),
        ]  # fmt: skip
        if number > 1:
            arguments += ["--adapter", token]
        self.step(
            f"sample-r{number}",
            [samples],
            lambda: self.run_hf_job(f"sample-r{number}", "sample", arguments, [samples]),
            token,
        )

    def _train(self, number: int, dataset: Path, summary: Path, adapter: Path) -> None:
        """Train from the base model and keep the adapter URI the HF CLI prints when the job has finished."""
        name = f"train-r{number}"
        log = self.workspace.log_path(name)
        offset = log.stat().st_size if log.is_file() else 0
        arguments = [
            "--config-name", exp.METHODS[RFT_METHOD].config, "--dataset-path", str(dataset),
            "--output-name", f"{self.settings.name}-r{number}", "--out", str(summary),
        ]  # fmt: skip
        self.run_hf_job(name, "train", arguments, [summary, adapter])
        found = ADAPTER_URI.findall(log.read_bytes()[offset:].decode("utf-8", errors="replace"))
        if not found:
            raise StepFailed(f"{name} printed no adapter URI; see {log}")
        adapter.write_text(found[-1] + "\n", encoding="utf-8")

    def evaluate(self, number: int) -> None:
        """Evaluate the base model (round 0) or a round's adapter merged in memory into it."""
        settings, recipe, label = self.settings, self.recipe, round_label(number)
        adapter = self.adapter_uri(number) if number else None
        if number and adapter is None:
            raise StepFailed(f"train-r{number} has not finished")
        result, rows = self.eval_paths(number)
        arguments = [
            "--model", "base", "--seeds", *map(str, settings.eval_seeds), "--n", str(settings.eval_n),
            "--difficulty", str(settings.eval_difficulty), "--presentation", settings.eval_presentation,
            "--pools", settings.eval_pools, "--batch-size", str(recipe.eval_batch_size),
            "--cua-n", str(settings.cua_n), "--cua-samples", str(settings.cua_samples),
            "--output-name", f"{settings.name}-eval-{label}", "--out", str(result), "--completions-out", str(rows),
        ]  # fmt: skip
        if recipe.external:
            arguments += ["--external", ",".join(recipe.external)]
        if adapter:
            arguments += ["--adapter", adapter]

        def action() -> None:
            self.run_hf_job(f"eval-{label}", "eval", arguments, [result, rows])
            self.verify_result(result)

        self.step(f"eval-{label}", [result, rows], action, adapter or BASE_LABEL)

    def verify_result(self, result: Path) -> None:
        settings, external = self.settings, self.recipe.external
        exp.verify_eval_result(
            result,
            exp.EXTERNAL_EVAL in external,
            settings.eval_presentation,
            exp.NATURAL_EVAL in external,
            settings.cua_samples,
            settings.eval_pools,
        )
        statuses = json.loads(result.read_text(encoding="utf-8")).get("external", {})
        for name in external:
            status = statuses.get(name, {}).get("status")
            if status != "ok":
                raise StepFailed(f"{name} did not run (status {status!r}) in {result.name}")

    def run_hf_job(self, name: str, stage: str, arguments: Sequence[str], outputs: Sequence[Path]) -> None:
        """Submit one HF job and follow it to the end; the CLI refuses to overwrite a stale output of a failed try."""
        recipe = self.recipe
        flavor, timeout = {
            "sample": (recipe.sample_flavor, recipe.sample_timeout),
            "train": (recipe.train_flavor, self.settings.train_timeout),
            "eval": (recipe.eval_flavor, recipe.eval_timeout),
        }[stage]
        for path in outputs:
            path.unlink(missing_ok=True)
            path.parent.mkdir(parents=True, exist_ok=True)
        options = ["--flavor", flavor, "--timeout", str(timeout), "--max-cost", str(recipe.max_job_cost)]
        if recipe.hf_repo:
            options += ["--repo", recipe.hf_repo]
        self.execute(name, self.keyed_argv(*HF_CLIENT, stage, *arguments, *options))

    def write_report(self) -> None:
        """Every round against the base model and against the round before it, item by item."""
        numbers = self.recipe.round_numbers
        pairs = [(0, number) for number in numbers] + [(number - 1, number) for number in numbers if number > 1]
        sections, reports = [], {}
        if self.recipe.replay_differs_by_round:
            used = ", ".join(f"{round_label(row['round'])}={row['name']}" for row in self.recipe.replay_by_round())
            sections.append(f"replay by round: {used}")
        for first, second in pairs:
            report = compare_runs(read_jsonl(self.eval_paths(first)[1]), read_jsonl(self.eval_paths(second)[1]))
            title = f"{round_label(second)} vs {round_label(first)}"
            reports[title] = report
            sections.append(f"== {title} (difference is {round_label(second)} minus {round_label(first)}) ==")
            sections.append(format_report(report))
        self.report_path().mkdir(parents=True, exist_ok=True)
        self.report_path("paired.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
        self.report_path("paired.txt").write_text("\n".join(sections) + "\n", encoding="utf-8")
        self.say(f"paired report: {self.report_path('paired.txt')}")

    def _report_token(self) -> str:
        return ",".join(self.adapter_uri(number) or "" for number in self.recipe.round_numbers)

    def hardware(self) -> dict[str, tuple[str, float, float]]:
        """GPU stage name -> (GPU, USD per hour, speed relative to an H200) of what it bills."""
        recipe = self.recipe

        def flavor(name: str) -> tuple[str, float, float]:
            spec = HF_FLAVORS[name]
            return spec.gpu, spec.usd_per_hour, spec.speed

        table = {}
        for number in recipe.round_numbers:
            modal = number == 1 and recipe.first_sampler == MODAL_SAMPLER
            table[f"sample-r{number}"] = (
                ("H100", exp.H100_USD_PER_HOUR, 1.0) if modal else flavor(recipe.sample_flavor)
            )
            table[f"train-r{number}"] = flavor(recipe.train_flavor)
        for number in (0, *recipe.round_numbers):
            table[f"eval-{round_label(number)}"] = flavor(recipe.eval_flavor)
        return table

    def pending_costs(self) -> list[exp.CostLine]:
        """List-price cost of every GPU stage still to run, from the H200 and H100 timings of the runs so far."""
        settings, recipe = self.settings, self.recipe
        completions = settings.total_items * settings.k
        seconds = {}
        for number in recipe.round_numbers:
            token = self.source_token(number)
            if token is None or not self.workspace.is_done(f"sample-r{number}", token):
                modal = number == 1 and recipe.first_sampler == MODAL_SAMPLER
                seconds[f"sample-r{number}"] = (
                    exp.SAMPLING_FIXED_SECONDS + completions / exp.SAMPLING_COMPLETIONS_PER_SECOND
                    if modal
                    else HF_SAMPLE_FIXED_SECONDS + completions / HF_SAMPLE_COMPLETIONS_PER_SECOND
                )
            if token is None or not self.workspace.is_done(f"train-r{number}", token):
                seconds[f"train-r{number}"] = HF_TRAIN_FIXED_SECONDS + HF_TRAIN_SECONDS_PER_ROW * self._train_rows(
                    number, token
                )
        external = recipe.external
        eval_seconds = (
            HF_EVAL_FIXED_SECONDS
            + HF_EVAL_SECONDS_PER_SEED_AT_128 * settings.eval_n / 128 * len(settings.eval_seeds)
            + (
                HF_EVAL_SECONDS_PER_CUA_SAMPLE * settings.cua_n * settings.cua_samples
                if exp.EXTERNAL_EVAL in external
                else 0
            )
            + sum(HF_EVAL_SECONDS_PER_EXTERNAL[name] for name in external if name in HF_EVAL_SECONDS_PER_EXTERNAL)
        )
        for number in (0, *recipe.round_numbers):
            label = round_label(number)
            token = self.adapter_uri(number) if number else BASE_LABEL
            if token is None or not self.workspace.is_done(f"eval-{label}", token):
                seconds[f"eval-{label}"] = eval_seconds
        hardware = self.hardware()
        return [
            exp.CostLine(name, value / hardware[name][2], hardware[name][0], hardware[name][1])
            for name, value in seconds.items()
        ]

    def _train_rows(self, number: int, token: str | None) -> int:
        """The finalized dataset's rows once it exists, else the pilots' rows per prompt plus every replay row."""
        recipe, dataset = self.recipe, self.train_dataset(number)
        last_step = f"rationale-r{number}" if self._has_comments(number) else f"finalize-r{number}"
        if token is not None and self.workspace.is_done(last_step, token) and dataset.is_file():
            return exp.count_lines(dataset)
        task_rows = self.settings.total_items * exp.ROWS_PER_PROMPT_ESTIMATE[RFT_METHOD]
        teacher_rows = exp.count_lines(recipe.teacher_rows) if number == recipe.rounds and recipe.teacher_rows else 0
        return round(task_rows) + teacher_rows + exp.count_lines(recipe.replay_for(number))

    def finish(self) -> None:
        """Leave the step timings and the approximate GPU spend of the finished stages in `summary.json`."""
        timings = self.workspace.timings()
        spend = {
            name: round(seconds / 3600 * price, 2)
            for name, (_, price, _) in self.hardware().items()
            if (seconds := timings.get(name)) is not None
        }
        summary = {
            **({"replay_by_round": self.recipe.replay_by_round()} if self.recipe.replay_differs_by_round else {}),
            "step_seconds": timings,
            "approx_gpu_usd": spend,
            "approx_gpu_usd_total": round(sum(spend.values()), 2),
        }
        self.workspace.path("summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        self.say(f"steps finished: {len(timings)}, GPU time billed about {summary['approx_gpu_usd_total']:.2f} USD")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m docs_over_priors.modal.iterated_rft",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--name", required=True, help="lowercase letters, digits and dashes; names the results folder")
    parser.add_argument(
        "--replay",
        type=Path,
        nargs="+",
        required=True,
        metavar="FILE",
        help="general replay JSONL in the SFT chat format, mixed whole into the RFT rows: one file for every round, "
        "or exactly --rounds files, round r using the r-th",
    )
    parser.add_argument("--rounds", type=int, default=2, help="RFT rounds; round r > 1 samples round r - 1's adapter")
    parser.add_argument("--results-root", type=Path, default=exp.DEFAULT_RESULTS_ROOT)
    parser.add_argument("--keys-script", type=Path, default=exp.DEFAULT_KEYS_SCRIPT)
    parser.add_argument("--items-per-level", type=int, default=600, help="train items generated per difficulty level")
    parser.add_argument("--levels", type=int, nargs="+", choices=LEVELS, default=[2, 3, 4])
    parser.add_argument("--seed-base", type=int, default=9400, help="first train run seed; level i uses seed-base + i")
    parser.add_argument("--k", type=int, default=8, help="completions sampled per prompt in every round")
    parser.add_argument(
        "--first-sampler",
        choices=(MODAL_SAMPLER, HF_SAMPLER),
        default=MODAL_SAMPLER,
        help="where round 1 samples the base model (vLLM on Modal H100 or on HF Jobs); later rounds always use HF",
    )
    parser.add_argument("--train-presentation", choices=PRESENTATION_CHOICES, default=MIXED)
    parser.add_argument("--eval-presentation", choices=PRESENTATION_CHOICES, default=MIXED)
    parser.add_argument("--train-pools", choices=POOL_CHOICES, default=BOTH_POOLS)
    parser.add_argument("--eval-pools", choices=POOL_CHOICES, default=BOTH_POOLS)
    parser.add_argument("--max-per-prompt", type=int, default=2, help="passing completions kept per hard prompt")
    parser.add_argument("--easy-max-per-prompt", type=int, default=1, help="the cap for prompts every sample solved")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--eval-n", type=int, default=DEFAULT_ITEMS, help="mutated eval items per seed")
    parser.add_argument("--eval-difficulty", type=int, choices=LEVELS, default=3)
    parser.add_argument(
        "--external",
        action=ExternalNames,
        default=[],
        help=f"external evals, comma-separated (default: {','.join(RECIPE_EXTERNAL)}); "
        f"choose from {', '.join(sorted(EXTERNAL_EVALS))}",
    )
    parser.add_argument("--cua-n", type=int, default=670, help="CodeUpdateArena items")
    parser.add_argument(
        "--cua-samples", type=int, default=3, help="CodeUpdateArena completions per item and condition"
    )
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--hf-repo", default=None, help="private HF dataset of the jobs (default: the CLI's own)")
    parser.add_argument("--sample-flavor", choices=tuple(HF_FLAVORS), default="h200")
    parser.add_argument("--eval-flavor", choices=tuple(HF_FLAVORS), default="h200")
    parser.add_argument("--train-flavor", choices=TRAIN_FLAVORS, default="h200")
    parser.add_argument("--train-timeout", type=int, default=3600, help="seconds allowed to each training job")
    parser.add_argument("--sample-timeout", type=int, default=3600, help="seconds allowed to each HF sampling job")
    parser.add_argument("--eval-timeout", type=int, default=14400, help="seconds allowed to each eval job")
    parser.add_argument("--max-job-cost", type=float, default=25.0, help="USD cap the HF CLI checks for every job")
    parser.add_argument(
        "--teacher-rows",
        type=Path,
        metavar="FILE",
        help="verified teacher rows (JSONL of id, teacher, prompt) appended to the last round's RFT rows; refused "
        "unless every row is a chat for one of this run's train items",
    )
    parser.add_argument(
        "--rationale",
        type=Path,
        metavar="FILE",
        help="rationale comments (JSONL of id, prompt_sha256, row_sha256, comment) prefixed to the last round's "
        "non-replay answers they were written for",
    )
    parser.add_argument(
        "--rationale-min-coverage",
        type=float,
        default=final_rows.DEFAULT_MIN_COVERAGE,
        help="smallest share of the last round's non-replay answers --rationale must annotate",
    )
    parser.add_argument("--estimate-only", action="store_true", help="print the cost of the pending stages and stop")
    parser.add_argument("--yes", action="store_true", help="accept a cost estimate above the confirmation threshold")
    return parser


def main(argv: Sequence[str] | None = None, runner: exp.Runner = exp.run_subprocess) -> int:
    args = build_parser().parse_args(argv)
    try:
        recipe = settings_from_args(args)
        keys = recipe.experiment.keys_script
        if runner is exp.run_subprocess and not recipe.estimate_only and not keys.is_file():
            raise ExperimentError(f"the key wrapper {keys} does not exist; see --keys-script")
        return IteratedRft(recipe, runner).run_recipe()
    except (ExperimentError, StepFailed) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
