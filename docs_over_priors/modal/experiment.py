"""Local orchestrator for one Docs-over-Priors experiment: items, samples, datasets, training and evaluation.

Run from the repository root; this is not a Modal app. Every Modal call goes through the key wrapper, and every
stage leaves a marker file, so a re-run with the same arguments continues where the last one stopped.

    python -m docs_over_priors.modal.experiment --name rft-v1 --items-per-level 134 --levels 2 3 4 \\
        --seed-base 20 --k 8 --methods ref rft grpo

The results folder (outside the repository) holds the items, datasets, logs, markers and one eval JSON per method.
`docs_over_priors.modal.experiment_report` prints those JSON files against a baseline.
"""

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from docs_over_priors.build.cli import write_jsonl
from docs_over_priors.build.generation import PRESENTATION_CHOICES
from docs_over_priors.build.splits import SEED_RANGES, SEEDS_PER_RUN
from docs_over_priors.catalog import LEVELS
from docs_over_priors.catalog.in_place import MODULE
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.cli import OFFLINE_GRPO_FILE, REFERENCE_SFT_FILE, REJECTION_SFT_FILE, REPORT_FILE
from docs_over_priors.data_pipeline.leakage import check_train_items, prompt_fingerprint
from docs_over_priors.data_pipeline.records import load_items, read_jsonl
from docs_over_priors.data_pipeline.reference_sft import build_reference_rows

REPO_ROOT = Path(__file__).resolve().parents[2]
HACKATHON_ROOT = Path.home() / "Desktop" / "emre" / "hackathon"
DEFAULT_RESULTS_ROOT = HACKATHON_ROOT / "_results"
DEFAULT_KEYS_SCRIPT = HACKATHON_ROOT / "_keys" / "halo-keys.ps1"
SCRIPT_DIR = "docs_over_priors/modal"
SAMPLING_VOLUME = "halo-dop-sampling"
TRAINING_VOLUME = "halo-dop-smoke"
VOLUME_MOUNT = "/mnt/halo"
EXTERNAL_EVAL = "code_update_arena"
NATURAL_EVAL = "natural"
MAX_NAME_LENGTH = 40
NAME_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MAX_EXTRA_SFT_BYTES = 200 * 1024 * 1024
FORBIDDEN_DIRECTORY = "_keys"
STAGES = ("all", "data", "train", "eval")
MESSAGE_ROLES = ("system", "user", "assistant")
PIPELINE_REPORT = "dataset_report.json"
# Results folders written before these options existed hold no value for them; they were module runs without
# the natural slice.
MANIFEST_DEFAULTS = {
    "train_presentation": MODULE,
    "eval_presentation": MODULE,
    "external_natural": False,
    "cua_samples": 1,
}

# Rough Modal prices and timings for the cost guard, fitted to the pilot runs (reference SFT 400 rows in 160 s, RFT
# 512 rows in 220 s, offline GRPO 225 rows in 868 s, a three-seed eval with 150 CodeUpdateArena items in 606 s). The
# estimates lean high; CPU containers (scoring, merge) cost cents and are left out.
H100_USD_PER_HOUR = 3.95
CONFIRM_ABOVE_USD = 10.0
SAMPLING_FIXED_SECONDS = 150.0
SAMPLING_COMPLETIONS_PER_SECOND = 150.0
TRAIN_FIXED_SECONDS = 60.0
TRAIN_SECONDS_PER_ROW = {"sft": 0.45, "grpo": 4.0}
EVAL_FIXED_SECONDS = 150.0
EVAL_SECONDS_PER_SEED_AT_128 = 55.0
EVAL_SECONDS_PER_CUA_ITEM = 2.2
# Rebuilding and gating the natural slice in the sandbox, plus generating about 20 rows per seed.
EVAL_SECONDS_NATURAL = 60.0
ROWS_PER_PROMPT_ESTIMATE = {"ref": 1.0, "rft": 1.3, "grpo": 0.56}
ROWS_PER_OPTIMIZER_STEP = 16
# Modal refuses a burst of app creations; three methods launching together lost one to it.
RATE_LIMIT_MESSAGE = "App create rate limit exceeded"
APP_LAUNCH_GAP_SECONDS = 10.0
RATE_LIMIT_RETRIES = 4
RATE_LIMIT_BACKOFF_SECONDS = 30.0


class ExperimentError(ValueError):
    """The request is invalid, inconsistent with the results folder, or refused by the cost guard."""


class StepFailed(RuntimeError):
    """A stage did not produce what it promised."""


@dataclass(frozen=True)
class Method:
    """One thing to evaluate: the Halo recipe that trains it (none for the base model) and the data it reads."""

    config: str | None
    dataset: str | None
    needs_samples: bool
    objective: str = "sft"


METHODS = {
    "base": Method(None, None, False),
    "ref": Method("sft_reference", REFERENCE_SFT_FILE, False),
    "rft": Method("sft_rft", REJECTION_SFT_FILE, True),
    "grpo": Method("grpo_offline", OFFLINE_GRPO_FILE, True, "grpo"),
}
SUPERVISED_DATASETS = (REFERENCE_SFT_FILE, REJECTION_SFT_FILE)

Runner = Callable[[Sequence[str], Path], int]


@dataclass(frozen=True)
class Settings:
    name: str
    results_dir: Path
    keys_script: Path
    items_per_level: int
    levels: tuple[int, ...]
    seed_base: int
    k: int
    methods: tuple[str, ...]
    extra_sft: tuple[Path, ...]
    replay_fraction: float | None
    max_steps: int
    cua_n: int
    eval_seeds: tuple[int, ...]
    eval_n: int
    eval_difficulty: int
    max_per_prompt: int
    easy_max_per_prompt: int
    train_presentation: str = MODULE
    eval_presentation: str = MODULE
    external_natural: bool = False
    cua_samples: int = 1
    attempt: int = 1
    train_timeout: int = 2400
    assume_yes: bool = False
    modal_scripts: Path | None = None

    @property
    def needs_samples(self) -> bool:
        return any(METHODS[method].needs_samples for method in self.methods)

    @property
    def trained_methods(self) -> tuple[str, ...]:
        return tuple(method for method in self.methods if METHODS[method].config)

    @property
    def total_items(self) -> int:
        return self.items_per_level * len(self.levels)

    def output_name(self, method: str) -> str:
        """The training and merge name on the Volume; a new attempt gets a fresh one."""
        suffix = f"-a{self.attempt}" if self.attempt > 1 else ""
        return f"{self.name}-{method}{suffix}"

    def completions_file(self, method: str) -> str:
        """The per-item rows of an eval, named like the model so that attempts and experiments never overwrite each other."""
        return f"{self.output_name(method)}.jsonl"

    def model_path(self, method: str) -> str:
        return "base" if method == "base" else f"{VOLUME_MOUNT}/merged/{self.output_name(method)}"

    def dataset_volume_path(self, file_name: str) -> str:
        return f"{VOLUME_MOUNT}/data/{self.name}/{file_name}"

    def manifest(self) -> dict:
        """What decides the results: a results folder refuses to continue under a different manifest."""
        return {
            "items_per_level": self.items_per_level,
            "levels": list(self.levels),
            "seed_base": self.seed_base,
            "k": self.k,
            "extra_sft": [{"name": path.name, "sha256": file_digest(path)} for path in self.extra_sft],
            "replay_fraction": self.replay_fraction,
            "max_steps": self.max_steps,
            "cua_n": self.cua_n,
            "eval_seeds": list(self.eval_seeds),
            "eval_n": self.eval_n,
            "eval_difficulty": self.eval_difficulty,
            "max_per_prompt": self.max_per_prompt,
            "easy_max_per_prompt": self.easy_max_per_prompt,
            "train_presentation": self.train_presentation,
            "eval_presentation": self.eval_presentation,
            "external_natural": self.external_natural,
            "cua_samples": self.cua_samples,
        }


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def contains_forbidden_directory(path: Path) -> bool:
    return FORBIDDEN_DIRECTORY in path.resolve().parts


def validate_name(name: str) -> str:
    if len(name) > MAX_NAME_LENGTH or not NAME_PATTERN.fullmatch(name):
        raise ExperimentError(
            f"--name must be lowercase letters, digits and single dashes, at most {MAX_NAME_LENGTH} characters"
        )
    return name


def validate_results_dir(root: Path, name: str) -> Path:
    directory = (root / name).resolve()
    if directory.is_relative_to(REPO_ROOT):
        raise ExperimentError("the results folder must lie outside the repository")
    if contains_forbidden_directory(directory):
        raise ExperimentError(f"the results folder must not lie inside a {FORBIDDEN_DIRECTORY} folder")
    return directory


def validate_extra_sft(paths: Sequence[Path]) -> tuple[Path, ...]:
    resolved = []
    for path in paths:
        path = path.resolve()
        if contains_forbidden_directory(path):
            raise ExperimentError(f"--extra-sft {path.name}: files inside a {FORBIDDEN_DIRECTORY} folder are refused")
        if path.suffix != ".jsonl" or not path.is_file():
            raise ExperimentError(f"--extra-sft {path.name}: must be an existing .jsonl file")
        if path.stat().st_size > MAX_EXTRA_SFT_BYTES:
            raise ExperimentError(f"--extra-sft {path.name}: larger than {MAX_EXTRA_SFT_BYTES >> 20} MiB")
        resolved.append(path)
    return tuple(resolved)


def settings_from_args(args: argparse.Namespace) -> Settings:
    """Check every argument and return the frozen settings; raises `ExperimentError` on the first problem."""
    max_seed_base = SEED_RANGES["train"].stop // SEEDS_PER_RUN
    methods = tuple(dict.fromkeys(args.methods))
    levels = tuple(dict.fromkeys(args.levels))
    checks = (
        (args.items_per_level < 1, "--items-per-level must be at least 1"),
        (args.seed_base < 0 or args.seed_base + len(levels) > max_seed_base, "--seed-base is outside the train seeds"),
        (args.k < 2, "--k must be at least 2"),
        (args.max_steps < 0, "--max-steps must be 0 (one epoch) or positive"),
        (args.cua_n < 0, "--cua-n must be 0 (skip) or positive"),
        (args.cua_samples < 1, "--cua-samples must be at least 1"),
        (args.eval_n < 1 or not args.eval_seeds, "--eval-n and --eval-seeds must be given"),
        (
            len(set(args.eval_seeds)) != len(args.eval_seeds) or min(args.eval_seeds) < 0,
            "--eval-seeds must be distinct",
        ),
        (args.max_per_prompt < 1 or args.easy_max_per_prompt < 0, "--max-per-prompt must be at least 1"),
        (args.attempt < 1, "--attempt must be at least 1"),
        (not 60 <= args.train_timeout <= 86400, "--train-timeout must be 60-86400 seconds"),
        (
            args.replay_fraction is not None and not 0 < args.replay_fraction < 1,
            "--replay-fraction must lie strictly between 0 and 1",
        ),
        (args.replay_fraction is not None and not args.extra_sft, "--replay-fraction needs --extra-sft files"),
    )
    for failed, message in checks:
        if failed:
            raise ExperimentError(message)
    validate_name(args.name)
    return Settings(
        name=args.name,
        results_dir=validate_results_dir(args.results_root, args.name),
        keys_script=args.keys_script,
        items_per_level=args.items_per_level,
        levels=levels,
        seed_base=args.seed_base,
        k=args.k,
        methods=methods,
        extra_sft=validate_extra_sft(args.extra_sft),
        replay_fraction=args.replay_fraction,
        max_steps=args.max_steps,
        cua_n=args.cua_n,
        eval_seeds=tuple(args.eval_seeds),
        eval_n=args.eval_n,
        eval_difficulty=args.eval_difficulty,
        max_per_prompt=args.max_per_prompt,
        easy_max_per_prompt=args.easy_max_per_prompt,
        train_presentation=args.train_presentation,
        eval_presentation=args.eval_presentation,
        external_natural=args.external_natural,
        cua_samples=args.cua_samples,
        attempt=args.attempt,
        train_timeout=args.train_timeout,
        assume_yes=args.yes,
        modal_scripts=args.modal_scripts.resolve() if args.modal_scripts else None,
    )


def validate_replay_row(row: dict, source: str) -> None:
    """A replay row is a chat in the pipeline's SFT format: the fixed system message, turns, an assistant answer."""
    messages = row.get("prompt") if isinstance(row, dict) else None
    if not isinstance(messages, list) or len(messages) < 3:
        raise ExperimentError(f"{source}: a row needs a `prompt` list of at least system, user and assistant messages")
    for message in messages:
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str) or not text.strip() or message.get("role") not in MESSAGE_ROLES:
            raise ExperimentError(f"{source}: every message needs a supported role and non-empty text content")
    if messages[0]["role"] != "system" or messages[0]["content"] != SYSTEM_MESSAGE:
        raise ExperimentError(f"{source}: the first message must be the fixed system message the training data uses")
    if messages[-1]["role"] != "assistant":
        raise ExperimentError(f"{source}: the last message must be the assistant's answer")


def load_replay_rows(paths: Sequence[Path], eval_prompts: set[str]) -> list[dict]:
    """Read and check the replay files; a row whose user text equals an eval item's is refused as leakage."""
    rows = []
    for path in paths:
        for number, row in enumerate(read_jsonl(path), 1):
            source = f"{path.name} row {number}"
            validate_replay_row(row, source)
            if prompt_fingerprint(row) in eval_prompts:
                raise ExperimentError(f"{source}: its user prompt is identical to an eval item's")
            rows.append({"prompt": row["prompt"]})
    return rows


def mix_replay(task_rows: list[dict], replay_rows: list[dict], fraction: float | None, seed: int) -> list[dict]:
    """Task rows plus replay rows, shuffled; `fraction` is the share of replay rows in the result (all of them if None)."""
    if fraction is None:
        chosen = list(replay_rows)
    else:
        wanted = round(len(task_rows) * fraction / (1 - fraction))
        if wanted > len(replay_rows):
            raise ExperimentError(
                f"--replay-fraction {fraction} needs {wanted} replay rows for {len(task_rows)} task rows, "
                f"but the --extra-sft files hold {len(replay_rows)}"
            )
        chosen = random.Random(seed).sample(replay_rows, wanted)
    mixed = [*task_rows, *chosen]
    random.Random(seed).shuffle(mixed)
    return mixed


def count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


@dataclass(frozen=True)
class CostLine:
    label: str
    gpu_seconds: float

    @property
    def usd(self) -> float:
        return self.gpu_seconds / 3600 * H100_USD_PER_HOUR


def format_estimate(lines: Sequence[CostLine]) -> str:
    rows = [f"  {line.label:<14}{line.gpu_seconds / 60:>7.1f} min H100  ~{line.usd:>5.2f} USD" for line in lines]
    total = sum(line.usd for line in lines)
    return "\n".join(
        ["estimated cost (H100 at list price, rough):", *rows, f"  {'total':<14}{'':>20}  ~{total:>5.2f} USD"]
    )


class Workspace:
    """The results folder: logs, markers and the manifest that keeps a re-run consistent."""

    def __init__(self, directory: Path):
        self.directory = directory

    def path(self, *parts: str) -> Path:
        return self.directory.joinpath(*parts)

    def log_path(self, name: str) -> Path:
        return self.path("logs", f"{name}.log")

    def _marker(self, step: str) -> Path:
        return self.path("markers", f"{step}.json")

    def bind(self, manifest: dict) -> None:
        """Create the folder with its manifest, or refuse when an existing manifest differs."""
        file = self.path("experiment.json")
        if file.is_file():
            saved = json.loads(file.read_text(encoding="utf-8"))["manifest"]
            changed = sorted(key for key in manifest if saved.get(key, MANIFEST_DEFAULTS.get(key)) != manifest[key])
            if changed:
                raise ExperimentError(
                    f"{self.directory.name} was started with different {', '.join(changed)}; "
                    "use a new --name or repeat the original arguments"
                )
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = {"created": datetime.now(UTC).isoformat(), "manifest": manifest}
        file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def is_done(self, step: str, token: str = "") -> bool:
        marker = self._marker(step)
        return marker.is_file() and json.loads(marker.read_text(encoding="utf-8")).get("token", "") == token

    def clear_marker(self, step: str) -> None:
        self._marker(step).unlink(missing_ok=True)

    def mark_done(self, step: str, seconds: float, token: str = "") -> None:
        marker = self._marker(step)
        marker.parent.mkdir(parents=True, exist_ok=True)
        payload = {"finished": datetime.now(UTC).isoformat(), "seconds": round(seconds, 1), "token": token}
        marker.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    def timings(self) -> dict[str, float]:
        markers = sorted(self.path("markers").glob("*.json")) if self.path("markers").is_dir() else []
        return {file.stem: json.loads(file.read_text(encoding="utf-8"))["seconds"] for file in markers}


def run_subprocess(argv: Sequence[str], log_path: Path) -> int:
    """Run a command from the repository root, appending its output to `log_path`; the log is the only output."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    with log_path.open("ab") as sink:
        sink.write(f"$ {' '.join(argv[:6])} ...\n".encode())
        sink.flush()
        done = subprocess.run(
            list(argv),
            cwd=REPO_ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return done.returncode


def run_parallel(jobs: dict[str, Callable[[], None]]) -> dict[str, BaseException]:
    """Run independent jobs on threads; a failing job does not stop the others. Returns the failures by name."""
    failures: dict[str, BaseException] = {}
    if not jobs:
        return failures
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {pool.submit(job): name for name, job in jobs.items()}
        for future in as_completed(futures):
            error = future.exception()
            if error is not None:
                failures[futures[future]] = error
    return failures


def write_flushed(text: str) -> None:
    """Progress lines reach a redirected log as they happen, not when the buffer fills."""
    sys.stdout.write(text)
    sys.stdout.flush()


def ask_confirmation(question: str) -> bool:
    if not sys.stdin.isatty():
        return False
    sys.stdout.write(f"{question} [y/N] ")
    sys.stdout.flush()
    return sys.stdin.readline().strip().lower() in ("y", "yes")


def verify_eval_result(
    path: Path,
    expect_external: bool,
    presentation: str = MODULE,
    expect_natural: bool = False,
    expect_samples: int = 1,
) -> None:
    """The local result file must hold the slices of the requested presentation, and CodeUpdateArena (with the
    requested samples per item) and the natural slice must have run when they were asked for."""
    result = json.loads(path.read_text(encoding="utf-8"))
    if "slices" not in result:
        raise StepFailed(f"{path.name} holds no eval slices")
    # A wrapper that drops the flag would silently grade the module items.
    scored = result.get("settings", {}).get("presentation", MODULE)
    if scored != presentation:
        raise StepFailed(f"{path.name} was scored on {scored!r} items, not {presentation!r}")
    for name, expected in ((EXTERNAL_EVAL, expect_external), (NATURAL_EVAL, expect_natural)):
        status = result.get("external", {}).get(name, {}).get("status")
        if expected and status != "ok":
            raise StepFailed(f"{name} did not run (status {status!r}) in {path.name}")
    if not expect_external:
        return
    cua = result["external"][EXTERNAL_EVAL]
    scorable = cua.get("references", {}).get("scorable")
    if type(scorable) is not int or scorable <= 0:
        raise StepFailed(f"CodeUpdateArena requires a positive scorable count in {path.name}, got {scorable!r}")
    conditions = cua.get("conditions", {})
    if not isinstance(conditions, dict):
        raise StepFailed(f"CodeUpdateArena has invalid conditions in {path.name}")
    for condition in ("documented", "undocumented"):
        record = conditions.get(condition)
        if not isinstance(record, dict) or not record:
            raise StepFailed(f"CodeUpdateArena has no {condition} condition record in {path.name}")
    if expect_samples > 1:
        # A wrapper that drops the flag would silently run one sample per item.
        scored_samples = cua.get("samples", {}).get("per_item", 1)
        if scored_samples != expect_samples:
            raise StepFailed(
                f"{path.name} holds {scored_samples} CodeUpdateArena samples per item, not {expect_samples}"
            )


class Experiment:
    """One experiment's stages; the runner and the confirmation are injected so tests need no Modal."""

    def __init__(
        self,
        settings: Settings,
        runner: Runner = run_subprocess,
        confirm: Callable[[str], bool] = ask_confirmation,
        out: Callable[[str], None] = write_flushed,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings
        self.workspace = Workspace(settings.results_dir)
        self._runner, self._confirm, self._out, self._sleep = runner, confirm, out, sleep
        self._lock = threading.Lock()
        self._launch_lock = threading.Lock()
        self._next_launch = 0.0

    def run(self, stages: str) -> int:
        """Run the selected stages and return the exit code: 0, or 1 when a method failed."""
        settings = self.settings
        self.workspace.bind(settings.manifest())
        run_data, run_train, run_eval = (
            stages in ("all", "data") and bool(settings.trained_methods),
            stages in ("all", "train"),
            stages in ("all", "eval"),
        )
        self._guard_cost(self.estimate(run_data, run_train, run_eval))
        if run_data:
            self.run_data()
        failures = {}
        if run_train or run_eval:
            failures = run_parallel(
                {
                    method: (lambda method=method: self.run_method(method, run_train, run_eval))
                    for method in settings.methods
                }
            )
        for method, error in failures.items():
            self.say(f"FAILED {method}: {error}")
        self.finish()
        return 1 if failures else 0

    def say(self, message: str) -> None:
        with self._lock:
            self._out(f"{datetime.now().strftime('%H:%M:%S')} {message}\n")

    def estimate(self, run_data: bool, run_train: bool, run_eval: bool) -> list[CostLine]:
        """GPU seconds of the pending stages, from the pilot timings."""
        settings, lines = self.settings, []
        if run_data and settings.needs_samples and not self.workspace.is_done("sample"):
            seconds = SAMPLING_FIXED_SECONDS + settings.total_items * settings.k / SAMPLING_COMPLETIONS_PER_SECOND
            lines.append(CostLine("sample", seconds))
        for method in settings.methods:
            token = settings.output_name(method)
            if run_train and METHODS[method].config and not self.workspace.is_done(f"train-{method}", token):
                seconds = TRAIN_FIXED_SECONDS + TRAIN_SECONDS_PER_ROW[METHODS[method].objective] * self._train_rows(
                    method
                )
                lines.append(CostLine(f"train-{method}", seconds))
            if run_eval and not self.workspace.is_done(f"eval-{method}", token):
                per_seed = EVAL_SECONDS_PER_SEED_AT_128 * settings.eval_n / 128
                seconds = (
                    EVAL_FIXED_SECONDS
                    + per_seed * len(settings.eval_seeds)
                    + EVAL_SECONDS_PER_CUA_ITEM * settings.cua_n * settings.cua_samples
                    + (EVAL_SECONDS_NATURAL if settings.external_natural else 0.0)
                )
                lines.append(CostLine(f"eval-{method}", seconds))
        return lines

    def _train_rows(self, method: str) -> int:
        """Rows the trainer will see: the finished dataset's count, else an estimate; capped by `--max-steps`."""
        settings, spec = self.settings, METHODS[method]
        final = self.workspace.path("datasets", spec.dataset)
        if final.is_file():
            rows = count_lines(final)
        else:
            rows = round(settings.total_items * ROWS_PER_PROMPT_ESTIMATE[method])
            if spec.dataset in SUPERVISED_DATASETS and settings.extra_sft:
                extra = sum(count_lines(path) for path in settings.extra_sft)
                fraction = settings.replay_fraction
                rows = rows + extra if fraction is None else round(rows / (1 - fraction))
        return min(rows, settings.max_steps * ROWS_PER_OPTIMIZER_STEP) if settings.max_steps else rows

    def _guard_cost(self, lines: list[CostLine]) -> None:
        if not lines:
            return
        self.say(format_estimate(lines))
        total = sum(line.usd for line in lines)
        needs_consent = total > CONFIRM_ABOVE_USD and not self.settings.assume_yes
        if needs_consent and not self._confirm(f"The estimate is above {CONFIRM_ABOVE_USD:.0f} USD. Continue?"):
            raise ExperimentError("stopped by the cost guard; confirm interactively or pass --yes")

    def step(self, name: str, outputs: Sequence[Path], action: Callable[[], None], token: str = "") -> None:
        """Run `action` unless its marker exists with the same token and every output is still on disk."""
        if self.workspace.is_done(name, token) and all(path.is_file() for path in outputs):
            self.say(f"skip  {name} (finished earlier)")
            return
        self.workspace.clear_marker(name)
        self.say(f"start {name}")
        started = time.monotonic()
        action()
        missing = [path.name for path in outputs if not path.is_file()]
        if missing:
            raise StepFailed(f"{name} did not write {', '.join(missing)}")
        seconds = time.monotonic() - started
        self.workspace.mark_done(name, seconds, token)
        self.say(f"done  {name} in {seconds:.0f}s")

    def execute(self, name: str, argv: Sequence[str], *, creates_app: bool = False) -> None:
        """Run one command; a Modal app-creation rate limit is retried with a growing wait, any other failure raises.

        `creates_app` spaces this launch from the other threads' launches, which is what avoids the rate limit.
        """
        log = self.workspace.log_path(name)
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            if creates_app:
                self._wait_for_launch_slot()
            # The log is appended across attempts and runs, so only what this attempt wrote can show its failure.
            offset = log.stat().st_size if log.is_file() else 0
            code = self._runner(argv, log)
            if not code:
                return
            if attempt == RATE_LIMIT_RETRIES or not self._hit_rate_limit(log, offset):
                raise StepFailed(f"{name} exited with code {code}; see {log}")
            wait = RATE_LIMIT_BACKOFF_SECONDS * 2**attempt
            self.say(f"retry {name} in {wait:.0f}s (Modal app create rate limit, retry {attempt + 1})")
            self._sleep(wait)

    def _wait_for_launch_slot(self) -> None:
        """Hold the launches at least `APP_LAUNCH_GAP_SECONDS` apart, whichever thread makes them."""
        with self._launch_lock:
            delay = self._next_launch - time.monotonic()
            if delay > 0:
                self._sleep(delay)
            self._next_launch = time.monotonic() + APP_LAUNCH_GAP_SECONDS

    @staticmethod
    def _hit_rate_limit(log: Path, offset: int) -> bool:
        return RATE_LIMIT_MESSAGE in log.read_bytes()[offset:].decode("utf-8", errors="replace")

    def modal_argv(self, *arguments: str) -> list[str]:
        """A Modal command through the key wrapper, the only way a Modal credential reaches a process."""
        shell = shutil.which("pwsh") or "pwsh"
        return [shell, "-NoProfile", "-File", str(self.settings.keys_script), "run", "modal", *arguments]

    def modal_script(self, script: str, *arguments: str) -> list[str]:
        folder = self.settings.modal_scripts
        return self.modal_argv("run", f"{SCRIPT_DIR}/{script}" if folder is None else str(folder / script), *arguments)

    def run_data(self) -> None:
        settings, workspace = self.settings, self.workspace
        item_files = self._generate_items()
        eval_files = self._generate_eval_items()
        pipeline = workspace.path("pipeline")
        if settings.needs_samples:
            self._sample_and_score(item_files)
            self.step(
                "datasets",
                [pipeline / name for name in (OFFLINE_GRPO_FILE, REJECTION_SFT_FILE, REFERENCE_SFT_FILE)],
                lambda: self.execute("datasets", self._datasets_argv(item_files, eval_files)),
            )
        else:
            self.step(
                "datasets-reference",
                [pipeline / REFERENCE_SFT_FILE],
                lambda: self._write_reference_only(item_files, eval_files),
            )
        self.step("finalize", self._final_files(), lambda: self._finalize_datasets(eval_files))
        self.step("upload", [], self._upload_datasets, token=self._upload_token())

    def _generate_items(self) -> list[Path]:
        settings, files = self.settings, []
        for index, level in enumerate(settings.levels):
            target = self.workspace.path("items", f"items_d{level}.jsonl")
            argv = self._build_argv(
                "train",
                settings.items_per_level,
                settings.seed_base + index,
                level,
                target,
                settings.train_presentation,
            )
            self.step(
                f"items-d{level}", [target], lambda argv=argv, level=level: self.execute(f"items-d{level}", argv)
            )
            files.append(target)
        return files

    def _generate_eval_items(self) -> list[Path]:
        settings, files = self.settings, []
        for seed in settings.eval_seeds:
            target = self.workspace.path("eval_items", f"eval_s{seed}.jsonl")
            argv = self._build_argv(
                "eval", settings.eval_n, seed, settings.eval_difficulty, target, settings.eval_presentation
            )
            self.step(
                f"eval-items-s{seed}", [target], lambda argv=argv, seed=seed: self.execute(f"eval-items-s{seed}", argv)
            )
            files.append(target)
        return files

    @staticmethod
    def _build_argv(split: str, count: int, seed: int, level: int, target: Path, presentation: str) -> list[str]:
        return [
            sys.executable, "-m", "docs_over_priors.build",
            "--split", split, "--n", str(count), "--seed", str(seed), "--difficulty", str(level),
            "--presentation", presentation, "--out", str(target),
        ]  # fmt: skip

    def _sample_and_score(self, item_files: list[Path]) -> None:
        settings, workspace = self.settings, self.workspace
        prompts, samples = workspace.path(f"prompts_{settings.name}.jsonl"), workspace.path("samples.jsonl")
        score_input, scores = workspace.path("score_input.jsonl"), workspace.path("scores.jsonl")
        sample_name = f"samples_{settings.name}.jsonl"
        pipeline_cli = [sys.executable, "-m", "docs_over_priors.data_pipeline"]
        items = [str(path) for path in item_files]
        self.step(
            "prompts",
            [prompts],
            lambda: self.execute("prompts", [*pipeline_cli, "prompts", "--items", *items, "--out", str(prompts)]),
        )
        self.step(
            "sample",
            [],
            lambda: self.execute(
                "sample",
                self.modal_script(
                    "sample_vllm.py",
                    "--stage",
                    "sample",
                    "--input-path",
                    str(prompts),
                    "--output-name",
                    sample_name,
                    "--num-samples",
                    str(settings.k),
                    "--seed",
                    str(settings.seed_base),
                ),
                creates_app=True,
            ),
        )
        self.step(
            "fetch-samples",
            [samples],
            lambda: self.execute(
                "fetch-samples",
                self.modal_argv("volume", "get", SAMPLING_VOLUME, f"outputs/{sample_name}", str(samples), "--force"),
            ),
        )
        self.step(
            "score-input",
            [score_input],
            lambda: self.execute(
                "score-input",
                [
                    *pipeline_cli,
                    "score-input",
                    "--items",
                    *items,
                    "--samples",
                    str(samples),
                    "--out",
                    str(score_input),
                ],
            ),
        )
        self.step(
            "score",
            [scores],
            lambda: self.execute(
                "score",
                self.modal_script("score_batch.py", "--input-path", str(score_input), "--output-path", str(scores)),
                creates_app=True,
            ),
        )

    def _datasets_argv(self, item_files: list[Path], eval_files: list[Path]) -> list[str]:
        settings, workspace = self.settings, self.workspace
        return [
            sys.executable, "-m", "docs_over_priors.data_pipeline", "datasets",
            "--items", *map(str, item_files),
            "--samples", str(workspace.path("samples.jsonl")),
            "--scores", str(workspace.path("scores.jsonl")),
            "--out-dir", str(workspace.path("pipeline")),
            "--eval-items", *map(str, eval_files),
            "--max-per-prompt", str(settings.max_per_prompt),
            "--easy-max-per-prompt", str(settings.easy_max_per_prompt),
        ]  # fmt: skip

    def _write_reference_only(self, item_files: list[Path], eval_files: list[Path]) -> None:
        """The reference dataset needs no samples, so a reference-only experiment skips sampling and scoring."""
        items, eval_items = load_items(item_files), load_items(eval_files)
        check_train_items(items, eval_items)
        rows = build_reference_rows(items)
        target = self.workspace.path("pipeline")
        write_jsonl(target / REFERENCE_SFT_FILE, rows)
        report = {"items": len(items), "leakage_checked_against_eval_items": len(eval_items), "rows": len(rows)}
        (target / REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def _dataset_files(self) -> list[str]:
        return list(dict.fromkeys(METHODS[method].dataset for method in self.settings.trained_methods))

    def _final_files(self) -> list[Path]:
        return [self.workspace.path("datasets", name) for name in self._dataset_files()]

    def _finalize_datasets(self, eval_files: list[Path]) -> None:
        """Copy each method's dataset to `datasets/`, mixing the replay rows into the supervised ones."""
        settings, workspace = self.settings, self.workspace
        replay_rows = []
        if settings.extra_sft:
            eval_prompts = {prompt_fingerprint(item) for item in load_items(eval_files)}
            replay_rows = load_replay_rows(settings.extra_sft, eval_prompts)
        counts = {}
        for name in self._dataset_files():
            rows = read_jsonl(workspace.path("pipeline", name))
            if name in SUPERVISED_DATASETS and replay_rows:
                rows = mix_replay(rows, replay_rows, settings.replay_fraction, settings.seed_base)
            if not rows:
                raise StepFailed(f"{name} is empty; sample more items or relax the filters")
            write_jsonl(workspace.path("datasets", name), rows)
            counts[name] = len(rows)
        report = {
            "rows": counts,
            "replay_rows_available": len(replay_rows),
            "replay_fraction": settings.replay_fraction,
            "extra_sft": [path.name for path in settings.extra_sft],
        }
        workspace.path("datasets", PIPELINE_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def _upload_token(self) -> str:
        return ",".join(self._dataset_files())

    def _upload_datasets(self) -> None:
        for name in self._dataset_files():
            source = self.workspace.path("datasets", name)
            remote = f"data/{self.settings.name}/{name}"
            self.execute(
                f"upload-{name}", self.modal_argv("volume", "put", TRAINING_VOLUME, str(source), remote, "--force")
            )

    def run_method(self, method: str, run_train: bool, run_eval: bool) -> None:
        """Train, merge and evaluate one method; methods share nothing but the finished datasets."""
        settings, spec = self.settings, METHODS[method]
        token = settings.output_name(method)
        if spec.config and run_train:
            self.require_done("upload", self._upload_token(), "run --stages data first")
            self.step(
                f"train-{method}",
                [],
                lambda: self.execute(f"train-{method}", self._train_argv(method), creates_app=True),
                token,
            )
            self.step(
                f"merge-{method}",
                [],
                lambda: self.execute(
                    f"merge-{method}",
                    self.modal_script("train_halo.py", "--stage", "merge", "--output-name", token),
                    creates_app=True,
                ),
                token,
            )
        if run_eval:
            if spec.config:
                self.require_done(f"merge-{method}", token, "run --stages train first")
            target = self.workspace.path(f"eval_{method}.json")
            self.step(f"eval-{method}", [target], lambda: self._evaluate(method, target), token)
            # A separate step, so a failed download does not repeat the GPU evaluation.
            rows = self.workspace.path(f"completions_{method}.jsonl")
            self.step(f"fetch-completions-{method}", [rows], lambda: self._fetch_completions(method, rows), token)

    def require_done(self, step: str, token: str, hint: str) -> None:
        if not self.workspace.is_done(step, token):
            raise StepFailed(f"{step} has not finished; {hint}")

    def _train_argv(self, method: str) -> list[str]:
        settings, spec = self.settings, METHODS[method]
        argv = self.modal_script(
            "train_halo.py", "--stage", "train", "--config-name", spec.config,
            "--dataset-path", settings.dataset_volume_path(spec.dataset),
            "--output-name", settings.output_name(method), "--timeout", str(settings.train_timeout),
        )  # fmt: skip
        return [*argv, "--max-steps", str(settings.max_steps)] if settings.max_steps else argv

    def _evaluate(self, method: str, target: Path) -> None:
        settings = self.settings
        arguments = [
            "--stage", "eval", "--model", settings.model_path(method), "--seeds", " ".join(map(str, settings.eval_seeds)),
            "--n", str(settings.eval_n), "--difficulty", str(settings.eval_difficulty),
            "--presentation", settings.eval_presentation, "--out", str(target),
            "--completions-out", settings.completions_file(method),
        ]  # fmt: skip
        external = [EXTERNAL_EVAL] if settings.cua_n else []
        if settings.external_natural:
            external.append(NATURAL_EVAL)
        if external:
            arguments += ["--external", ",".join(external)]
        if settings.cua_n:
            arguments += ["--cua-n", str(settings.cua_n)]
        if settings.cua_n and settings.cua_samples > 1:
            arguments += ["--cua-samples", str(settings.cua_samples)]
        self.execute(f"eval-{method}", self.modal_script("run_eval.py", *arguments), creates_app=True)
        verify_eval_result(
            target,
            bool(settings.cua_n),
            settings.eval_presentation,
            settings.external_natural,
            settings.cua_samples,
        )

    def _fetch_completions(self, method: str, target: Path) -> None:
        remote = f"eval_out/{self.settings.completions_file(method)}"
        self.execute(
            f"fetch-completions-{method}",
            self.modal_argv("volume", "get", TRAINING_VOLUME, remote, str(target), "--force"),
        )

    def finish(self) -> None:
        """Print the step timings and the estimated GPU spend, and leave them in `summary.json`."""
        timings = self.workspace.timings()
        gpu_names = {"sample", *(f"{kind}-{method}" for kind in ("train", "eval") for method in METHODS)}
        gpu_steps = {name: seconds for name, seconds in timings.items() if name in gpu_names}
        spend = sum(CostLine(name, seconds).usd for name, seconds in gpu_steps.items())
        summary = {"step_seconds": timings, "gpu_step_seconds": gpu_steps, "approx_gpu_usd": round(spend, 2)}
        self.workspace.path("summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        results = []
        for method in sorted(METHODS):
            result = self.workspace.path(f"eval_{method}.json")
            if result.is_file() and self.workspace.is_done(f"eval-{method}", self.settings.output_name(method)):
                results.append(result)
        self.say(f"steps finished: {len(timings)}, GPU time billed about {spend:.2f} USD at list price")
        if results:
            self.say(
                "compare with: python -m docs_over_priors.modal.experiment_report --baseline <base.json> "
                + " ".join(map(str, results))
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m docs_over_priors.modal.experiment",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--name", required=True, help="lowercase letters, digits and dashes; names the results folder")
    parser.add_argument(
        "--items-per-level", type=int, required=True, help="train items generated per difficulty level"
    )
    parser.add_argument("--levels", type=int, nargs="+", choices=LEVELS, required=True)
    parser.add_argument(
        "--seed-base", type=int, required=True, help="first train run seed; level i uses seed-base + i"
    )
    parser.add_argument("--k", type=int, default=8, help="completions sampled per prompt")
    parser.add_argument("--methods", nargs="+", choices=sorted(METHODS), default=["ref", "rft", "grpo"])
    parser.add_argument(
        "--extra-sft", type=Path, nargs="*", default=[], help="replay JSONL files in the SFT chat format"
    )
    parser.add_argument(
        "--replay-fraction",
        type=float,
        default=None,
        help="share of replay rows in each supervised dataset (default: append every replay row)",
    )
    parser.add_argument("--max-steps", type=int, default=0, help="optimizer steps per training run; 0 is one epoch")
    parser.add_argument("--cua-n", type=int, default=150, help="CodeUpdateArena items; 0 skips the external eval")
    parser.add_argument(
        "--cua-samples",
        type=int,
        default=1,
        help="CodeUpdateArena completions per item and condition; the eval time grows with it",
    )
    parser.add_argument(
        "--external-natural",
        action="store_true",
        help="also score the evaluation-only natural slice (real Python 3.13/3.14 changes) in every eval stage",
    )
    parser.add_argument("--stages", choices=STAGES, default="all")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--keys-script", type=Path, default=DEFAULT_KEYS_SCRIPT, help="the key wrapper Modal runs through"
    )
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eval-n", type=int, default=128, help="mutated eval items per seed")
    parser.add_argument("--eval-difficulty", type=int, choices=LEVELS, default=3)
    parser.add_argument(
        "--train-presentation",
        choices=PRESENTATION_CHOICES,
        default=MODULE,
        help="item presentation of the training items: the fictional lib_api module, the real standard library "
        "updated in place, or both",
    )
    parser.add_argument(
        "--eval-presentation",
        choices=PRESENTATION_CHOICES,
        default=MODULE,
        help="item presentation of the eval items; `mixed` reports both slices side by side",
    )
    parser.add_argument("--max-per-prompt", type=int, default=2, help="passing completions kept per hard prompt")
    parser.add_argument(
        "--easy-max-per-prompt", type=int, default=1, help="the same cap for prompts every sample solved"
    )
    parser.add_argument(
        "--attempt", type=int, default=1, help="raise it after a failed run left its Volume output behind"
    )
    parser.add_argument("--train-timeout", type=int, default=2400, help="seconds allowed to each training run")
    parser.add_argument(
        "--modal-scripts", type=Path, default=None, help="folder holding the five Modal scripts (default: this repo's)"
    )
    parser.add_argument("--yes", action="store_true", help="accept a cost estimate above the confirmation threshold")
    return parser


def main(argv: Sequence[str] | None = None, runner: Runner = run_subprocess) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = settings_from_args(args)
        if runner is run_subprocess and not settings.keys_script.is_file():
            raise ExperimentError(f"the key wrapper {settings.keys_script} does not exist; see --keys-script")
        return Experiment(settings, runner).run(args.stages)
    except (ExperimentError, StepFailed) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
