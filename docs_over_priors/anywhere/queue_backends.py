"""Where the queue trains and evaluates one candidate: a Docker host, Hugging Face Jobs or Modal.

Each backend turns `train` and `evaluate` into the commands of the existing launcher it wraps: the run-anywhere
`Pipeline` (docker), `python -m docs_over_priors.hf_jobs` and the Modal scripts, the last two through the key wrapper.
A backend writes an evaluation's JSON and completions into a staging folder; the queue moves them into place.
"""

import re
import shutil
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from docs_over_priors.anywhere.candidates import Candidate
from docs_over_priors.anywhere.docker import format_command
from docs_over_priors.anywhere.evals import QUEUE_SIDE_EFFECT_EXTERNALS
from docs_over_priors.anywhere.pipeline import ADAPTER_FILES, SIDE_SUFFIX, Pipeline, Settings
from docs_over_priors.hf_jobs.stages import ARTIFACT_URI, HALO_IMAGE
from docs_over_priors.modal.experiment import (
    H100_USD_PER_HOUR,
    SCRIPT_DIR,
    TRAINING_VOLUME,
    VOLUME_MOUNT,
    Runner,
    build_keyed_argv,
)
from docs_over_priors.modal.experiment_errors import StepFailed

FINAL, SIDE = "final", "side-effects"
RESULT_NAME, COMPLETIONS_NAME = "result.json", "completions.jsonl"
# List prices of the flavors `hf_jobs` picks by default (h200 trains, l40sx1 evaluates); `--usd-per-hour` overrides.
HF_USD_PER_HOUR = {"train": 5.0, "eval": 1.8}
HF_TRAIN_TIMEOUT, HF_FINAL_EVAL_TIMEOUT, HF_SIDE_EVAL_TIMEOUT = 3600, 7200, 3600
MODAL_TRAIN_TIMEOUT = 3600
MODAL_DATA_DIR = "data/queue"
MODAL_ADAPTER_DIR = "adapters"
ADAPTER_URI = re.compile(rf"^{re.escape(ARTIFACT_URI)}\S+/outputs/adapter$", re.MULTILINE)
DRY_RUN_ADAPTER = "<adapter URI printed by the train step>"
Say = Callable[[str], None]


@dataclass(frozen=True)
class StepContext:
    """What a backend needs besides the candidate: the logs folder, the output channel and whether to only print."""

    results_dir: Path
    say: Say
    dry_run: bool

    def log(self, label: str) -> Path:
        return self.results_dir / "logs" / f"{label}.log"


class Backend(ABC):
    name: str
    # (train, eval) USD per hour on the hardware the backend uses; zero on a host the user owns.
    usd_per_hour: tuple[float, float] = (0.0, 0.0)

    @property
    def paid(self) -> bool:
        return any(self.usd_per_hour)

    @abstractmethod
    def fingerprint(self) -> dict:
        """What besides the candidate and the flags decides a step's result (image, scripts)."""

    @abstractmethod
    def train(self, candidate: Candidate, context: StepContext) -> dict:
        """Train `candidate` with the sft_rft recipe; returns the JSON-able state the evaluations need."""

    @abstractmethod
    def prepare_adapter(self, candidate: Candidate, context: StepContext) -> dict:
        """Ready an adapter candidate's existing LoRA folder for the evaluator; returns the state `train` would."""

    @abstractmethod
    def evaluate(
        self, candidate: Candidate, kind: str, arguments: list[str], state: dict, staging: Path, context: StepContext
    ) -> None:
        """Evaluate the trained adapter with `arguments`; leave result.json and completions.jsonl in `staging`."""


class DockerBackend(Backend):
    """The run-anywhere `Pipeline` on this host; one run folder per candidate under `<scratch>/anywhere/<name>`."""

    name = "docker"

    def __init__(self, template: Settings, make_pipeline: Callable[[Settings, Say], Pipeline]):
        self.template = template
        self.make_pipeline = make_pipeline

    def fingerprint(self) -> dict:
        return {"image": self.template.docker.image}

    def _settings(self, candidate: Candidate, **changes) -> Settings:
        return replace(self.template, run_name=candidate.name, **changes)

    def train(self, candidate: Candidate, context: StepContext) -> dict:
        settings = self._settings(
            candidate,
            stage="train",
            dataset=candidate.path,
            overrides=candidate.overrides,
            dry_run=context.dry_run,
        )
        pipeline = self.make_pipeline(settings, context.say)
        pipeline.run()
        return {"adapter": str(pipeline.adapter_dir)}

    def prepare_adapter(self, candidate: Candidate, context: StepContext) -> dict:
        """The folder itself; the run-anywhere evaluator takes only a trained checkpoint's complete file set."""
        if missing := [name for name in ADAPTER_FILES if not (candidate.adapter / name).is_file()]:
            raise StepFailed(
                f"{candidate.name}: the docker evaluator needs a trained checkpoint folder; {candidate.adapter} lacks "
                f"{missing}. Evaluate this adapter with --backend modal"
            )
        return {"adapter": str(candidate.adapter)}

    def evaluate(
        self, candidate: Candidate, kind: str, arguments: list[str], state: dict, staging: Path, context: StepContext
    ) -> None:
        settings = self._settings(
            candidate,
            stage="eval",
            adapter=Path(state["adapter"]),
            evaluate_base=False,
            final_eval=kind == FINAL,
            side_effects=kind == SIDE,
            side_effect_externals=QUEUE_SIDE_EFFECT_EXTERNALS,
            dry_run=context.dry_run,
        )
        pipeline = self.make_pipeline(settings, context.say)
        pipeline.run()
        if context.dry_run:
            return
        label = candidate.name + (SIDE_SUFFIX if kind == SIDE else "")
        staging.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pipeline.run_dir / "evals" / f"eval_{label}.json", staging / RESULT_NAME)
        shutil.copyfile(pipeline.run_dir / "evals" / f"completions_{label}.jsonl", staging / COMPLETIONS_NAME)


class KeyedBackend(Backend):
    """A backend whose commands run through the key wrapper, the only way a cloud credential reaches a process."""

    def __init__(self, keys_script: Path, runner: Runner, usd_per_hour: tuple[float, float]):
        self.keys_script = keys_script
        self.runner = runner
        self.usd_per_hour = usd_per_hour

    def keyed(self, *arguments: str) -> list[str]:
        return build_keyed_argv(self.keys_script, *arguments)

    def execute(self, label: str, argv: Sequence[str], context: StepContext) -> Path:
        """Print the command in a dry run; otherwise run it, appending to its log, and raise StepFailed on failure."""
        log = context.log(label)
        if context.dry_run:
            context.say(format_command(argv))
            return log
        code = self.runner(argv, log, {})
        if code:
            raise StepFailed(f"{label} exited with code {code}; see {log}")
        return log


class HfBackend(KeyedBackend):
    name = "hf"

    def __init__(self, keys_script: Path, runner: Runner, max_usd: float | None, usd_per_hour=None):
        super().__init__(keys_script, runner, usd_per_hour or (HF_USD_PER_HOUR["train"], HF_USD_PER_HOUR["eval"]))
        self.max_usd = max_usd

    def fingerprint(self) -> dict:
        return {"image": HALO_IMAGE}

    def _hf(self, *arguments: str) -> list[str]:
        cost = ["--max-cost", f"{self.max_usd}"] if self.max_usd is not None else []
        return self.keyed(sys.executable, "-m", "docs_over_priors.hf_jobs", *arguments, *cost)

    def train(self, candidate: Candidate, context: StepContext) -> dict:
        argv = self._hf(
            "train", "--config-name", "sft_rft", "--dataset-path", str(candidate.path),
            "--output-name", candidate.name, "--timeout", str(HF_TRAIN_TIMEOUT),
            *[part for override in candidate.overrides for part in ("--override", override)],
        )  # fmt: skip
        log = context.log(f"train-{candidate.name}")
        offset = log.stat().st_size if log.is_file() else 0
        self.execute(f"train-{candidate.name}", argv, context)
        if context.dry_run:
            return {"adapter": DRY_RUN_ADAPTER}
        uris = ADAPTER_URI.findall(log.read_bytes()[offset:].decode("utf-8", errors="replace"))
        if not uris:
            raise StepFailed(f"train-{candidate.name} printed no adapter URI; see {log}")
        return {"adapter": uris[-1]}

    def prepare_adapter(self, candidate: Candidate, context: StepContext) -> dict:
        raise StepFailed(
            f"{candidate.name}: the hf backend evaluates the adapters it trained (an hf:// URI), not a local folder; "
            "run adapter candidates with --backend modal or docker"
        )

    def evaluate(
        self, candidate: Candidate, kind: str, arguments: list[str], state: dict, staging: Path, context: StepContext
    ) -> None:
        if not context.dry_run:
            # hf_jobs refuses an output path that exists, so every attempt starts from an empty folder.
            shutil.rmtree(staging, ignore_errors=True)
            staging.parent.mkdir(parents=True, exist_ok=True)
        timeout = HF_FINAL_EVAL_TIMEOUT if kind == FINAL else HF_SIDE_EVAL_TIMEOUT
        argv = self._hf(
            "eval", "--model", "base", "--adapter", state["adapter"], *arguments,
            "--output-name", f"{candidate.name}-{kind}", "--timeout", str(timeout),
            "--out", str(staging / RESULT_NAME), "--completions-out", str(staging / COMPLETIONS_NAME),
        )  # fmt: skip
        self.execute(f"eval-{candidate.name}-{kind}", argv, context)


def group_flags(arguments: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Split a flat flag list into (flag, values), keeping the order; a flag without values has an empty list."""
    groups: list[tuple[str, list[str]]] = []
    for token in arguments:
        if token.startswith("--"):
            groups.append((token, []))
        elif groups:
            groups[-1][1].append(token)
    return groups


def modal_eval_flags(arguments: Sequence[str]) -> list[str]:
    """The evaluator flags in the form `run_eval.py`'s Modal entry point takes: one `--seeds` string, one
    comma-separated `--external`."""
    flags: list[str] = []
    externals: list[str] = []
    for flag, values in group_flags(arguments):
        if flag == "--external":
            externals += values
        elif flag == "--seeds":
            flags += [flag, " ".join(values)]
        else:
            flags += [flag, *values]
    return [*flags, "--external", ",".join(externals)] if externals else flags


class ModalBackend(KeyedBackend):
    name = "modal"

    def __init__(self, keys_script: Path, runner: Runner, modal_scripts: Path | None = None, usd_per_hour=None):
        super().__init__(keys_script, runner, usd_per_hour or (H100_USD_PER_HOUR, H100_USD_PER_HOUR))
        self.modal_scripts = modal_scripts

    def fingerprint(self) -> dict:
        return {"scripts": SCRIPT_DIR, "volume": TRAINING_VOLUME}

    def _modal_script(self, script: str, *arguments: str) -> list[str]:
        folder = SCRIPT_DIR if self.modal_scripts is None else str(self.modal_scripts)
        return self.keyed("modal", "run", f"{folder}/{script}", *arguments)

    @staticmethod
    def output_name(candidate: Candidate) -> str:
        return f"queue-{candidate.name}"

    def train(self, candidate: Candidate, context: StepContext) -> dict:
        name, output = candidate.name, self.output_name(candidate)
        remote = f"{MODAL_DATA_DIR}/{name}.jsonl"
        overrides = ["--overrides", ",".join(candidate.overrides)] if candidate.overrides else []
        self.execute(
            f"upload-{name}",
            self.keyed("modal", "volume", "put", TRAINING_VOLUME, str(candidate.path), remote, "--force"),
            context,
        )
        self.execute(
            f"train-{name}",
            self._modal_script(
                "train_halo.py", "--stage", "train", "--config-name", "sft_rft",
                "--dataset-path", f"{VOLUME_MOUNT}/{remote}", "--output-name", output,
                "--timeout", str(MODAL_TRAIN_TIMEOUT), *overrides,
            ),
            context,
        )  # fmt: skip
        self.execute(
            f"merge-{name}", self._modal_script("train_halo.py", "--stage", "merge", "--output-name", output), context
        )
        return {"model": f"{VOLUME_MOUNT}/merged/{output}"}

    def prepare_adapter(self, candidate: Candidate, context: StepContext) -> dict:
        """Upload the adapter folder to the Volume and merge it into the base, as `train` merges a trained one."""
        name, output = candidate.name, self.output_name(candidate)
        remote = f"{MODAL_ADAPTER_DIR}/{output}"
        self.execute(
            f"upload-{name}",
            self.keyed("modal", "volume", "put", TRAINING_VOLUME, str(candidate.adapter), remote, "--force"),
            context,
        )
        self.execute(
            f"merge-{name}",
            self._modal_script(
                "train_halo.py", "--stage", "merge-adapter", "--adapter-path", remote, "--output-name", output
            ),
            context,
        )
        return {"model": f"{VOLUME_MOUNT}/merged/{output}"}

    def evaluate(
        self, candidate: Candidate, kind: str, arguments: list[str], state: dict, staging: Path, context: StepContext
    ) -> None:
        if not context.dry_run:
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
        remote = f"{self.output_name(candidate)}-{kind}.jsonl"
        label = f"eval-{candidate.name}-{kind}"
        self.execute(
            label,
            self._modal_script(
                "run_eval.py", "--stage", "eval", "--model", state["model"], *modal_eval_flags(arguments),
                "--out", str(staging / RESULT_NAME), "--completions-out", remote,
            ),
            context,
        )  # fmt: skip
        self.execute(
            f"fetch-{candidate.name}-{kind}",
            self.keyed(
                "modal",
                "volume",
                "get",
                TRAINING_VOLUME,
                f"eval_out/{remote}",
                str(staging / COMPLETIONS_NAME),
                "--force",
            ),
            context,
        )
