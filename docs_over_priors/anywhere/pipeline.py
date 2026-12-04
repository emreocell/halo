"""The run-anywhere stages: preflight, image pull, train, evaluate base and adapter, compare, manifest.

Each step leaves a marker in `<run>/markers` whose token fingerprints its inputs, so a rerun skips what finished
and redoes what an input change made stale. With `dry_run` every docker command is printed and nothing else happens.
"""

import hashlib
import json
import queue
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from docs_over_priors.anywhere.docker import (
    INPUT_ROOT,
    PACKAGE_ROOT,
    PULL_TIMEOUT_SECONDS,
    SANDBOX_SOCKET_ROOT,
    DockerConfig,
    Job,
    Mount,
    Runner,
    build_logs_command,
    build_pull_command,
    build_remove_command,
    build_run_command,
    build_sandbox_command,
    format_command,
)
from docs_over_priors.anywhere.evals import (
    SIDE_EFFECT_EXTERNALS,
    build_final_arguments,
    build_side_effect_arguments,
)
from docs_over_priors.anywhere.preflight import Host, PreflightError, run_preflight
from docs_over_priors.harness.containment import SERVICE_ENV
from docs_over_priors.modal.experiment_errors import StepFailed
from docs_over_priors.modal.experiment_workspace import Workspace, file_digest, validate_name, validate_results_dir
from docs_over_priors.recipes import require_recipe

BASE_LABEL = "base"
SIDE_SUFFIX = "-side-effects"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")
CONTAINER_MODULE = "docs_over_priors.anywhere.container"
DRY_RUN_TOKEN = "dry-run"
TOKEN_LENGTH = 16
PREFETCH_LABEL = "prefetch"
SANDBOX_SUFFIX = "-sandbox"
SANDBOX_SOCKET = SANDBOX_SOCKET_ROOT / "sandbox.sock"
# `docker run -d`, `docker logs` and `docker rm -f` return once the daemon has acted.
SANDBOX_CONTROL_TIMEOUT_SECONDS = 300


@dataclass(frozen=True)
class Settings:
    stage: str
    run_name: str
    scratch: Path
    package_dir: Path
    docker: DockerConfig
    gpus: str
    dataset: Path | None
    config_name: str
    overrides: tuple[str, ...]
    max_steps: int
    adapter: Path | None
    base_completions: Path | None
    side_effects: bool
    train_timeout: int
    eval_timeout: int
    dry_run: bool
    reproduce: str = ""
    evaluate_base: bool = True
    final_eval: bool = True
    side_effect_externals: tuple[str, ...] = SIDE_EFFECT_EXTERNALS


@dataclass(frozen=True)
class EvalRun:
    """One evaluator run: a label, the adapter it merges (none for the base) and the flags it takes."""

    label: str
    adapter: Path | None
    arguments: tuple[str, ...]


def fingerprint(parts: dict) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()[:TOKEN_LENGTH]


def count_rows(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def validate_training_file(path: Path) -> int:
    """Row count of a pipeline JSONL file; raises when it is missing, not JSONL, empty or not prompt rows."""
    if path.suffix != ".jsonl" or not path.is_file():
        raise ValueError(f"--dataset must be an existing .jsonl file, not {path}")
    with path.open(encoding="utf-8") as handle:
        first = next((line for line in handle if line.strip()), None)
    if first is None:
        raise ValueError(f"{path} is empty")
    try:
        row = json.loads(first)
    except json.JSONDecodeError:
        raise ValueError(f"{path} is not JSON Lines") from None
    if not isinstance(row, dict) or not isinstance(row.get("prompt"), list):
        raise ValueError(f"{path}: every row needs a `prompt` message list (the sft_rft conversation field)")
    return count_rows(path)


def run_step(
    workspace: Workspace,
    name: str,
    outputs: list[Path],
    token: str,
    action: Callable[[], None],
    *,
    say: Callable[[str], None],
    dry_run: bool,
) -> bool:
    """Run `action` unless its marker holds the same token and every output is still on disk; True if it ran.

    A dry run prints the step and runs `action` (which only prints commands) without touching a marker.
    """
    if dry_run:
        say(f"# step {name}")
        action()
        return True
    if workspace.is_done(name, token) and all(path.is_file() for path in outputs):
        say(f"skip  {name} (finished earlier)")
        return False
    workspace.clear_marker(name)
    say(f"start {name}")
    started = time.monotonic()
    action()
    if missing := [path.name for path in outputs if not path.is_file()]:
        raise StepFailed(f"{name} did not write {', '.join(missing)}")
    seconds = time.monotonic() - started
    workspace.mark_done(name, seconds, token)
    say(f"done  {name} in {seconds:.0f}s")
    return True


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        *,
        runner: Runner,
        host: Host | None = None,
        environment: Mapping[str, str] | None = None,
        secrets: Mapping[str, str] | None = None,
        say: Callable[[str], None] = print,
    ):
        if settings.run_name == BASE_LABEL:
            raise ValueError(f"--run-name cannot be {BASE_LABEL!r}: it labels the base evaluation")
        self.settings = settings
        self.runner = runner
        self.host = host if host is not None else Host()
        self.secrets = dict(secrets or {})
        self.environment = {name: value for name, value in (environment or {}).items() if name not in self.secrets}
        self.secret_values = tuple(self.secrets.values())
        self.say = say
        self.scratch = settings.scratch.resolve()
        try:
            name = validate_name(settings.run_name)
        except ValueError as error:
            raise ValueError(str(error).replace("--name", "--run-name")) from None
        self.run_dir = validate_results_dir(self.scratch / "anywhere", name)
        self.workspace = Workspace(self.run_dir)
        self.adapter_dir = settings.adapter.resolve() if settings.adapter else self.run_dir / "outputs" / "adapter"
        self.gpus: list[int] = []

    @property
    def does_train(self) -> bool:
        return self.settings.stage in ("train", "all")

    @property
    def does_evaluate(self) -> bool:
        return self.settings.stage in ("eval", "all")

    def run(self) -> None:
        if self.does_train:
            require_recipe(self.settings.config_name)
        self.prepare()
        if self.does_train:
            self.train()
        if self.does_evaluate:
            self.evaluate()
            if self.settings.evaluate_base:
                self.compare()
        self.write_manifest()

    def container_name(self, label: str) -> str:
        return f"dop-anywhere-{self.settings.run_name}-{label}"

    @property
    def does_prefetch(self) -> bool:
        """A secret to forward means the base model is fetched with it, in a container of its own."""
        return bool(self.settings.docker.forwarded)

    def container_names(self) -> list[str]:
        labels = [PREFETCH_LABEL] if self.does_prefetch else []
        labels += ["train"] if self.does_train else []
        if self.does_evaluate:
            labels += [label for run in self.eval_runs() for label in (run.label, run.label + SANDBOX_SUFFIX)]
            if self.settings.evaluate_base:
                labels += [f"compare-{name}" for name, _, _ in self.comparisons()]
        return [self.container_name(label) for label in labels]

    def prepare(self) -> None:
        settings = self.settings
        if settings.dry_run:
            self.say("# dry run: nothing below is executed")
            self.gpus = [0] if settings.gpus == "auto" else [int(index) for index in settings.gpus.split(",")]
        else:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.gpus = run_preflight(
                self.host,
                scratch=self.scratch,
                train=self.does_train,
                evaluate=self.does_evaluate,
                gpus=settings.gpus,
                blackwell_ok="hopper" not in settings.docker.image,
                containers=self.container_names(),
            )
            self.say(f"GPUs {self.gpus}; run folder {self.run_dir}")
        if not self.image_present():
            pull = build_pull_command(settings.docker.image)
            self.execute(Job("pull", tuple(pull), self.run_dir / "logs" / "pull.log", PULL_TIMEOUT_SECONDS))
        if self.does_prefetch:
            self.prefetch()

    def prefetch(self) -> None:
        """Download the base model into the run's cache in the only container that receives the secrets: it runs no
        model-written code, and the train and eval containers never hold a credential."""
        inner = ["python", "-m", CONTAINER_MODULE, "prefetch", "--run-dir", str(self.run_dir)]
        job = self.build_job(
            PREFETCH_LABEL, None, inner, PULL_TIMEOUT_SECONDS, self.build_mounts(), forward_secrets=True
        )
        self.execute(job, forward_secrets=True)

    def image_present(self) -> bool:
        if self.settings.dry_run:
            return False
        try:
            self.host.run_text(["docker", "image", "inspect", "--format", "{{.Id}}", self.settings.docker.image])
        except PreflightError:
            return False
        return True

    def execute(self, job: Job, *, forward_secrets: bool = False) -> None:
        """Print the command in a dry run, otherwise run it, with the secrets in docker's environment only when
        `forward_secrets`; a nonzero exit raises StepFailed."""
        if self.settings.dry_run:
            self.say(format_command(job.argv))
            return
        environment = self.environment | self.secrets if forward_secrets else self.environment
        code = self.runner(job, environment, self.secret_values)
        if code:
            raise StepFailed(f"{job.label} exited with code {code}; see {job.log}")

    def step(self, name: str, outputs: list[Path], token: str, action: Callable[[], None]) -> bool:
        return run_step(self.workspace, name, outputs, token, action, say=self.say, dry_run=self.settings.dry_run)

    def token(self, **parts) -> str:
        """The marker token of a step: a fingerprint of the image and the inputs it names."""
        return fingerprint({"image": self.settings.docker.image, **parts})

    def package_mount(self) -> Mount:
        return Mount(str(self.settings.package_dir), str(PACKAGE_ROOT / "docs_over_priors"))

    def build_mounts(self, *extra: Mount) -> list[Mount]:
        """The scratch volume at its own path (container paths equal host paths), the source package, `extra`."""
        scratch = str(self.scratch)
        return [Mount(scratch, scratch, read_only=False), self.package_mount(), *extra]

    def mount_input(self, path: Path, container_name: str, mounts: list[Mount]) -> str:
        """The in-container path of `path`: itself under the scratch volume, else a read-only mount of it."""
        if path.is_relative_to(self.scratch):
            return str(path)
        inside = str(INPUT_ROOT / container_name)
        mounts.append(Mount(str(path), inside))
        return inside

    def build_job(
        self,
        label: str,
        gpu: int | None,
        inner: list[str],
        timeout: int,
        mounts: list[Mount],
        prefix: str = "",
        *,
        environment: Mapping[str, str] | None = None,
        forward_secrets: bool = False,
    ) -> Job:
        name = self.container_name(label)
        argv = build_run_command(
            self.settings.docker,
            name=name,
            gpu=gpu,
            mounts=mounts,
            inner=inner,
            environment=environment,
            forward_secrets=forward_secrets,
        )
        return Job(label, tuple(argv), self.run_dir / "logs" / f"{label}.log", timeout, name, prefix)

    def sandbox_socket_mount(self, label: str) -> Mount:
        """The folder that holds the sandbox socket of evaluation `label`, as both of its containers mount it."""
        folder = self.run_dir / "sandbox" / label
        if not self.settings.dry_run:
            folder.mkdir(parents=True, exist_ok=True)
            # Only the service, root in its container, creates entries here; a sandbox user that could would bind its
            # own listener at the service's path (`verify_socket_folder`).
            folder.chmod(0o755)
        return Mount(str(folder), str(SANDBOX_SOCKET_ROOT), read_only=False)

    def start_sandbox(self, label: str, socket_mount: Mount) -> None:
        """Start the sandbox service of evaluation `label` detached."""
        name = self.container_name(label + SANDBOX_SUFFIX)
        mounts = [self.package_mount(), socket_mount]
        argv = build_sandbox_command(self.settings.docker, name=name, mounts=mounts, socket=str(SANDBOX_SOCKET))
        log = self.run_dir / "logs" / f"{label}{SANDBOX_SUFFIX}.log"
        self.execute(Job(label + SANDBOX_SUFFIX, tuple(argv), log, SANDBOX_CONTROL_TIMEOUT_SECONDS))

    def stop_sandbox(self, label: str) -> None:
        """Save the sandbox service's output to its log, then remove its container. A failure here is reported, not
        raised, so the evaluation's own outcome stays the one the step reports."""
        name = self.container_name(label + SANDBOX_SUFFIX)
        log = self.run_dir / "logs" / f"{label}{SANDBOX_SUFFIX}.log"
        for action, argv in (("logs", build_logs_command(name)), ("stop", build_remove_command(name))):
            try:
                self.execute(
                    Job(f"{label}{SANDBOX_SUFFIX}-{action}", tuple(argv), log, SANDBOX_CONTROL_TIMEOUT_SECONDS)
                )
            except StepFailed as error:
                self.say(f"sandbox {name}: {error}")

    def train(self) -> None:
        settings = self.settings
        if settings.dataset is None:
            raise ValueError("train needs --dataset")
        dataset = settings.dataset.resolve()
        rows = validate_training_file(dataset)
        self.say(f"training data: {dataset.name}, {rows} rows")
        token = DRY_RUN_TOKEN
        if not settings.dry_run:
            config = settings.package_dir / "configs" / f"{settings.config_name}.yaml"
            token = self.token(
                dataset=file_digest(dataset),
                config=file_digest(config),
                config_name=settings.config_name,
                overrides=list(settings.overrides),
                max_steps=settings.max_steps,
            )
        mounts = self.build_mounts()
        container_dataset = self.mount_input(dataset, "train.jsonl", mounts)
        inner = ["python", "-m", CONTAINER_MODULE, "train", "--run-dir", str(self.run_dir)]
        inner += ["--dataset", container_dataset, "--config-name", settings.config_name]
        inner += ["--max-steps", str(settings.max_steps)]
        for override in settings.overrides:
            inner += ["--override", override]
        job = self.build_job("train", self.gpus[0], inner, settings.train_timeout, mounts)
        outputs = [self.run_dir / "outputs" / "training_summary.json"]
        outputs += [self.run_dir / "outputs" / "adapter" / name for name in ADAPTER_FILES]
        self.step("train", outputs, token, lambda: self.execute(job))

    def eval_runs(self) -> list[EvalRun]:
        """The base and adapter runs of the final flags, then of the side-effect flags when asked for; the base run
        of the final flags is left out when `--base-completions` stands in for it, and every base run when the
        base is evaluated elsewhere (`evaluate_base` false)."""
        settings = self.settings
        passes = [("", tuple(build_final_arguments()))] if settings.final_eval else []
        if settings.side_effects:
            passes.append((SIDE_SUFFIX, tuple(build_side_effect_arguments(settings.side_effect_externals))))
        runs = []
        for suffix, arguments in passes:
            if settings.evaluate_base and (suffix or settings.base_completions is None):
                runs.append(EvalRun(BASE_LABEL + suffix, None, arguments))
            runs.append(EvalRun(settings.run_name + suffix, self.adapter_dir, arguments))
        return runs

    def evaluate(self) -> None:
        if not self.settings.dry_run:
            if not all((self.adapter_dir / name).is_file() for name in ADAPTER_FILES):
                raise ValueError(f"no complete adapter at {self.adapter_dir}: run `train` first or pass --adapter")
            (self.run_dir / "evals").mkdir(parents=True, exist_ok=True)
        slots: queue.Queue[int] = queue.Queue()
        for index in self.gpus:
            slots.put(index)
        with ThreadPoolExecutor(max_workers=len(self.gpus)) as pool:
            futures = [pool.submit(self.evaluate_one, run, slots) for run in self.eval_runs()]
        for future in futures:
            future.result()

    def evaluate_one(self, run: EvalRun, slots: "queue.Queue[int]") -> None:
        settings = self.settings
        result = self.run_dir / "evals" / f"eval_{run.label}.json"
        completions = self.run_dir / "evals" / f"completions_{run.label}.jsonl"
        token = DRY_RUN_TOKEN
        if not settings.dry_run:
            adapter = file_digest(run.adapter / "adapter_model.safetensors") if run.adapter else None
            token = self.token(arguments=list(run.arguments), adapter=adapter)
        mounts = self.build_mounts()
        inner = ["python", "-m", CONTAINER_MODULE, "eval", "--run-dir", str(self.run_dir), "--out", str(result)]
        inner += ["--completions-out", str(completions)]
        if run.adapter is not None:
            inner += ["--adapter", self.mount_input(run.adapter, "adapter", mounts)]
            inner += ["--adapter-label", f"anywhere:{settings.run_name}/adapter"]
        inner += ["--", *run.arguments]

        def action() -> None:
            gpu = slots.get()
            try:
                socket_mount = self.sandbox_socket_mount(run.label)
                try:
                    self.start_sandbox(run.label, socket_mount)
                    job = self.build_job(
                        run.label,
                        gpu,
                        inner,
                        settings.eval_timeout,
                        [*mounts, socket_mount],
                        f"[{run.label}] ",
                        environment={SERVICE_ENV: str(SANDBOX_SOCKET)},
                    )
                    self.execute(job)
                finally:
                    self.stop_sandbox(run.label)
            finally:
                slots.put(gpu)

        self.step(f"eval-{run.label}", [result, completions], token, action)

    def comparisons(self) -> list[tuple[str, Path, Path]]:
        """(report name, base completions, adapter completions) for the final flags and the side-effect pass."""
        settings = self.settings
        evals = self.run_dir / "evals"
        pairs = []
        for suffix in ("", SIDE_SUFFIX) if settings.side_effects else ("",):
            base = evals / f"completions_{BASE_LABEL}{suffix}.jsonl"
            if settings.base_completions is not None and not suffix:
                base = settings.base_completions.resolve()
            pairs.append((f"paired{suffix}", base, evals / f"completions_{settings.run_name}{suffix}.jsonl"))
        return pairs

    def compare(self) -> None:
        for name, base, tuned in self.comparisons():
            mounts = self.build_mounts()
            inner = ["python", "-m", "docs_over_priors.eval.paired"]
            inner += ["--a", self.mount_input(base, "base_completions.jsonl", mounts), "--b", str(tuned)]
            report = self.run_dir / "compare" / f"{name}.txt"
            token = DRY_RUN_TOKEN
            if not self.settings.dry_run:
                token = self.token(a=file_digest(base), b=file_digest(tuned))
            job = self.build_job(f"compare-{name}", None, inner, self.settings.eval_timeout, mounts)
            ran = self.step(name, [report], token, lambda job=job, report=report: self.write_report(job, report))
            if not ran:
                self.say(report.read_text(encoding="utf-8"))

    def write_report(self, job: Job, report: Path) -> None:
        """Run the paired comparison with its output as the report: printed, and saved under compare/."""
        if not self.settings.dry_run:
            report.parent.mkdir(parents=True, exist_ok=True)
            report.unlink(missing_ok=True)
        self.execute(Job(job.label, job.argv, report, job.timeout, job.container, job.prefix))

    def write_manifest(self) -> None:
        """`manifest.json` in the layout of the release folder: the reproduce command and every file's hash."""
        if self.settings.dry_run:
            return
        files = {}
        for folder in ("outputs", "evals", "compare"):
            for path in sorted((self.run_dir / folder).rglob("*")):
                if path.is_file():
                    entry = {"bytes": path.stat().st_size, "sha256": file_digest(path)}
                    if path.suffix == ".jsonl":
                        entry["rows"] = count_rows(path)
                    files[path.relative_to(self.run_dir).as_posix()] = entry
        manifest = {
            "reproduce": self.settings.reproduce,
            "image": self.settings.docker.image,
            "created": datetime.now(UTC).isoformat(),
            "config": self.settings.config_name,
            "overrides": list(self.settings.overrides),
            "eval_arguments": build_final_arguments(),
            "side_effect_arguments": (
                build_side_effect_arguments(self.settings.side_effect_externals)
                if self.settings.side_effects
                else None
            ),
            "files": files,
        }
        (self.run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self.say(f"manifest {self.run_dir / 'manifest.json'}")
