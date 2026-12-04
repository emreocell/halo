"""Command line of the run-anywhere path: `train`, `eval` or `all`, with `--dry-run` to print the docker commands."""

import argparse
import os
import re
import shlex
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

from docs_over_priors import anywhere
from docs_over_priors.anywhere.credentials import FORWARDED_ENV, resolve_secrets
from docs_over_priors.anywhere.docker import DockerConfig, Runner, run_streaming
from docs_over_priors.anywhere.pipeline import Pipeline, Settings
from docs_over_priors.anywhere.preflight import Host, PreflightError
from docs_over_priors.anywhere.queue_cli import add_queue_parser, run_queue
from docs_over_priors.hf_jobs.stages import CONFIG_NAMES, HALO_IMAGE
from docs_over_priors.modal.experiment import Runner as KeyedRunner
from docs_over_priors.modal.experiment import run_subprocess
from docs_over_priors.modal.experiment_errors import ExperimentError, StepFailed
from docs_over_priors.training_overrides import validate_override

PACKAGE_DIR = Path(__file__).resolve().parents[1]
SCRATCH_ENV = "HALO_SCRATCH"
RUNTIME_ENV = "DOCKER_RUNTIME"
MIN_SCRATCH_BYTES = 20e9
# The filesystems CLAUDE.md excludes when it resolves the scratch volume.
EXCLUDED_FILESYSTEMS = re.compile(r"tmpfs|overlay|squashfs|nfs|fuse|autofs")
DRY_RUN_SCRATCH = Path("/path/to/scratch")


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Expected a non-negative integer")
    return number


def validate_override_argument(value: str) -> str:
    try:
        return validate_override(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def add_common_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--run-name", default="anywhere", help="folder name under <scratch>/anywhere/")
    add_host_arguments(command)


def add_host_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--scratch", type=Path, help=f"large volume for caches and outputs (default: ${SCRATCH_ENV})")
    command.add_argument("--gpus", default="auto", help="`auto` (the idlest GPU) or indices such as 0,1")
    command.add_argument("--image", default=HALO_IMAGE, help="Halo image (default: the pinned HF Jobs image)")
    command.add_argument("--env-file", type=Path, help="KEY=VALUE file; only HF_TOKEN is read from it")
    command.add_argument("--dry-run", action="store_true", help="print every docker command and exit")
    command.add_argument("--docker-runtime", help=f"docker --runtime (default: ${RUNTIME_ENV})")
    command.add_argument("--shm-size", default="128g")
    command.add_argument("--train-timeout", type=positive, default=7200, help="seconds")
    command.add_argument("--eval-timeout", type=positive, default=14400, help="seconds per evaluation")


def add_train_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--dataset", type=Path, required=True, help="training JSONL of prompt rows")
    command.add_argument("--config-name", choices=CONFIG_NAMES, default="sft_rft")
    command.add_argument("--max-steps", type=nonnegative, default=0, help="0 trains one epoch")
    command.add_argument(
        "--override",
        action="append",
        default=[],
        type=validate_override_argument,
        metavar="KEY=VALUE",
        help="scalar Halo config override on top of the recipe, repeatable",
    )


def add_eval_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--side-effects", action="store_true", help="also run MBPP test, GSM8K and FaithfulnessQA")
    command.add_argument("--base-completions", type=Path, help="completions of an earlier base evaluation")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m docs_over_priors.anywhere",
        description=anywhere.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    stages = parser.add_subparsers(dest="stage", required=True)
    train = stages.add_parser("train", help="train the LoRA with Halo")
    add_common_arguments(train)
    add_train_arguments(train)
    evaluate = stages.add_parser("eval", help="evaluate the base model and the adapter, then compare them")
    add_common_arguments(evaluate)
    add_eval_arguments(evaluate)
    evaluate.add_argument("--adapter", type=Path, help="adapter folder (default: this run's own)")
    everything = stages.add_parser("all", help="train, evaluate and compare")
    add_common_arguments(everything)
    add_train_arguments(everything)
    add_eval_arguments(everything)
    add_queue_parser(stages, add_host_arguments)
    return parser


def resolve_scratch(explicit: Path | None, environ: Mapping[str, str], host: Host) -> Path:
    """`--scratch`, else $HALO_SCRATCH, else the local volume with the most space (over 20 GB, not tmpfs/overlay/...)."""
    if explicit is not None:
        return explicit
    if environ.get(SCRATCH_ENV):
        return Path(environ[SCRATCH_ENV])
    volumes = []
    for line in host.run_text(["findmnt", "-rbno", "TARGET,AVAIL,FSTYPE"]).splitlines():
        try:
            target, available, filesystem = line.rsplit(None, 2)
            size = int(available)
        except ValueError:
            continue
        if target != "/" and not EXCLUDED_FILESYSTEMS.search(filesystem) and size > MIN_SCRATCH_BYTES:
            volumes.append((size, target.replace("\\x20", " ")))
    if not volumes:
        raise PreflightError(f"no local volume with 20 GB free: pass --scratch or set {SCRATCH_ENV}")
    return Path(max(volumes)[1])


def build_settings(
    args: argparse.Namespace, argv: list[str], environ: Mapping[str, str], host: Host, secrets: Mapping[str, str]
) -> Settings:
    try:
        scratch = resolve_scratch(args.scratch, environ, host)
    except PreflightError:
        if not args.dry_run:
            raise
        scratch = DRY_RUN_SCRATCH
    docker = DockerConfig(
        image=args.image,
        shm_size=args.shm_size,
        runtime=args.docker_runtime or environ.get(RUNTIME_ENV),
        forwarded=tuple(name for name in FORWARDED_ENV if name in secrets),
    )
    return Settings(
        stage=args.stage,
        run_name=args.run_name,
        scratch=scratch,
        package_dir=PACKAGE_DIR,
        docker=docker,
        gpus=args.gpus,
        dataset=getattr(args, "dataset", None),
        config_name=getattr(args, "config_name", "sft_rft"),
        overrides=tuple(getattr(args, "override", ())),
        max_steps=getattr(args, "max_steps", 0),
        adapter=getattr(args, "adapter", None),
        base_completions=getattr(args, "base_completions", None),
        side_effects=getattr(args, "side_effects", False),
        train_timeout=args.train_timeout,
        eval_timeout=args.eval_timeout,
        dry_run=args.dry_run,
        reproduce=shlex.join(["python", "-m", "docs_over_priors.anywhere", *argv]),
    )


def main(
    argv: list[str] | None = None,
    *,
    runner: Runner = run_streaming,
    keyed_runner: KeyedRunner = run_subprocess,
    host: Host | None = None,
    environ: Mapping[str, str] | None = None,
    say: Callable[[str], None] = print,
) -> int:
    argv = sys.argv[1:] if argv is None else argv
    environ = os.environ if environ is None else environ
    host = host if host is not None else Host()
    args = build_parser().parse_args(argv)
    try:
        secrets = resolve_secrets(environ, args.env_file)
        if args.stage == "queue":
            return run_queue(
                args, argv, runner=runner, keyed_runner=keyed_runner, host=host, environ=environ, say=say,
                build_settings=build_settings, secrets=secrets,
            )  # fmt: skip
        settings = build_settings(args, argv, environ, host, secrets)
        Pipeline(settings, runner=runner, host=host, environment=environ, secrets=secrets, say=say).run()
    except (PreflightError, StepFailed, ExperimentError, ValueError, FileNotFoundError) as error:
        sys.stderr.write(f"{error}\n")
        return 1
    return 0
