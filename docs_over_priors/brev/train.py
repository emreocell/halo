"""Run the pinned Round 3 Halo SFT recipe on one Brev GPU."""

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from difflib import unified_diff
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from time import monotonic
from unittest.mock import patch

import yaml

from docs_over_priors.anywhere.docker import Job, run_streaming
from docs_over_priors.brev.images import HALO_IMAGE, VOLUME_MOUNT
from docs_over_priors.harness.environment import without_credentials
from docs_over_priors.hf_jobs.local_stages import build_training_config, write_json
from docs_over_priors.hf_jobs.stages import HALO_WORKSPACE
from docs_over_priors.modal.checkpoints import require_latest_adapter, validate_output_name
from docs_over_priors.recipes import require_recipe
from docs_over_priors.training_overrides import build_override_flags, split_override_list

CONFIG_NAME = "sft_rft"
CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
DATA_ROOT = PurePosixPath(VOLUME_MOUNT)
MINIMUM_DISK_GIB = 50


@dataclass(frozen=True)
class TrainingPlan:
    work: Path
    dataset: Path
    output_name: str
    gpu: int
    overrides: tuple[str, ...]
    values: dict

    @property
    def container_name(self) -> str:
        return f"r3-brev-train-{self.output_name}"

    @property
    def config(self) -> Path:
        return self.work / "configs" / f"{self.output_name}.yaml"

    @property
    def adapter_root(self) -> Path:
        return self.work / "checkpoints" / self.output_name

    def halo_path(self, path: Path) -> str:
        return (DATA_ROOT / path.relative_to(self.work).as_posix()).as_posix()

    def halo_command(self) -> list[str]:
        command = ["halo", "launch", require_recipe(CONFIG_NAME).launch_method, self.halo_path(self.config)]
        if self.overrides:
            command += ["--", *build_override_flags(self.overrides)]
        return command

    def docker_command(self) -> list[str]:
        command = [
            "docker", "run", "--rm", "--name", self.container_name, "--gpus", f"device={self.gpu}",
            "--pull", "never", "--ipc=host", "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
        ]
        for key, value in {
            "PYTHONPATH": HALO_WORKSPACE,
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": DATA_ROOT / "hf",
            "HF_DATASETS_CACHE": DATA_ROOT / "hf" / "datasets",
            "TMPDIR": DATA_ROOT / "tmp",
            "HALO_DATA_ROOT": DATA_ROOT,
            "HALO_SCRATCH": DATA_ROOT,
            "HALO_IN_CONTAINER": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        }.items():
            command += ["-e", f"{key}={value}"]
        for path in (self.work / "hf", self.work / "tmp", self.adapter_root, self.dataset, self.config):
            mode = ":ro" if path in (self.dataset, self.config) else ""
            command += ["-v", f"{path}:{self.halo_path(path)}{mode}"]
        return [*command, "-w", HALO_WORKSPACE, "--entrypoint", "halo", HALO_IMAGE, *self.halo_command()[1:]]


def build_plan(work: Path, dataset: str, output_name: str, max_steps: int, overrides: str, gpu: int) -> TrainingPlan:
    """Map a scratch-relative or absolute dataset onto the same path under Modal's /mnt/halo."""
    work = work.resolve()
    path = (work / dataset).resolve()
    if not dataset or not path.is_relative_to(work) or path.suffix != ".jsonl":
        raise ValueError("dataset must name a JSONL file inside --work-dir")
    if max_steps < 0 or gpu < 0:
        raise ValueError("max-steps and gpu must be nonnegative")
    validate_output_name(output_name)
    values = build_training_config(
        CONFIG_ROOT / f"{CONFIG_NAME}.yaml",
        str(DATA_ROOT / path.relative_to(work).as_posix()),
        str(DATA_ROOT / "checkpoints" / output_name),
        max_steps,
    )
    return TrainingPlan(work, path, output_name, gpu, split_override_list(overrides), values)


def modal_command_and_config(plan: TrainingPlan, max_steps: int) -> tuple[list[str], dict]:
    """Build the reference with the actual Modal app and WhiteHalo 1.3.0 CPU planner."""
    environment = without_credentials(os.environ) | {"MODAL_CONFIG_PATH": os.devnull}
    try:
        with patch.dict(os.environ, environment, clear=True):
            import whitehalo  # noqa: PLC0415 - optional CPU dry-run dependency
            from whitehalo.codec import encode_inline_config_yaml  # noqa: PLC0415 - optional CPU dry-run dependency

            from docs_over_priors.modal import train_halo  # noqa: PLC0415 - optional CPU dry-run dependency
            from docs_over_priors.modal.inline_config import build_inline_config  # noqa: PLC0415 - optional SDK
    except ImportError as exc:
        raise RuntimeError("--dry-run requires the CPU-only modal and whitehalo==1.3.0 SDKs") from exc
    if version("whitehalo") != "1.3.0":
        raise RuntimeError("--dry-run requires the same whitehalo==1.3.0 SDK that Modal uses")
    if HALO_IMAGE != train_halo.HALO_IMAGE:
        raise RuntimeError(f"training image differs: Brev {HALO_IMAGE}, Modal {train_halo.HALO_IMAGE}")

    with patch.object(train_halo, "CONFIG_ROOT", str(CONFIG_ROOT)):
        values = train_halo.load_config(
            CONFIG_NAME, plan.dataset.relative_to(plan.work).as_posix(), plan.output_name, max_steps
        )
    # Modal is POSIX. When the proof runs on Windows, restore its path spelling before SDK serialization.
    values["dataset"] = [Path(value).as_posix() for value in values["dataset"]]
    values["output_dir"] = Path(values["output_dir"]).as_posix()
    inline = build_inline_config(values)
    request = train_halo.build_launch_request(CONFIG_NAME, inline, plan.overrides)
    with whitehalo.HaloClient(mode=whitehalo.ExecutionMode.CONTAINER) as client:
        command = list(client.plan_launch(request).argv)
    config = yaml.safe_load(encode_inline_config_yaml(inline, resolved_output_dir=inline.output_dir))
    return command, config


def dry_run(plan: TrainingPlan, max_steps: int) -> int:
    command, config = modal_command_and_config(plan, max_steps)
    brev = yaml.safe_dump({"command": shlex.join(plan.halo_command()), "config": plan.values}, sort_keys=True)
    sys.stdout.write(f"Brev Docker command\n{shlex.join(plan.docker_command())}\n")
    sys.stdout.write(f"Brev command and config\n{brev}Modal command and config\n")
    sys.stdout.write(yaml.safe_dump({"command": shlex.join(command), "config": config}, sort_keys=True))

    # The plan uses the dry-run host's interpreter and a hash-derived staging path for the Modal YAML.
    if command[:3] == ["python", "-m", "halo.cli"]:
        command = ["halo", *command[3:]]
    command[3] = plan.halo_path(plan.config)
    modal = yaml.safe_dump({"command": shlex.join(command), "config": config}, sort_keys=True)
    sys.stdout.write("Diff normalizes the Halo executable and the generated YAML filename.\n")
    diff = "".join(unified_diff(modal.splitlines(True), brev.splitlines(True), fromfile="Modal", tofile="Brev"))
    sys.stdout.write(diff or "Diff: empty\n")
    return int(bool(diff))


def terminate_training(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def run_training(plan: TrainingPlan, timeout: int) -> int:
    if plan.adapter_root.exists() or plan.config.exists():
        raise FileExistsError("output name already exists; choose a new --output-name")
    if not plan.dataset.is_file() or not plan.dataset.stat().st_size:
        raise FileNotFoundError("copy a nonempty training JSONL into --work-dir before running train")
    if shutil.disk_usage(plan.work).free < MINIMUM_DISK_GIB * 1024**3:
        raise RuntimeError(f"training requires at least {MINIMUM_DISK_GIB} GiB free in --work-dir")
    environment = without_credentials(os.environ)
    subprocess.run(
        ["nvidia-smi", "-i", str(plan.gpu), "--query-gpu=name,memory.free,memory.total", "--format=csv"],
        check=True, env=environment, timeout=30,
    )
    for subdir in ("hf/datasets", "tmp", "configs", "checkpoints", "logs"):
        (plan.work / subdir).mkdir(parents=True, exist_ok=True)
    plan.adapter_root.mkdir()
    with plan.config.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(plan.values, handle)
    log = plan.work / "logs" / f"train-{plan.output_name}.log"
    job = Job(plan.output_name, tuple(plan.docker_command()), log, timeout, container=plan.container_name)
    sys.stdout.write(f"Starting {plan.container_name}. Log: {log}\n")
    sys.stdout.flush()
    started = monotonic()
    previous = signal.signal(signal.SIGTERM, terminate_training)
    try:
        with open(os.devnull, "w", encoding="utf-8") as console:
            returncode = run_streaming(job, environment, (), console=console)
    finally:
        signal.signal(signal.SIGTERM, previous)
    if returncode:
        return returncode
    adapter = require_latest_adapter(plan.adapter_root)
    summary = {
        "adapter": str(adapter),
        "config": CONFIG_NAME,
        "overrides": list(plan.overrides),
        "wall_seconds": round(monotonic() - started, 1),
    }
    write_json(plan.adapter_root / "training_summary.json", summary)
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-name", required=True)
    parser.add_argument("--max-steps", default=0, type=int)
    parser.add_argument("--overrides", default="", help="comma-separated Halo KEY=VALUE overrides")
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--timeout", default=7200, type=int, help="maximum container lifetime in seconds")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.timeout <= 0:
            raise ValueError("timeout must be positive")
        plan = build_plan(args.work_dir, args.dataset_path, args.output_name, args.max_steps, args.overrides, args.gpu)
        if args.dry_run:
            return dry_run(plan, args.max_steps)
        return run_training(plan, args.timeout)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"train: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
