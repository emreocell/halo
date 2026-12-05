"""Stage logic that needs no Hub client: the child environment, the pinned training config, the Halo launch and the
evaluator command. HF Jobs workers and the run-anywhere container runner both run their stages through it."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic

import yaml

from docs_over_priors.harness.environment import without_credentials
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.hf_jobs.stages import HALO_WORKSPACE
from docs_over_priors.recipes import require_recipe
from docs_over_priors.training_overrides import build_override_flags, validate_overrides

ADAPTER_FILES = ("trainer_state.json", "adapter_config.json", "adapter_model.safetensors")


def stage_environment(root: Path, source: Path | None = None) -> dict[str, str]:
    """The environment of a stage child: every credential variable is dropped (`is_credential`), `source` (default
    `root/source`, the folder holding the `docs_over_priors` package) joins PYTHONPATH and every cache lives under
    `root`."""
    environment = without_credentials(os.environ)
    package_root = str(source if source is not None else root / "source")
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, environment.get("PYTHONPATH")]))
    for name, path in {
        "HF_HOME": root / "hf",
        "HF_DATASETS_CACHE": root / "hf" / "datasets",
        "TMPDIR": root / "tmp",
        "HALO_DATA_ROOT": root,
        "HALO_SCRATCH": root,
    }.items():
        path.mkdir(parents=True, exist_ok=True)
        environment[name] = str(path)
    environment.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONUNBUFFERED="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        **{CONTAINER_MARKER: "1"},
        CUDA_DEVICE_MAX_CONNECTIONS="1",
    )
    return environment


def write_json(path: Path, values: dict) -> None:
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def build_eval_command(
    model: str,
    out: Path,
    arguments: list[str],
    *,
    adapter: Path | None = None,
    adapter_label: str | None = None,
    completions_out: Path | None = None,
) -> list[str]:
    command = [sys.executable, "-m", "docs_over_priors.eval.run_eval", "--model", model, "--out", str(out), *arguments]
    if adapter is not None:
        command += ["--adapter", str(adapter), "--adapter-label", adapter_label]
    if completions_out is not None:
        command += ["--completions-out", str(completions_out)]
    return command


def build_training_config(config: Path, dataset: str, output_dir: str, max_steps: int) -> dict:
    """Bind a recipe to its dataset and output, applying the existing short-run schedule."""
    values = yaml.safe_load(config.read_text(encoding="utf-8"))
    values.update(dataset=[dataset], output_dir=output_dir, push_to_hub=False, report_to="none")
    if max_steps:
        values.update(
            max_steps=max_steps,
            warmup_steps=min(values["warmup_steps"], max(1, max_steps // 10)),
            save_steps=min(values["save_steps"], max_steps),
        )
    return values


def load_training_config(root: Path, options: dict, dataset: Path, source: Path | None = None) -> Path:
    package_root = source if source is not None else root / "source"
    config = package_root / "docs_over_priors" / "configs" / f"{options['config_name']}.yaml"
    values = build_training_config(config, str(dataset), str(root / "checkpoints"), options["max_steps"])
    path = root / "train.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


def latest_adapter(output: Path) -> Path:
    checkpoints = (
        (int(path.name.removeprefix("checkpoint-")), path)
        for path in output.glob("checkpoint-*")
        if path.name.removeprefix("checkpoint-").isdigit() and all((path / name).is_file() for name in ADAPTER_FILES)
    )
    match = max(checkpoints, default=None)
    if match is None:
        raise FileNotFoundError("Halo produced no complete LoRA checkpoint")
    return match[1]


def train(root: Path, destination: Path, options: dict, dataset: Path, source: Path | None = None) -> None:
    config = load_training_config(root, options, dataset, source)
    recipe = require_recipe(options["config_name"])
    overrides = validate_overrides(options["overrides"])
    started = monotonic()
    subprocess.run(
        ["halo", "launch", recipe.launch_method, str(config), "-n", "1", *build_override_flags(overrides)],
        cwd=HALO_WORKSPACE,
        env=stage_environment(root, source),
        check=True,
    )
    adapter = latest_adapter(root / "checkpoints")
    shutil.move(str(adapter), destination / "adapter")
    write_json(
        destination / "training_summary.json",
        {
            "wall_seconds": round(monotonic() - started, 1),
            "checkpoint": adapter.name,
            "config": options["config_name"],
            "overrides": list(overrides),
        },
    )
