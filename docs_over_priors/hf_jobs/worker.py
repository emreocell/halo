"""Run a stage and publish its artifacts from a Halo container, in three processes the bootstrap starts in turn.

`prepare` downloads the request and every input with HF_TOKEN; `run` executes the stage from an environment that
holds no credential and touches no Hub API; `publish` uploads the outputs with HF_TOKEN. HF Jobs runs one container
with network access, so model-written code cannot be cut off from the network here; instead the eval stage scores
each candidate as a pool user of its own and refuses to start while a credential is readable.
"""

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from docs_over_priors.harness.environment import drop_credentials, verify_credentials_unreachable
from docs_over_priors.harness.sandbox_users import DEFAULT_UID_BASE, UID_BASE_ENV
from docs_over_priors.hf_jobs.bootstrap import PR_SET_DUMPABLE, SOURCE_FOLDER, STATUS_FILE
from docs_over_priors.hf_jobs.local_stages import (
    ADAPTER_FILES,
    build_eval_command,
    stage_environment,
    train,
    write_json,
)
from docs_over_priors.hf_jobs.stages import BASE_MODEL, HALO_WORKSPACE, build_artifact_uri

PLAN_FILE = "plan.json"
MINIMUM_DISK_GIB = {"train": 50, "merge": 50, "eval": 25, "sample": 25}


def fetch_input(repo_id: str, prefix: str, revision: str, filename: str) -> Path:
    return Path(hf_hub_download(repo_id, f"{prefix}/{filename}", repo_type="dataset", revision=revision))


def fetch_directory(repo_id: str, revision: str, path: str, work: Path) -> Path:
    snapshot_download(repo_id, repo_type="dataset", revision=revision, allow_patterns=f"{path}/*", local_dir=work)
    directory = work / path
    if not directory.is_dir():
        raise FileNotFoundError(f"Workspace artifact is missing: {path}")
    return directory


def fetch_adapter(repo_id: str, revision: str, path: str, work: Path) -> Path:
    adapter = fetch_directory(repo_id, revision, path, work)
    if not all((adapter / name).is_file() for name in ADAPTER_FILES):
        raise FileNotFoundError("A workspace adapter must be a complete LoRA checkpoint from the train stage")
    return adapter


def preflight(root: Path, min_disk_gib: int, *, gpu: bool) -> None:
    free = shutil.disk_usage(root).free
    sys.stdout.write(f"Scratch available: {free / 1024**3:.1f} GiB\n")
    sys.stdout.flush()
    if free < min_disk_gib * 1024**3:
        raise RuntimeError(f"Stage requires {min_disk_gib} GiB of free scratch")
    if gpu:
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv"], check=True, timeout=30
        )


def prepare_eval(root: Path, options: dict, repo_id: str, revision: str) -> dict:
    model = options["model"]
    if options["workspace_model"]:
        model = str(fetch_directory(repo_id, revision, model, root / "input"))
    elif model != BASE_MODEL and HfApi().repo_info(model, repo_type="model").private:
        # Into the job folder, whose `hf/` the sandbox users cannot enter (`seal_job_folder`), not the home cache.
        model = snapshot_download(
            model, cache_dir=root / "hf" / "hub", ignore_patterns=["consolidated*.safetensors"]
        )
    adapter = fetch_adapter(repo_id, revision, options["adapter"], root / "input") if options["adapter"] else None
    return {
        "model": model,
        "adapter": str(adapter) if adapter is not None else None,
        "adapter_label": build_artifact_uri(repo_id, options["adapter"]) if adapter is not None else None,
        "arguments": options["arguments"],
        "save_completions": options["save_completions"],
    }


def seal_job_folder(root: Path) -> None:
    """Open the job folder to the sandbox users only as far as they must go: they pass through it and `tmp/` (their
    working directories live there, under random names) and read `source/` (sealed by the bootstrap); every other
    entry (`input/` with the private model and adapter, `hf/`, `outputs/`, the plan) is root's alone."""
    root.chmod(0o711)
    for entry in root.iterdir():
        if entry.name == SOURCE_FOLDER:
            continue
        if entry.name == "tmp":
            entry.chmod(0o711)
        else:
            entry.chmod(0o700 if entry.is_dir() else 0o600)


def scoring_environment(root: Path) -> dict[str, str]:
    """The evaluator's environment, with every sandbox child dropped to a pool user of its own: as root a candidate
    could read a root process's environment or rewrite the bundled source the token-holding publish phase imports,
    and sharing one user, candidates could reach each other's processes. Raises unless this process is root, since
    only root can drop a child to another user."""
    if os.geteuid() != 0:
        raise RuntimeError("the eval stage runs its sandbox children as unprivileged users, so it must run as root")
    environment = stage_environment(root) | {UID_BASE_ENV: str(DEFAULT_UID_BASE)}
    seal_job_folder(root)
    return environment


def evaluate(root: Path, destination: Path, plan: dict) -> int:
    """Run the evaluator, which scores model-written code in its sandbox children; the exit code is the evaluator's."""
    verify_credentials_unreachable(uid=DEFAULT_UID_BASE)
    env = scoring_environment(root)
    command = build_eval_command(
        plan["model"],
        destination / "result.json",
        plan["arguments"],
        adapter=Path(plan["adapter"]) if plan["adapter"] is not None else None,
        adapter_label=plan["adapter_label"],
        completions_out=destination / "completions.jsonl" if plan["save_completions"] else None,
    )
    return subprocess.run(command, cwd=root / SOURCE_FOLDER, env=env, check=False).returncode


def prepare_sample(root: Path, options: dict, repo_id: str, prefix: str, revision: str) -> dict:
    model, adapter = options.get("model"), options.get("adapter")
    return {
        "input": str(fetch_input(repo_id, prefix, revision, "input.jsonl")),
        "model": str(fetch_directory(repo_id, revision, model, root / "input")) if model else None,
        "adapter": str(fetch_adapter(repo_id, revision, adapter, root / "input")) if adapter else None,
        "arguments": options["arguments"],
    }


def sample(root: Path, destination: Path, plan: dict) -> None:
    command = [
        sys.executable,
        "-m",
        "docs_over_priors.hf_jobs.sampling",
        plan["input"],
        str(destination / "completions.jsonl"),
        *plan["arguments"],
    ]
    for kind in ("model", "adapter"):
        if plan[kind] is not None:
            command += [f"--{kind}", plan[kind]]
    subprocess.run(command, cwd=root / "source", env=stage_environment(root), check=True)


def merge(root: Path, destination: Path, plan: dict) -> None:
    started = monotonic()
    subprocess.run(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            f"--adapter_dir={plan['adapter']}",
            f"--output_dir={destination / 'model'}",
            "--device_map=cpu",
        ],
        cwd=HALO_WORKSPACE,
        env=stage_environment(root),
        check=True,
    )
    write_json(destination / "merge_summary.json", {"wall_seconds": round(monotonic() - started, 1)})


def prepare(repo_id: str, prefix: str, revision: str, root: Path) -> None:
    """Check the host, download the stage's inputs and write the plan the run phase follows."""
    request = json.loads(fetch_input(repo_id, prefix, revision, "request.json").read_text(encoding="utf-8"))
    stage, options = request["stage"], request["options"]
    preflight(root, MINIMUM_DISK_GIB[stage], gpu=stage != "merge")
    if stage == "eval":
        inputs = prepare_eval(root, options, repo_id, revision)
    elif stage == "merge":
        inputs = {"adapter": str(fetch_adapter(repo_id, revision, options["adapter"], root / "input"))}
    elif stage == "train":
        inputs = {"dataset": str(fetch_input(repo_id, prefix, revision, "input.jsonl")), "options": options}
    else:
        inputs = prepare_sample(root, options, repo_id, prefix, revision)
    write_json(root / PLAN_FILE, {"stage": stage, "inputs": inputs})


def run(root: Path) -> int:
    """Run the planned stage into `root/outputs` and record its exit code; a stage that fails before it has one raises
    and records nothing, so nothing is published."""
    drop_credentials()
    plan = json.loads((root / PLAN_FILE).read_text(encoding="utf-8"))
    stage, inputs = plan["stage"], plan["inputs"]
    destination = root / "outputs"
    destination.mkdir()
    returncode = 0
    if stage == "eval":
        returncode = evaluate(root, destination, inputs)
    elif stage == "merge":
        merge(root, destination, inputs)
    elif stage == "train":
        train(root, destination, inputs["options"], Path(inputs["dataset"]))
    else:
        sample(root, destination, inputs)
    write_json(root / STATUS_FILE, {"returncode": returncode})
    return returncode


def publish(repo_id: str, prefix: str, root: Path) -> None:
    """Upload the outputs of a run that recorded its exit code: all of a finished one, a failed eval's partial result."""
    returncode = json.loads((root / STATUS_FILE).read_text(encoding="utf-8"))["returncode"]
    destination = root / "outputs"
    if returncode and not any(destination.iterdir()):
        return
    api = HfApi()
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise RuntimeError("Workspace must be private to publish job artifacts")
    api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=destination, path_in_repo=f"{prefix}/outputs")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.hf_jobs.worker", description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for name, workspace in (("prepare", True), ("run", False), ("publish", True)):
        phase = phases.add_parser(name)
        if workspace:
            phase.add_argument("repo_id")
            phase.add_argument("prefix")
        if name == "prepare":
            phase.add_argument("revision")
        phase.add_argument("root", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise RuntimeError("Could not protect the job transfer process")
    if args.phase == "prepare":
        prepare(args.repo_id, args.prefix, args.revision, args.root)
    elif args.phase == "run":
        return run(args.root)
    else:
        publish(args.repo_id, args.prefix, args.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
