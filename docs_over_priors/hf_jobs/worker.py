"""Run stages and publish their artifacts from a Halo container."""

import ctypes
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from docs_over_priors.hf_jobs.bootstrap import PR_SET_DUMPABLE
from docs_over_priors.hf_jobs.local_stages import (
    ADAPTER_FILES,
    build_eval_command,
    stage_environment,
    train,
    write_json,
)
from docs_over_priors.hf_jobs.stages import BASE_MODEL, HALO_WORKSPACE, build_artifact_uri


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


def evaluate(root: Path, destination: Path, options: dict, repo_id: str, revision: str) -> int:
    model = options["model"]
    if options["workspace_model"]:
        model = str(fetch_directory(repo_id, revision, model, root / "input"))
    elif model != BASE_MODEL and HfApi().repo_info(model, repo_type="model").private:
        model = snapshot_download(model, ignore_patterns=["consolidated*.safetensors"])
    adapter = fetch_adapter(repo_id, revision, options["adapter"], root / "input") if options["adapter"] else None
    command = build_eval_command(
        model,
        destination / "result.json",
        options["arguments"],
        adapter=adapter,
        adapter_label=build_artifact_uri(repo_id, options["adapter"]) if adapter is not None else None,
        completions_out=destination / "completions.jsonl" if options["save_completions"] else None,
    )
    return subprocess.run(command, cwd=root / "source", env=stage_environment(root), check=False).returncode


def sample(root: Path, destination: Path, options: dict, repo_id: str, prefix: str, revision: str) -> None:
    input_path = fetch_input(repo_id, prefix, revision, "input.jsonl")
    command = [
        sys.executable,
        "-m",
        "docs_over_priors.hf_jobs.sampling",
        str(input_path),
        str(destination / "completions.jsonl"),
        *options["arguments"],
    ]
    if model := options.get("model"):
        model_path = fetch_directory(repo_id, revision, model, root / "input")
        command += ["--model", str(model_path)]
    if adapter := options.get("adapter"):
        adapter_path = fetch_adapter(repo_id, revision, adapter, root / "input")
        command += ["--adapter", str(adapter_path)]
    subprocess.run(command, cwd=root / "source", env=stage_environment(root), check=True)


def merge(root: Path, destination: Path, options: dict, repo_id: str, revision: str) -> None:
    adapter = fetch_adapter(repo_id, revision, options["adapter"], root / "input")
    started = monotonic()
    subprocess.run(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            f"--adapter_dir={adapter}",
            f"--output_dir={destination / 'model'}",
            "--device_map=cpu",
        ],
        cwd=HALO_WORKSPACE,
        env=stage_environment(root),
        check=True,
    )
    write_json(destination / "merge_summary.json", {"wall_seconds": round(monotonic() - started, 1)})


def main() -> None:
    repo_id, prefix, revision, directory = sys.argv[1:]
    if ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise RuntimeError("Could not protect the job transfer process")
    root = Path(directory)
    request = json.loads(fetch_input(repo_id, prefix, revision, "request.json").read_text(encoding="utf-8"))
    stage, options = request["stage"], request["options"]
    minimum_disk = {"train": 50, "merge": 50, "eval": 25, "sample": 25}
    preflight(root, minimum_disk[stage], gpu=stage != "merge")
    destination = root / "outputs"
    destination.mkdir()
    returncode = 0
    if stage == "eval":
        returncode = evaluate(root, destination, options, repo_id, revision)
    elif stage == "merge":
        merge(root, destination, options, repo_id, revision)
    elif stage == "train":
        train(root, destination, options, fetch_input(repo_id, prefix, revision, "input.jsonl"))
    elif stage == "sample":
        sample(root, destination, options, repo_id, prefix, revision)
    if not returncode or any(destination.iterdir()):
        api = HfApi()
        if not api.repo_info(repo_id, repo_type="dataset").private:
            raise RuntimeError("Workspace must be private to publish job artifacts")
        api.upload_folder(
            repo_id=repo_id, repo_type="dataset", folder_path=destination, path_in_repo=f"{prefix}/outputs"
        )
    if returncode:
        raise SystemExit(returncode)


if __name__ == "__main__":
    main()
