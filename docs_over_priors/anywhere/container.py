"""Entry point inside the Halo image: one stage of the run-anywhere pipeline, run with the HF worker's stage logic.

python -m docs_over_priors.anywhere.container prefetch --run-dir DIR
python -m docs_over_priors.anywhere.container train --run-dir DIR --dataset FILE [--max-steps N] [--override K=V]
python -m docs_over_priors.anywhere.container eval --run-dir DIR --out FILE [--adapter DIR ...] -- <run_eval flags>

Only `prefetch` takes HF_TOKEN; `eval` runs every candidate in the sandbox service that DOP_SANDBOX_SOCKET names.
"""

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

from docs_over_priors.harness.containment import SERVICE_ENV, wait_for_service
from docs_over_priors.harness.environment import drop_credentials
from docs_over_priors.hf_jobs.local_stages import ADAPTER_FILES, build_eval_command, stage_environment, train
from docs_over_priors.hf_jobs.stages import BASE_MODEL, CONFIG_NAMES
from docs_over_priors.training_overrides import validate_override

PR_SET_DUMPABLE = 4
# `docs_over_priors/anywhere/container.py` sits two levels under the folder that holds the package.
SOURCE_ROOT = Path(__file__).resolve().parents[2]


def protect_process() -> None:
    """Keep the process unreadable to the sandboxed model code its children score."""
    if ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise RuntimeError("Could not protect the container runner process")


def prefetch_base_model(root: Path) -> None:
    """Download the base model into the run's cache with HF_TOKEN, in a container that runs no other stage."""
    token = os.environ.pop("HF_TOKEN", None)
    if not token:
        raise ValueError("prefetch needs HF_TOKEN; without one the stages download the public base model themselves")
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - installed in the image, not on the host

    snapshot_download(
        BASE_MODEL, cache_dir=root / "hf" / "hub", token=token, ignore_patterns=["consolidated*.safetensors"]
    )


def run_prefetch(args: argparse.Namespace) -> int:
    prefetch_base_model(Path(args.run_dir))
    return 0


def run_train(args: argparse.Namespace) -> int:
    root, destination = Path(args.run_dir), Path(args.run_dir) / "outputs"
    # A killed attempt leaves checkpoints that a new run must not mistake for its own.
    shutil.rmtree(root / "checkpoints", ignore_errors=True)
    shutil.rmtree(destination / "adapter", ignore_errors=True)
    destination.mkdir(parents=True, exist_ok=True)
    options = {"config_name": args.config_name, "max_steps": args.max_steps, "overrides": args.override}
    train(root, destination, options, Path(args.dataset), SOURCE_ROOT)
    return 0


def run_eval(args: argparse.Namespace) -> int:
    root = Path(args.run_dir)
    adapter = Path(args.adapter) if args.adapter else None
    if adapter is not None and not all((adapter / name).is_file() for name in ADAPTER_FILES):
        raise FileNotFoundError("The adapter must be a complete LoRA checkpoint from the train stage")
    if adapter is not None and not args.adapter_label:
        raise ValueError("--adapter needs --adapter-label")
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    service = os.environ.get(SERVICE_ENV)
    if not service:
        raise ValueError(f"eval scores candidates only in a sandbox service container; set {SERVICE_ENV}")
    wait_for_service(service)
    command = build_eval_command(
        BASE_MODEL,
        Path(args.out),
        arguments,
        adapter=adapter,
        adapter_label=args.adapter_label,
        completions_out=Path(args.completions_out) if args.completions_out else None,
    )
    return subprocess.run(command, cwd=SOURCE_ROOT, env=stage_environment(root, SOURCE_ROOT), check=False).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    prefetch_parser = stages.add_parser("prefetch")
    prefetch_parser.add_argument("--run-dir", required=True)
    prefetch_parser.set_defaults(run=run_prefetch)
    train_parser = stages.add_parser("train")
    train_parser.add_argument("--run-dir", required=True)
    train_parser.add_argument("--dataset", required=True)
    train_parser.add_argument("--config-name", choices=CONFIG_NAMES, default="sft_rft")
    train_parser.add_argument("--max-steps", type=int, default=0)
    train_parser.add_argument("--override", action="append", default=[], type=validate_override)
    train_parser.set_defaults(run=run_train)
    eval_parser = stages.add_parser("eval")
    eval_parser.add_argument("--run-dir", required=True)
    eval_parser.add_argument("--out", required=True)
    eval_parser.add_argument("--completions-out")
    eval_parser.add_argument("--adapter")
    eval_parser.add_argument("--adapter-label")
    eval_parser.add_argument("arguments", nargs=argparse.REMAINDER, help="flags for docs_over_priors.eval.run_eval")
    eval_parser.set_defaults(run=run_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protect_process()
    if args.stage != "prefetch":
        # The pipeline forwards no secret to these stages; a credential set some other way goes no further.
        drop_credentials()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
