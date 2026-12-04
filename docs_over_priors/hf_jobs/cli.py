"""Parse local stage requests without importing GPU dependencies."""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir

from docs_over_priors.build.splits import pool_argument
from docs_over_priors.eval import run_eval
from docs_over_priors.hf_jobs.stages import (
    ARTIFACT_URI,
    BASE_MODEL,
    CONFIG_NAMES,
    MERGED_MODEL_CONTEXT,
    validate_artifact,
)
from docs_over_priors.training_overrides import validate_override, validate_overrides

DEFAULT_FLAVORS = {"train": "h200", "merge": "cpu-xl", "eval": "l40sx1", "sample": "l40sx1"}
GPU_FLAVORS = ("l4x1", "l40sx1", "a100-large", "h100", "h200", "rtx-pro-6000", "a10g-large")
TRAIN_FLAVORS = ("h100", "h200")
CPU_FLAVORS = ("cpu-xl", "cpu-performance")


@dataclass(frozen=True)
class Request:
    repo_id: str
    namespace: str
    prefix: str
    stage: str
    options: dict
    input_path: Path | None
    downloads: dict[str, Path]
    flavor: str
    timeout: int
    max_cost: float | None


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


def nonnegative_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Expected a finite non-negative number")
    return number


def validate_override_argument(value: str) -> str:
    try:
        return validate_override(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    train = subparsers.add_parser("train", help="Train SFT, offline GRPO or DPO LoRA")
    train.add_argument("--config-name", choices=CONFIG_NAMES, default="sft_reference")
    train.add_argument("--dataset-path", type=Path)
    train.add_argument("--max-steps", type=nonnegative, default=0)
    train.add_argument(
        "--override",
        action="append",
        default=[],
        type=validate_override_argument,
        metavar="KEY=VALUE",
        help="scalar Halo config override on top of the pinned recipe, repeatable (e.g. --override kl_beta=0.05)",
    )
    merge = subparsers.add_parser("merge", help="Merge the retained LoRA checkpoint into BF16 weights")
    merge.add_argument("--adapter", help="Adapter URI printed by train")
    evaluate = subparsers.add_parser("eval", help="Run the Transformers and sandbox evaluator")
    evaluate.add_argument("--model", default="base", help="base, Hub model ID or model URI printed by merge")
    evaluate.add_argument(
        "--adapter",
        help="Adapter URI printed by train, merged in memory into the base model (needs --model base)",
    )
    evaluate.add_argument("--seeds", nargs="+", default=list(map(str, run_eval.DEFAULT_SEEDS)))
    evaluate.add_argument("--n", type=positive, default=run_eval.DEFAULT_ITEMS)
    evaluate.add_argument("--difficulty", type=int, choices=run_eval.LEVELS, default=3)
    evaluate.add_argument("--presentation", choices=run_eval.PRESENTATION_CHOICES, default=run_eval.MODULE)
    evaluate.add_argument("--pools", type=pool_argument, default=run_eval.STDLIB)
    evaluate.add_argument("--max-new-tokens", type=positive, default=run_eval.DEFAULT_MAX_NEW_TOKENS)
    evaluate.add_argument("--temperature", type=nonnegative_number, default=run_eval.DEFAULT_TEMPERATURE)
    evaluate.add_argument("--batch-size", type=positive, default=run_eval.DEFAULT_BATCH_SIZE)
    evaluate.add_argument(
        "--external",
        action=run_eval.ExternalNames,
        default=[],
        help=f"comma-separated or repeated: {', '.join(sorted(run_eval.EXTERNAL_EVALS))}",
    )
    evaluate.add_argument(
        "--external-only", action="store_true", help="skip the synthetic slices and run only the --external ones"
    )
    evaluate.add_argument("--cua-n", type=nonnegative, default=run_eval.code_update_arena.DEFAULT_ITEMS)
    evaluate.add_argument("--cua-samples", type=positive, default=1)
    evaluate.add_argument("--completions-out", type=Path)
    sample = subparsers.add_parser("sample", help="Sample BF16 Ministral completions with vLLM")
    sample.add_argument("--model", default="base", help="base or model URI printed by merge")
    sample.add_argument("--adapter", help="Adapter URI printed by train (requires --model base)")
    sample.add_argument("--input-path", "--dataset-path", type=Path)
    sample.add_argument("--num-prompts", type=nonnegative, default=0)
    sample.add_argument("--num-samples", type=positive, default=4)
    sample.add_argument("--temperature", type=nonnegative_number, default=0.7)
    sample.add_argument("--max-tokens", type=positive, default=700)
    sample.add_argument("--max-model-len", type=positive, default=4096)
    sample.add_argument("--chunk-size", type=positive, default=512)
    sample.add_argument("--seed", type=nonnegative, default=0)

    for stage, command, flavors, default_timeout in (
        ("train", train, TRAIN_FLAVORS, 3600),
        ("merge", merge, CPU_FLAVORS, 1800),
        ("eval", evaluate, GPU_FLAVORS, 2700),
        ("sample", sample, GPU_FLAVORS, 1800),
    ):
        command.add_argument("--repo", help="Private Hub dataset ID (default: <account>/halo-dop-work)")
        command.add_argument("--namespace", help="Jobs billing namespace (default: authenticated user)")
        command.add_argument("--job-id", help="Reconnect to a submitted job and retrieve its artifacts")
        command.add_argument("--output-name", help="Label used in the immutable artifact path")
        command.add_argument("--flavor", choices=flavors, default=DEFAULT_FLAVORS[stage])
        command.add_argument("--timeout", type=positive, default=default_timeout, help="Job timeout in seconds")
        command.add_argument("--max-cost", type=nonnegative_number, help="Maximum estimated job charge in USD")
        command.add_argument("--out", type=Path, help="Local result, samples or stage summary destination")
    return parser


def eval_arguments(args: argparse.Namespace) -> list[str]:
    seeds = " ".join(args.seeds).split()
    arguments = [
        "--seeds",
        *seeds,
        "--n",
        str(args.n),
        "--difficulty",
        str(args.difficulty),
        "--presentation",
        args.presentation,
        "--pools",
        args.pools,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
        "--batch-size",
        str(args.batch_size),
        "--cua-n",
        str(args.cua_n),
        "--cua-samples",
        str(args.cua_samples),
    ]
    for external in args.external:
        arguments += ["--external", external]
    if args.external_only:
        arguments.append("--external-only")
    run_eval.parse_args(["--model", BASE_MODEL, *arguments])
    return arguments


def resolve_data_path(path: Path) -> Path:
    """Resolve a local input or output path outside the credential directory."""
    if any(part.casefold() == "_keys" for part in path.parts):
        raise ValueError("Use paths outside the credential directory")
    resolved = path.resolve()
    if any(part.casefold() == "_keys" for part in resolved.parts):
        raise ValueError("Use paths outside the credential directory")
    return resolved


def build_request(args: argparse.Namespace, account: str, run_id: str) -> Request:
    source = getattr(args, "dataset_path", None) or getattr(args, "input_path", None)
    if args.stage in {"sample", "train"} and source is None and not args.job_id:
        raise ValueError("A local JSONL input is required")
    if source is not None:
        source = resolve_data_path(source)
        if source.suffix.lower() != ".jsonl" or not source.is_file():
            raise ValueError("The input path must point to a local JSONL file")
    repo_id = args.repo or f"{account}/halo-dop-work"
    name = args.output_name or (args.config_name if args.stage == "train" else args.stage)
    stage = args.stage
    downloads = {}
    prefix = f"runs/{name}-{run_id}"
    if stage == "eval":
        model = BASE_MODEL if args.model == "base" else args.model
        if args.adapter and model != BASE_MODEL:
            raise ValueError("--adapter is merged into the base model: use --model base, not a merged model")
        workspace_model = model.startswith(ARTIFACT_URI)
        if workspace_model:
            model = validate_artifact(model, repo_id, "model")
        options = {
            "model": model,
            "workspace_model": workspace_model,
            "adapter": validate_artifact(args.adapter, repo_id, "adapter") if args.adapter else None,
            "arguments": eval_arguments(args),
            "save_completions": args.completions_out is not None,
        }
        downloads["result.json"] = args.out or Path(gettempdir()) / f"{name}-{run_id}.json"
        if args.completions_out is not None:
            downloads["completions.jsonl"] = args.completions_out
    elif stage == "sample":
        if args.adapter and args.model != "base":
            raise ValueError("--adapter requires --model base")
        model = None if args.model == "base" else validate_artifact(args.model, repo_id, "model")
        if args.temperature == 0 and args.num_samples != 1:
            raise ValueError("Greedy vLLM sampling requires --num-samples 1")
        if args.max_tokens >= args.max_model_len:
            raise ValueError("--max-tokens must leave room for the prompt in --max-model-len")
        if model is not None and args.max_model_len > MERGED_MODEL_CONTEXT:
            raise ValueError(f"Merged Ministral models require --max-model-len at most {MERGED_MODEL_CONTEXT}")
        options = {
            "model": model,
            "adapter": validate_artifact(args.adapter, repo_id, "adapter") if args.adapter else None,
            "arguments": [
                "--num-prompts",
                str(args.num_prompts),
                "--num-samples",
                str(args.num_samples),
                "--temperature",
                str(args.temperature),
                "--max-tokens",
                str(args.max_tokens),
                "--max-model-len",
                str(args.max_model_len),
                "--chunk-size",
                str(args.chunk_size),
                "--seed",
                str(args.seed),
            ],
        }
        downloads["completions.jsonl"] = args.out or Path(gettempdir()) / f"{name}-{run_id}.jsonl"
    elif stage == "train":
        options = {
            "config_name": args.config_name,
            "max_steps": args.max_steps,
            "overrides": list(validate_overrides(args.override)),
        }
        if args.out is not None:
            downloads["training_summary.json"] = args.out
    else:
        if not args.adapter and not args.job_id:
            raise ValueError("Merge requires --adapter from a completed train job")
        options = {"adapter": validate_artifact(args.adapter, repo_id, "adapter")} if args.adapter else {}
        if args.out is not None:
            downloads["merge_summary.json"] = args.out
    downloads = {name: resolve_data_path(path) for name, path in downloads.items()}
    destinations = set(downloads.values())
    if len(destinations) != len(downloads) or any(path.exists() for path in destinations):
        raise ValueError("Use distinct local output paths that do not exist yet")
    return Request(
        repo_id,
        args.namespace or account,
        prefix,
        stage,
        options,
        source,
        downloads,
        args.flavor,
        args.timeout,
        args.max_cost,
    )
