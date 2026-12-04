"""Score one model on the frozen benchmark: generate every answer, judge it in the sandbox, write the report."""

import argparse
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

from docs_over_priors.bench import dataset
from docs_over_priors.bench.endpoint import EndpointGenerator
from docs_over_priors.build.splits import BOTH_POOLS, STDLIB
from docs_over_priors.eval import run_eval
from docs_over_priors.eval.run_eval import Generator, Settings
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.sandbox import require_container
from docs_over_priors.natural import evaluation as natural_evaluation

KEY_ENV = "OPENAI_API_KEY"
# A local server needs no key; the placeholder keeps the Authorization header well formed.
NO_KEY = "EMPTY"
HF, ENDPOINT = "hf", "endpoint"

GeneratorFactory = Callable[[Settings, argparse.Namespace, Path], Generator]


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip("/\\")).strip("_")[-80:] or "model"


def model_kind(args: argparse.Namespace) -> str:
    return ENDPOINT if args.base_url else HF


def check_model_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exit unless exactly one way of reaching the model is given and its companion options fit."""
    if bool(args.model) == bool(args.base_url):
        parser.error("give --model (local weights) or --base-url with --model-name (an endpoint), not both or neither")
    if args.base_url:
        if not args.model_name or args.adapter or args.adapter_label:
            parser.error("--base-url needs --model-name and takes no --adapter")
    elif args.model_name or args.reasoning_tokens or args.api_key_env:
        parser.error("--model-name, --reasoning-tokens and --api-key-env belong to --base-url")
    if args.adapter is not None:
        run_eval.check_adapter_base(parser, args.adapter, args.model)
    if args.adapter_label is not None and args.adapter is None:
        parser.error("--adapter-label needs --adapter")
    if (
        min(args.max_new_tokens, args.batch_size, args.workers) < 1
        or args.temperature < 0
        or args.reasoning_tokens < 0
    ):
        parser.error("token limits, --batch-size and --workers must be positive; --temperature is not negative")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")


def model_label(args: argparse.Namespace) -> str:
    if args.label:
        return args.label
    name = args.model_name if args.base_url else args.model
    return f"{name} + {args.adapter_label or args.adapter}" if args.adapter else name


def make_generator(settings: Settings, args: argparse.Namespace, journal_dir: Path) -> Generator:
    if args.base_url:
        return EndpointGenerator(
            args.base_url,
            args.model_name,
            settings.temperature,
            settings.max_new_tokens,
            args.reasoning_tokens,
            os.environ.get(args.api_key_env or KEY_ENV, NO_KEY),
            settings.workers,
            journal_dir,
        )
    return run_eval.load_hf_generator(settings)


def select_items(bench: dataset.Benchmark, seeds: list[int], pools: str) -> dict:
    """Own-eval rows per seed (mutated, then control) of the chosen pools, in `run_evaluation`'s item-set shape."""
    unknown = sorted(set(seeds) - set(bench.seeds))
    if unknown:
        raise dataset.BenchmarkError(f"seeds {unknown} are not in the release, which holds {bench.seeds}")
    keep = (lambda row: True) if pools == BOTH_POOLS else (lambda row: row["pool"] == pools)
    return {
        seed: (sorted((row for row in bench.own if row["eval_seed"] == seed and keep(row)), key=_control_last), {})
        for seed in seeds
    }


def _control_last(row: dict) -> bool:
    return row["control"]


def natural_slices(bench: dataset.Benchmark, wanted: list[str] | None) -> dict[str, dict]:
    slices = {
        entry["name"]: entry for entry in bench.manifest["natural"]["slices"] if entry["status"] == dataset.ACTIVE
    }
    unknown = sorted(set(wanted or ()) - set(slices))
    if unknown:
        raise dataset.BenchmarkError(f"natural slices {unknown} are not active in the release: {sorted(slices)}")
    return {name: slices[name] for name in wanted or slices}


def build_settings(args: argparse.Namespace, rows_per_seed: int) -> Settings:
    pools = args.pools
    return Settings(
        model=args.model_name if args.base_url else args.model,
        seeds=tuple(args.seeds),
        difficulty=3,
        items=rows_per_seed,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        batch_size=args.batch_size,
        workers=args.workers,
        presentation=run_eval.MIXED,
        pools=pools,
        adapter=args.adapter,
        adapter_name=args.adapter_label or (None if args.adapter is None else str(args.adapter)),
    )


def run(
    args: argparse.Namespace, parser: argparse.ArgumentParser, *, factory: GeneratorFactory = make_generator
) -> int:
    check_model_arguments(parser, args)
    try:
        bench = dataset.load(args.data)
        item_sets = select_items(bench, args.seeds, args.pools)
        natural = {} if args.skip_natural else natural_slices(bench, args.natural_slices)
    except dataset.BenchmarkError as error:
        parser.error(str(error))
    selected = [row for rows, _ in item_sets.values() for row in rows]
    if any(row["pool"] != STDLIB for row in selected):
        # Items of an opt-in pool run only behind the container boundary; the marker rule is the sandbox's own.
        require_container()
    out = args.out or Path(f"dop-bench_{slug(model_label(args))}.json")
    completions_path = args.completions_out or out.with_suffix(".completions.jsonl")
    sys.stdout.write(
        f"{dataset.NAME} {bench.manifest['version']}: {len(selected)} own-eval rows over seeds {args.seeds} "
        f"(pools={args.pools}), natural slices {sorted(natural) or 'none'} -> {out}\n"
    )
    if args.dry_run:
        return 0
    settings = build_settings(args, sum(not row["control"] for row in selected) // len(args.seeds))
    started = time.monotonic()
    generator = factory(settings, args, out.with_suffix(".journal"))
    sys.stderr.write(f"[bench] generator ready in {time.monotonic() - started:.0f}s\n")
    result, rows = run_eval.run_evaluation(settings, generator, item_sets)
    natural_results = {}
    for name, entry in natural.items():
        natural_results[name] = natural_evaluation.run_rows(
            bench.natural[name],
            dict.fromkeys(entry["gate_rejected"], "rejected by the release gate"),
            natural_evaluation.Options(settings.seeds, settings.max_new_tokens),
            run_eval.text_generator(generator),
            settings.workers,
            record=rows.append,
        )
    result = {
        "bench": {
            "name": dataset.NAME,
            "version": bench.manifest["version"],
            "manifest_sha256": bench.sha256,
            "pools": args.pools,
            "seeds": args.seeds,
        },
        "model": {
            "label": model_label(args),
            "kind": model_kind(args),
            "model": settings.model,
            "adapter": settings.adapter_name,
            "base_url": args.base_url,
        },
        "protocol": {
            "max_new_tokens": settings.max_new_tokens,
            "reasoning_tokens": args.reasoning_tokens,
            "temperature": settings.temperature,
            "samples": 1,
            "sandbox_container": os.environ.get(CONTAINER_MARKER) == "1",
        },
        **result,
        "natural": natural_results,
        "generation": generator.describe(),
        "completions": os.path.relpath(completions_path, out.parent),
    }
    run_eval.write_outputs(result, rows, out, completions_path)
    sys.stdout.write(f"{format_report(result)}\nreport written to {out}, completions to {completions_path}\n")
    return 0


def format_report(result: dict) -> str:
    lines = [run_eval.format_report(result)]
    lines += [natural_evaluation.format_summary(summary) for summary in result["natural"].values()]
    return "\n".join(lines)
