"""Single-command evaluation of a model on freshly generated Docs-over-Priors eval items.

    python -m docs_over_priors.eval.run_eval --model <hub id or local path> --seeds 0 1 2
    python -m docs_over_priors.eval.run_eval --model <base model> --adapter <LoRA adapter directory>

Each seed owns one block of the eval split's seed range (unseen families, held-out
functions of the seen families, and the control twins over the unmutated API) and
also seeds the sampling of that repetition. Completions come from transformers
`generate`, every prompt carries the item's own explicit system message, and the
answers are scored in the isolated evaluator. The JSON written to `--out` holds the
mean and standard deviation over seeds for every slice; stdout carries the same
numbers as text. While external benchmarks are still running, the file on disk is a checkpoint marked
`"incomplete": true` with the status of every stage and the failure that stopped the run, if any; the final file
omits both keys.
"""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from docs_over_priors.build.generation import MIXED, PRESENTATION_CHOICES, FamilyStats, generate_dataset
from docs_over_priors.build.splits import BOTH_POOLS, FAMILY_ORDER, NUMPY, STDLIB, pool_argument, pool_label
from docs_over_priors.catalog import LEVELS
from docs_over_priors.catalog.in_place import MODULE, PRESENTATIONS
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.eval import (
    code_update_arena,
    faithqa,
    general_slice,
    gsm8k,
    humaneval,
    libevol,
    mbpp_test,
    planted,
    safety,
)
from docs_over_priors.eval.breakdown import Rate, pooled
from docs_over_priors.eval.hf_generation import Completion, HfGenerator, RenderingError
from docs_over_priors.eval.settings import (
    ANSWER_INSTRUCTIONS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_ITEMS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEEDS,
    DEFAULT_TEMPERATURE,
    NO_GUARD,
    NO_INSTRUCTION,
    append_answer_instruction,
)
from docs_over_priors.harness.sandbox import require_container
from docs_over_priors.harness.scoring import score_response
from docs_over_priors.natural import evaluation as natural_evaluation

EXTERNAL_EVALS = {
    "code_update_arena": code_update_arena,
    natural_evaluation.NAME: natural_evaluation,
    general_slice.NAME: general_slice,
    humaneval.NAME: humaneval,
    mbpp_test.NAME: mbpp_test,
    gsm8k.NAME: gsm8k,
    faithqa.NAME: faithqa,
    libevol.NAME: libevol,
    safety.NAME: safety,
}
# Opt-in diagnostics: named with `--external` like the others, but part of no recipe's benchmark set.
DIAGNOSTIC_EXTERNALS = {planted.NAME: planted}
# The externals whose prompts take `--answer-instruction`; the others are refused rather than silently unchanged.
INSTRUCTED_EXTERNALS = frozenset({"code_update_arena"})
EXTERNAL_UNAVAILABLE_EXIT_CODE = 3
MAIN_STAGE = "main"
PENDING, COMPLETED, FAILED = "pending", "completed", "failed"
ADAPTER_CONFIG_FILE = "adapter_config.json"
# A completion is at most a few thousand characters; anything this long is a runaway the extractor never sees.
MAX_RESPONSE_CHARS = 200_000


def _presentation_slice(presentation: str, control: bool) -> Callable[[dict], bool]:
    return lambda row: row["control"] == control and row["presentation"] == presentation


# `family` is the family of the primary mutation, the one the item asks about. `family_seen` is only True when every
# step of a multi-step item is a seen family, so "any unseen step" is wider than "primary family unseen".
SLICES = {
    "primary_unseen_family_mutated": lambda row: not row["control"] and not row["primary_family_seen"],
    "primary_seen_family_mutated": lambda row: not row["control"] and row["primary_family_seen"],
    "any_unseen_step_mutated": lambda row: not row["control"] and not row["family_seen"],
    "all_steps_seen_mutated": lambda row: not row["control"] and row["family_seen"],
    "mutated": lambda row: not row["control"],
    "primary_unseen_family_control": lambda row: row["control"] and not row["primary_family_seen"],
    "primary_seen_family_control": lambda row: row["control"] and row["primary_family_seen"],
    "any_unseen_step_control": lambda row: row["control"] and not row["family_seen"],
    "all_steps_seen_control": lambda row: row["control"] and row["family_seen"],
    "control": lambda row: row["control"],
    **{f"mutated_{presentation}": _presentation_slice(presentation, False) for presentation in PRESENTATIONS},
    **{f"control_{presentation}": _presentation_slice(presentation, True) for presentation in PRESENTATIONS},
}
HEADLINES = ("primary_unseen_family_mutated", "any_unseen_step_mutated")
# Compatibility aliases refer to novelty across all of an item's steps.
LEGACY_SLICE_NAMES = {
    "unseen_family_mutated": "any_unseen_step_mutated",
    "seen_family_mutated": "all_steps_seen_mutated",
    "unseen_family_control": "any_unseen_step_control",
    "seen_family_control": "all_steps_seen_control",
}


def _pool_slice(pool: str, control: bool, presentation: str | None = None) -> Callable[[dict], bool]:
    return lambda row: (
        row["control"] == control
        and row["pool"] == pool
        and (presentation is None or row["presentation"] == presentation)
    )


def pool_slices(pools: str, presentation: str) -> dict[str, Callable[[dict], bool]]:
    """Slices of each selected pool, and of each pool and presentation when the run mixes both presentations.

    A run on the standard library alone adds none: its pool slice would repeat `mutated` and `control`.
    """
    if pools == STDLIB:
        return {}
    selected = (STDLIB, NUMPY) if pools == BOTH_POOLS else tuple(pools.split(","))
    splits = (None, *PRESENTATIONS) if presentation == MIXED else (None,)
    return {
        "_".join(filter(None, (kind, pool, split))): _pool_slice(pool, control, split)
        for pool in selected
        for kind, control in (("mutated", False), ("control", True))
        for split in splits
    }


class Generator(Protocol):
    def __call__(
        self, prompts: list[list[dict]], seed: int, max_new_tokens: int | None = None
    ) -> list[Completion]: ...

    def describe(self) -> dict: ...


@dataclass(frozen=True)
class Settings:
    model: str
    seeds: tuple[int, ...]
    difficulty: int
    items: int
    max_new_tokens: int
    temperature: float
    batch_size: int
    workers: int
    presentation: str = MODULE
    pools: str = STDLIB
    adapter: Path | None = None
    adapter_name: str | None = None
    answer_instruction: str = NO_INSTRUCTION
    template_default_system: bool = False
    model_revision: str | None = None


def _log(message: str) -> None:
    sys.stderr.write(f"[run_eval] {message}\n")
    sys.stderr.flush()


class ExternalNames(argparse.Action):
    """Collect benchmark names from `--external a,b` and repeated `--external` flags, once each, in the order given."""

    def __call__(self, parser, namespace, values, option_string=None):
        names = [name for name in re.split(r"[,\s]+", values) if name]
        known = EXTERNAL_EVALS | DIAGNOSTIC_EXTERNALS
        unknown = [name for name in names if name not in known]
        if unknown or not names:
            parser.error(f"argument {option_string}: choose from {', '.join(sorted(known))}, not {values!r}")
        chosen = list(getattr(namespace, self.dest))
        setattr(namespace, self.dest, chosen + [name for name in dict.fromkeys(names) if name not in chosen])


def check_adapter_base(parser: argparse.ArgumentParser, adapter: Path, model: str) -> None:
    """Exit unless `adapter` is a saved adapter directory trained on `model`: merging into any other checkpoint, a
    model that already holds an adapter's weights included, would score weights nobody trained."""
    config_path = adapter / ADAPTER_CONFIG_FILE
    if not config_path.is_file():
        parser.error(f"--adapter must be a directory holding {ADAPTER_CONFIG_FILE}")
    recorded = json.loads(config_path.read_text(encoding="utf-8")).get("base_model_name_or_path")
    if recorded != model:
        parser.error(f"--adapter was trained on {recorded!r}, so --model must name that base, not {model!r}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.eval.run_eval", description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face Hub id or local directory (Mistral3 format)")
    parser.add_argument(
        "--adapter",
        type=Path,
        default=None,
        help="LoRA adapter directory saved by Halo, merged in memory into --model, which must then be its base",
    )
    parser.add_argument(
        "--adapter-label",
        default=None,
        help="name recorded as the adapter in the result instead of the --adapter path (e.g. its Hub URI)",
    )
    parser.add_argument(
        "--model-revision", default=None, help="Hub commit of --model to load (default: the repository's main)"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="eval run seeds, one repetition each"
    )
    parser.add_argument("--difficulty", type=int, choices=LEVELS, default=3)
    parser.add_argument(
        "--n", type=int, default=DEFAULT_ITEMS, help="mutated items per seed (each gets a control twin)"
    )
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="0 decodes greedily")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="prompts per generate call")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parallel sandbox runs")
    parser.add_argument(
        "--presentation",
        choices=PRESENTATION_CHOICES,
        default=MODULE,
        help="item presentation; `mixed` reports the module and in-place slices side by side",
    )
    parser.add_argument(
        "--pools",
        type=pool_argument,
        default=STDLIB,
        help="base functions of the eval items: the standard library, an opt-in pool (numpy, pandas; they need the "
        "locked sandbox container), `all` (the standard library and numpy) or a comma list such as stdlib,pandas",
    )
    parser.add_argument(
        "--answer-instruction",
        choices=list(ANSWER_INSTRUCTIONS),
        default=NO_INSTRUCTION,
        help="append a fixed sentence to the user turn of the synthetic items and of code_update_arena (the sentence "
        "is recorded in the result); every other part of the prompt and the decoding stay as they are",
    )
    parser.add_argument("--out", type=Path, default=None, help="result JSON (default: a file in the system temp dir)")
    parser.add_argument(
        "--completions-out", type=Path, default=None, help="optional JSONL with every scored row and its answer"
    )
    parser.add_argument(
        "--external",
        action=ExternalNames,
        default=[],
        help=(
            "also run evaluation-only benchmarks, comma-separated or repeated: "
            + ", ".join(sorted(EXTERNAL_EVALS | DIAGNOSTIC_EXTERNALS))
        ),
    )
    parser.add_argument("--external-only", action="store_true", help="skip all synthetic Docs-over-Priors slices")
    code_update_arena.add_arguments(parser)
    natural_evaluation.add_arguments(parser)
    general_slice.add_arguments(parser)
    humaneval.add_arguments(parser)
    mbpp_test.add_arguments(parser)
    gsm8k.add_arguments(parser)
    faithqa.add_arguments(parser)
    libevol.add_arguments(parser)
    safety.add_arguments(parser)
    planted.add_arguments(parser)
    args = parser.parse_args(argv)
    uninstructed = [name for name in args.external if name not in INSTRUCTED_EXTERNALS]
    if args.answer_instruction != NO_INSTRUCTION and uninstructed:
        parser.error(f"--answer-instruction does not apply to --external {', '.join(uninstructed)}")
    if args.external_only and not args.external:
        parser.error("--external-only needs --external")
    cua_diagnostic = (
        args.cua_prompt_style != code_update_arena.STANDARD_PROMPT
        or args.cua_half is not None
        or args.cua_system_guard != NO_GUARD
        or args.cua_conditions != "both"
    )
    if cua_diagnostic and "code_update_arena" not in args.external:
        parser.error(
            "--cua-prompt-style, --cua-half, --cua-system-guard and --cua-conditions need --external code_update_arena"
        )
    if not 1 <= args.gsm8k_n <= gsm8k.DATASET.size:
        parser.error(f"--gsm8k-n must be between 1 and {gsm8k.DATASET.size}")
    if not 1 <= args.faithqa_n <= faithqa.POOL_SIZE:
        parser.error(f"--faithqa-n must be between 1 and {faithqa.POOL_SIZE}")
    if args.libevol_per_category < 0:
        parser.error("--libevol-per-category must be non-negative")
    if (
        min(
            args.mbpp_test_max_new_tokens,
            args.gsm8k_max_new_tokens,
            args.faithqa_max_new_tokens,
            args.libevol_max_new_tokens,
            args.safety_max_new_tokens,
            args.planted_max_new_tokens,
        )
        < 1
    ):
        parser.error("external token limits must be positive")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("--seeds must be distinct non-negative integers")
    if args.adapter_label is not None and args.adapter is None:
        parser.error("--adapter-label needs --adapter")
    if args.adapter is not None:
        check_adapter_base(parser, args.adapter, args.model)
    if args.n < 1 or args.workers < 1 or args.batch_size < 1 or args.max_new_tokens < 1 or args.temperature < 0:
        parser.error(
            "--n, --workers, --batch-size and --max-new-tokens must be positive and --temperature non-negative"
        )
    if args.cua_samples < 1:
        parser.error("--cua-samples must be positive")
    if args.cua_first_seed < 0:
        parser.error("--cua-first-seed must be non-negative")
    if args.cua_samples > 1 and args.temperature == 0:
        parser.error("--cua-samples above 1 needs --temperature above 0: greedy decoding repeats one answer")
    if args.humaneval_samples < 1:
        parser.error("--humaneval-samples must be positive")
    if args.humaneval_samples > 1 and args.temperature == 0:
        parser.error("--humaneval-samples above 1 needs --temperature above 0: greedy decoding repeats one answer")
    return args


def check_system_message(row: dict) -> None:
    """Raise unless the prompt starts with the item's fixed system message."""
    messages = row["prompt"]
    if not messages or messages[0]["role"] != "system" or messages[0]["content"] != SYSTEM_MESSAGE:
        raise RenderingError(f"item {row['id']!r} does not start with the fixed system message")


def load_hf_generator(settings: Settings) -> Generator:
    return HfGenerator(
        settings.model,
        settings.temperature,
        settings.max_new_tokens,
        settings.batch_size,
        settings.adapter,
        settings.template_default_system,
        settings.model_revision,
    )


def build_item_sets(
    settings: Settings, build_rows=generate_dataset
) -> dict[int, tuple[list[dict], dict[str, FamilyStats]]]:
    """Rows (mutated items followed by their control twins) and generation statistics for every seed."""
    item_sets = {}
    for seed in settings.seeds:
        started = time.monotonic()
        rows, stats = build_rows(
            "eval",
            settings.items,
            seed,
            settings.workers,
            settings.difficulty,
            True,
            settings.presentation,
            settings.pools,
        )
        for row in rows:
            check_system_message(row)
        item_sets[seed] = (rows, stats)
        _log(f"seed {seed}: {len(rows)} rows built in {time.monotonic() - started:.0f}s")
    return item_sets


def score_row(row: dict, seed: int, completion: Completion) -> dict:
    """Judge one completion; an empty, runaway or malformed answer earns 0 like any other failure."""
    text = completion.text
    if len(text) > MAX_RESPONSE_CHARS:
        status, detail, passed = "response_too_long", f"{len(text)} characters", False
    else:
        result = score_response(text, row["shim_source"], row["tests"])
        status, detail, passed = result.status, result.detail, result.passed
    meta = row["meta"]
    return {
        "id": row["id"],
        "seed": seed,
        "family": row["family"],
        "function": row["function"],
        "difficulty": meta["difficulty"],
        "control": row["control"],
        "family_seen": meta["family_seen"],
        "primary_family_seen": meta["primary_family_seen"],
        "presentation": meta.get("presentation", MODULE),
        "pool": pool_label(row["tests"].get("imports", ())),
        "outcomes": [passed],
        "status": status,
        "detail": detail,
        "empty": not text.strip(),
        "new_tokens": completion.new_tokens,
        "truncated": completion.truncated,
        "text": text,
    }


def score_rows(rows: list[dict], seed: int, completions: list[Completion], workers: int) -> list[dict]:
    if len(rows) != len(completions):
        raise ValueError(f"{len(completions)} completions for {len(rows)} prompts")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(lambda pair: score_row(pair[0], seed, pair[1]), zip(rows, completions, strict=True)))


def slice_stats(rates: list[Rate]) -> dict:
    """Per-seed rates plus their mean and sample standard deviation (seeds with no row in the slice are skipped)."""
    values = [rate.value for rate in rates if rate.total]
    return {
        "per_seed": [rate.value if rate.total else None for rate in rates],
        "passed": [rate.passed for rate in rates],
        "total": [rate.total for rate in rates],
        "mean": statistics.fmean(values) if values else None,
        "std": statistics.stdev(values) if len(values) > 1 else None,
    }


def summarize(scored: dict[int, list[dict]], pools: str = STDLIB, presentation: str = MODULE) -> dict:
    """Slice statistics over seeds: headline slices, then every family with its control twins."""
    seeds = list(scored)

    def stats(select: Callable[[dict], bool]) -> dict:
        return slice_stats([pooled(row for row in scored[seed] if select(row)) for seed in seeds])

    families = {}
    for family in FAMILY_ORDER:
        members = [row for rows in scored.values() for row in rows if row["family"] == family]
        if not members:
            continue
        families[family] = {
            "family_seen": members[0]["primary_family_seen"],
            "mutated": stats(lambda row, name=family: row["family"] == name and not row["control"]),
            "control": stats(lambda row, name=family: row["family"] == name and row["control"]),
        }
    slices = {name: stats(select) for name, select in (SLICES | pool_slices(pools, presentation)).items()}
    slices |= {old: slices[new] for old, new in LEGACY_SLICE_NAMES.items()}
    return {"slices": slices, "families": families}


def summarize_hygiene(scored: dict[int, list[dict]]) -> dict:
    rows = [row for seed_rows in scored.values() for row in seed_rows]
    return {
        "rows": len(rows),
        "statuses": dict(sorted(Counter(row["status"] for row in rows).items())),
        "empty_responses": sum(row["empty"] for row in rows),
        "truncated_responses": sum(row["truncated"] for row in rows),
        "mean_new_tokens": round(statistics.fmean(row["new_tokens"] for row in rows), 1) if rows else None,
    }


def describe_generation(item_sets: dict[int, tuple[list[dict], dict[str, FamilyStats]]]) -> dict:
    description = {}
    for seed, (rows, stats) in item_sets.items():
        controls = sum(row["control"] for row in rows)
        description[str(seed)] = {
            "items": len(rows) - controls,
            "controls": controls,
            "rejections": {family: dict(family_stats.rejections) for family, family_stats in stats.items()},
            "attempts": {family: family_stats.attempts for family, family_stats in stats.items()},
        }
    return description


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def points(std: float | None) -> str:
    return "n/a" if std is None else f"{std * 100:.1f}pp"


def format_slice(name: str, stats: dict) -> str:
    seeds = " ".join(percent(value) for value in stats["per_seed"])
    counts = "+".join(str(total) for total in stats["total"])
    return f"{name:<24}{percent(stats['mean']):>8}  std {points(stats['std']):>7}  seeds [{seeds}]  n=({counts})"


def adapter_suffix(settings: dict) -> str:
    return f" adapter={settings['adapter']}" if settings.get("adapter") else ""


def format_report(result: dict) -> str:
    settings = result["settings"]
    lines = [
        f"model={settings['model']}{adapter_suffix(settings)} seeds={settings['seeds']} difficulty={settings['difficulty']} "
        f"n={settings['items']} temperature={settings['temperature']} max_new_tokens={settings['max_new_tokens']}",
        "headline (pass@1 mean over seeds):",
        *(f"  {format_slice(name, result['slices'][name])}" for name in HEADLINES),
        "slices:",
        *(
            f"  {format_slice(name, stats)}"
            for name, stats in result["slices"].items()
            if name not in HEADLINES and name not in LEGACY_SLICE_NAMES
        ),
        "families (mutated vs control twin):",
    ]
    for family, entry in result["families"].items():
        novelty = "seen" if entry["family_seen"] else "unseen"
        lines.append(
            f"  {family:<18}{novelty:<7} mutated {percent(entry['mutated']['mean']):>6} "
            f"(std {points(entry['mutated']['std'])})  control {percent(entry['control']['mean']):>6} "
            f"(std {points(entry['control']['std'])})"
        )
    hygiene = result["hygiene"]
    lines.append(
        f"rows={hygiene['rows']} empty={hygiene['empty_responses']} truncated={hygiene['truncated_responses']} "
        f"mean_new_tokens={hygiene['mean_new_tokens']} statuses={hygiene['statuses']}"
    )
    return "\n".join(lines)


def sanitize(value):
    """Replace non-finite floats with None so the result is strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [sanitize(item) for item in value]
    return value


def default_output_path(args: argparse.Namespace) -> Path:
    """Identify an evaluation by its arguments, excluding the output destinations."""
    options = {name: value for name, value in vars(args).items() if name not in {"out", "completions_out"}}
    encoded = json.dumps(options, sort_keys=True, default=os.fspath).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model.strip("/\\")).strip("_") or "model"
    seeds = "-".join(str(seed) for seed in args.seeds)
    name = f"{slug[-80:]}_d{args.difficulty}_n{args.n}_s{seeds}_t{args.temperature:g}_k{args.max_new_tokens}"
    if args.presentation != MODULE:
        name += f"_p{args.presentation}"
    if args.pools != STDLIB:
        name += f"_pools{args.pools}"
    return Path(tempfile.gettempdir()) / "docs_over_priors_eval" / f"{name}_{digest}.json"


def replace_atomically(path: Path, write: Callable[[Path], None]) -> None:
    """Fill a sibling file with `write` and rename it over `path`: a crash leaves the previous file, never a torn one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_outputs(result: dict, rows: list[dict], path: Path, completions_path: Path | None) -> None:
    text = json.dumps(sanitize(result), indent=2, allow_nan=False) + "\n"
    replace_atomically(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))
    if completions_path is not None:
        replace_atomically(completions_path, lambda temporary: write_jsonl(temporary, rows))


def write_checkpoint(
    result: dict,
    stages: dict[str, str],
    failure: dict | None,
    rows: list[dict],
    path: Path,
    completions_path: Path | None,
) -> None:
    """Write what is finished so far, marked incomplete, so a crash in a later stage cannot lose it."""
    marked = {**result, "incomplete": True, "stages": dict(stages)}
    if failure is not None:
        marked["failure"] = failure
    write_outputs(marked, rows, path, completions_path)


def run_external(
    name: str, args: argparse.Namespace, generator: Generator, record: Callable[[dict], None] | None = None
) -> dict:
    """Run one external benchmark; an unavailable one is reported as skipped, never as passed."""
    module = (EXTERNAL_EVALS | DIAGNOSTIC_EXTERNALS)[name]
    try:
        return module.run(module.options_from_args(args), text_generator(generator), args.workers, record=record)
    except code_update_arena.ExternalEvalUnavailable as error:
        _log(f"external eval {name} skipped: {error}")
        return {"status": "skipped", "reason": str(error)}


def text_generator(generator: Generator) -> Callable[[list[list[dict]], int, int], list[str]]:
    return lambda prompts, seed, max_new_tokens: [c.text for c in generator(prompts, seed, max_new_tokens)]


def run_evaluation(settings: Settings, generator: Generator, item_sets: dict) -> tuple[dict, list[dict]]:
    scored: dict[int, list[dict]] = {}
    timing = {"generation_seconds": 0.0, "scoring_seconds": 0.0}
    for seed, (rows, _) in item_sets.items():
        started = time.monotonic()
        prompts = [append_answer_instruction(row["prompt"], settings.answer_instruction) for row in rows]
        completions = generator(prompts, seed, settings.max_new_tokens)
        generated = time.monotonic()
        scored[seed] = score_rows(rows, seed, completions, settings.workers)
        timing["generation_seconds"] += generated - started
        timing["scoring_seconds"] += time.monotonic() - generated
        _log(f"seed {seed}: generated in {generated - started:.0f}s, scored in {time.monotonic() - generated:.0f}s")
    result = {
        "settings": {
            "model": settings.model,
            "seeds": list(settings.seeds),
            "difficulty": settings.difficulty,
            "items": settings.items,
            "max_new_tokens": settings.max_new_tokens,
            "temperature": settings.temperature,
            "batch_size": settings.batch_size,
            "system_message": SYSTEM_MESSAGE,
            "split": "eval",
            "presentation": settings.presentation,
            "pools": settings.pools,
            "adapter": settings.adapter_name,
            "answer_instruction": {
                "name": settings.answer_instruction,
                "text": ANSWER_INSTRUCTIONS[settings.answer_instruction],
            },
            **({"model_revision": settings.model_revision} if settings.model_revision else {}),
        },
        **summarize(scored, settings.pools, settings.presentation),
        "hygiene": summarize_hygiene(scored),
        "item_generation": describe_generation(item_sets),
        "timing": {name: round(value, 1) for name, value in timing.items()},
    }
    return result, [row for rows in scored.values() for row in rows]


def main(argv: list[str] | None = None, *, load_generator=load_hf_generator, build_rows=generate_dataset) -> int:
    args = parse_args(argv)
    settings = Settings(
        model=args.model,
        seeds=tuple(args.seeds),
        difficulty=args.difficulty,
        items=args.n,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        batch_size=args.batch_size,
        workers=args.workers,
        presentation=args.presentation,
        pools=args.pools,
        adapter=args.adapter,
        adapter_name=args.adapter_label or (None if args.adapter is None else str(args.adapter)),
        answer_instruction=args.answer_instruction,
        template_default_system=args.cua_prompt_style == code_update_arena.NO_SYSTEM_PROMPT,
        model_revision=args.model_revision,
    )
    if mbpp_test.NAME in args.external:
        require_container("MBPP test items")
    if not args.external_only and settings.pools != STDLIB:
        # Building the items already runs the reference and naive solutions, so the check precedes everything.
        require_container()
    item_sets = {} if args.external_only else build_item_sets(settings, build_rows)
    started = time.monotonic()
    generator = load_generator(settings)
    _log(f"model loaded in {time.monotonic() - started:.0f}s")
    result, rows = run_evaluation(settings, generator, item_sets)
    if args.external_only:
        result = {"settings": {**result["settings"], "items": 0, "external_only": True}}
    path = args.out or default_output_path(args)
    # Throughput of the main evaluation alone; external benchmarks add their own generation afterwards.
    result |= {"generation": generator.describe(), "external": {}}
    external = result["external"]
    stages = dict.fromkeys(args.external, PENDING)
    if not args.external_only:
        stages = {MAIN_STAGE: COMPLETED, **stages}
    # Each finished stage is on disk before the next one starts, so a failure there cannot lose it.
    if args.external:
        write_checkpoint(result, stages, None, rows, path, args.completions_out)
    else:
        write_outputs(result, rows, path, args.completions_out)
    if not args.external_only:
        sys.stdout.write(f"{format_report(result)}\n")
    sys.stdout.flush()
    for name in args.external:
        try:
            external[name] = run_external(name, args, generator, rows.append if args.completions_out else None)
        except BaseException as error:
            stages[name] = FAILED
            failure = {"stage": name, "error": f"{type(error).__name__}: {error}"}
            write_checkpoint(result, stages, failure, rows, path, args.completions_out)
            raise
        stages[name] = COMPLETED if external[name]["status"] == "ok" else external[name]["status"]
        write_checkpoint(result, stages, None, rows, path, args.completions_out)
        sys.stdout.write(f"{(EXTERNAL_EVALS | DIAGNOSTIC_EXTERNALS)[name].format_summary(external[name])}\n")
    if external:
        result["generation_incl_external"] = generator.describe()
        write_outputs(result, rows, path, args.completions_out)
    sys.stdout.write(f"result written to {path}\n")
    skipped = any(outcome["status"] == "skipped" for outcome in external.values())
    return EXTERNAL_UNAVAILABLE_EXIT_CODE if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
