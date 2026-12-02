"""Single-command evaluation of a model on freshly generated Docs-over-Priors eval items.

    python -m docs_over_priors.eval.run_eval --model <hub id or local path> --seeds 0 1 2

Each seed owns one block of the eval split's seed range (unseen families, held-out
functions of the seen families, and the control twins over the unmutated API) and
also seeds the sampling of that repetition. Completions come from transformers
`generate`, every prompt carries the item's own explicit system message, and the
answers are scored in the isolated evaluator. The JSON written to `--out` holds the
mean and standard deviation over seeds for every slice; stdout carries the same
numbers as text.
"""

import argparse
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

from docs_over_priors.build.generation import PRESENTATION_CHOICES, FamilyStats, generate_dataset
from docs_over_priors.build.splits import FAMILY_ORDER
from docs_over_priors.catalog import LEVELS
from docs_over_priors.catalog.in_place import MODULE, PRESENTATIONS
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.eval import code_update_arena
from docs_over_priors.eval.breakdown import Rate, pooled
from docs_over_priors.harness.scoring import score_response
from docs_over_priors.natural import evaluation as natural_evaluation

DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_ITEMS = 128
DEFAULT_MAX_NEW_TOKENS = 700
DEFAULT_TEMPERATURE = 0.7
DEFAULT_BATCH_SIZE = 32
EXTERNAL_EVALS = {"code_update_arena": code_update_arena, natural_evaluation.NAME: natural_evaluation}
EXTERNAL_UNAVAILABLE_EXIT_CODE = 3
# A completion is at most a few thousand characters; anything this long is a runaway the extractor never sees.
MAX_RESPONSE_CHARS = 200_000
# The Hub chat template of Ministral 3 renders a dated default system prompt when a conversation has no system
# message of its own. These phrases belong to that default text and never to an item's explicit one.
DEFAULT_PROMPT_MARKERS = ("Le Chat", "The current date is", "knowledge base was last updated")
RENDER_PREVIEW_CHARS = 160
MIB = 1024 * 1024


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
# Names the result files and their readers used before the primary/any-step split; they always meant "any step".
LEGACY_SLICE_NAMES = {
    "unseen_family_mutated": "any_unseen_step_mutated",
    "seen_family_mutated": "all_steps_seen_mutated",
    "unseen_family_control": "any_unseen_step_control",
    "seen_family_control": "all_steps_seen_control",
}


@dataclass(frozen=True)
class Completion:
    """One generated answer: its text, how many tokens it took and whether it ran into the token limit."""

    text: str
    new_tokens: int
    truncated: bool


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


class RenderingError(RuntimeError):
    """A rendered prompt does not carry exactly the explicit system message of its item."""


def _log(message: str) -> None:
    sys.stderr.write(f"[run_eval] {message}\n")
    sys.stderr.flush()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.eval.run_eval", description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face Hub id or local directory (Mistral3 format)")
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
    parser.add_argument("--out", type=Path, default=None, help="result JSON (default: a file in the system temp dir)")
    parser.add_argument(
        "--completions-out", type=Path, default=None, help="optional JSONL with every scored row and its answer"
    )
    parser.add_argument(
        "--external",
        choices=sorted(EXTERNAL_EVALS),
        action="append",
        default=[],
        help="also run an evaluation-only benchmark (code_update_arena downloads its data; natural needs no network)",
    )
    code_update_arena.add_arguments(parser)
    natural_evaluation.add_arguments(parser)
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("--seeds must be distinct non-negative integers")
    if args.n < 1 or args.workers < 1 or args.batch_size < 1 or args.max_new_tokens < 1 or args.temperature < 0:
        parser.error(
            "--n, --workers, --batch-size and --max-new-tokens must be positive and --temperature non-negative"
        )
    if args.cua_samples < 1:
        parser.error("--cua-samples must be positive")
    if args.cua_samples > 1 and args.temperature == 0:
        parser.error("--cua-samples above 1 needs --temperature above 0: greedy decoding repeats one answer")
    return args


def check_system_message(row: dict) -> None:
    """Raise unless the prompt starts with the item's fixed system message."""
    messages = row["prompt"]
    if not messages or messages[0]["role"] != "system" or messages[0]["content"] != SYSTEM_MESSAGE:
        raise RenderingError(f"item {row['id']!r} does not start with the fixed system message")


def check_rendering(rendered: str, system_text: str) -> None:
    """Raise when `rendered` lacks the explicit system text or carries the template's dated default prompt."""
    if system_text not in rendered:
        raise RenderingError("the rendered prompt does not contain the explicit system message")
    found = [marker for marker in DEFAULT_PROMPT_MARKERS if marker in rendered and marker not in system_text]
    if found:
        raise RenderingError(f"the rendered prompt carries the template's default system prompt ({found})")


def render_prompts(tokenizer, prompts: list[list[dict]]) -> list[str]:
    """Apply the chat template to every conversation and verify each rendering."""
    rendered = []
    for messages in prompts:
        if not messages or messages[0]["role"] != "system":
            raise RenderingError("every prompt needs an explicit system message as its first message")
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        check_rendering(text, messages[0]["content"])
        rendered.append(text)
    return rendered


def length_batches(texts: list[str], batch_size: int) -> list[list[int]]:
    """Indices of `texts` in batches of similar length, which keeps left padding (and wasted compute) small."""
    order = sorted(range(len(texts)), key=lambda index: (len(texts[index]), index))
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def cut_at_stop(ids: list[int], stop_ids: set[int]) -> tuple[list[int], bool]:
    """The tokens before the first stop token, and whether the generation ran into its token limit instead."""
    stops = [position for position, token in enumerate(ids) if token in stop_ids]
    return (ids[: stops[0]], False) if stops else (ids, True)


def sampling_arguments(temperature: float, max_new_tokens: int, pad_token_id: int | None) -> dict:
    """`generate` keyword arguments: plain temperature sampling (no top-k, no nucleus), or greedy at temperature 0."""
    settings = {"max_new_tokens": max_new_tokens, "pad_token_id": pad_token_id}
    if temperature > 0:
        return {**settings, "do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0}
    return {**settings, "do_sample": False}


class HfGenerator:
    """Batched transformers `generate` in bfloat16 on one device, from a Hub id or a local Mistral3 directory."""

    def __init__(self, model: str, temperature: float, max_new_tokens: int, batch_size: int):
        import torch  # noqa: PLC0415 - torch and transformers are absent from the CPU-only test environment
        import transformers  # noqa: PLC0415

        self._torch, self._transformers = torch, transformers
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._temperature, self._max_new_tokens, self._batch_size = temperature, max_new_tokens, batch_size
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(model)
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = transformers.AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, device_map=self._device, attn_implementation="sdpa"
        )
        self._model.eval()
        self._eos_ids = self._resolve_eos_ids()
        self._seconds = 0.0
        self._prompt_tokens = self._new_tokens = self._prompts = 0
        self._first_rendering: dict = {}
        if self._device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def __call__(self, prompts: list[list[dict]], seed: int, max_new_tokens: int | None = None) -> list[Completion]:
        torch = self._torch
        limit = max_new_tokens or self._max_new_tokens
        texts = render_prompts(self._tokenizer, prompts)
        completions: list[Completion | None] = [None] * len(texts)
        self._transformers.set_seed(seed)
        started = time.monotonic()
        for indices in length_batches(texts, self._batch_size):
            batch = self._tokenizer(
                [texts[index] for index in indices], return_tensors="pt", padding=True, add_special_tokens=False
            )
            self._note_rendering(texts[indices[0]], batch["input_ids"][0][batch["attention_mask"][0].bool()])
            inputs = {name: batch[name].to(self._device) for name in ("input_ids", "attention_mask")}
            with torch.inference_mode():
                output = self._model.generate(
                    **inputs, **sampling_arguments(self._temperature, limit, self._tokenizer.pad_token_id)
                )
            generated = output[:, inputs["input_ids"].shape[1] :].cpu()
            self._prompt_tokens += int(inputs["attention_mask"].sum())
            for index, row in zip(indices, generated, strict=True):
                completions[index] = self._finish(row)
        self._seconds += time.monotonic() - started
        self._prompts += len(texts)
        return completions

    def describe(self) -> dict:
        torch = self._torch
        info = {
            "torch": str(torch.__version__),
            "transformers": str(self._transformers.__version__),
            "device": self._device,
            "dtype": "bfloat16",
            "prompts": self._prompts,
            "prompt_tokens": self._prompt_tokens,
            "new_tokens": self._new_tokens,
            "generate_seconds": round(self._seconds, 1),
            "first_rendered_prompt": self._first_rendering,
        }
        if self._device == "cuda":
            info["gpu"] = torch.cuda.get_device_name(0)
            info["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / MIB)
            info["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / MIB)
        return info

    def _resolve_eos_ids(self) -> set[int]:
        eos = self._model.generation_config.eos_token_id
        if eos is None:
            eos = self._tokenizer.eos_token_id
        return set(eos) if isinstance(eos, list | tuple) else {int(eos)}

    def _finish(self, row) -> Completion:
        kept, truncated = cut_at_stop(row.tolist(), self._eos_ids)
        self._new_tokens += len(kept)
        return Completion(self._tokenizer.decode(kept, skip_special_tokens=True), len(kept), truncated)

    def _note_rendering(self, text: str, ids) -> None:
        if not self._first_rendering:
            self._first_rendering = {"text_head": text[:RENDER_PREVIEW_CHARS], "first_token_ids": ids[:6].tolist()}


def load_hf_generator(settings: Settings) -> Generator:
    return HfGenerator(settings.model, settings.temperature, settings.max_new_tokens, settings.batch_size)


def build_item_sets(
    settings: Settings, build_rows=generate_dataset
) -> dict[int, tuple[list[dict], dict[str, FamilyStats]]]:
    """Rows (mutated items followed by their control twins) and generation statistics for every seed."""
    item_sets = {}
    for seed in settings.seeds:
        started = time.monotonic()
        rows, stats = build_rows(
            "eval", settings.items, seed, settings.workers, settings.difficulty, True, settings.presentation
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


def summarize(scored: dict[int, list[dict]]) -> dict:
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
    slices = {name: stats(select) for name, select in SLICES.items()}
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


def format_report(result: dict) -> str:
    settings = result["settings"]
    lines = [
        f"model={settings['model']} seeds={settings['seeds']} difficulty={settings['difficulty']} "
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


def default_output_path(settings: Settings) -> Path:
    """Named after every setting that changes the numbers, so two runs of one model do not overwrite each other."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", settings.model.strip("/\\")).strip("_") or "model"
    seeds = "-".join(str(seed) for seed in settings.seeds)
    name = (
        f"{slug[-80:]}_d{settings.difficulty}_n{settings.items}_s{seeds}"
        f"_t{settings.temperature:g}_k{settings.max_new_tokens}.json"
    )
    if settings.presentation != MODULE:
        name = name.replace(".json", f"_p{settings.presentation}.json")
    return Path(tempfile.gettempdir()) / "docs_over_priors_eval" / name


def write_outputs(result: dict, rows: list[dict], path: Path, completions_path: Path | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if completions_path is not None:
        completions_path.parent.mkdir(parents=True, exist_ok=True)
        with completions_path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def run_external(
    name: str, args: argparse.Namespace, generator: Generator, record: Callable[[dict], None] | None = None
) -> dict:
    """Run one external benchmark; an unavailable one is reported as skipped, never as passed."""
    module = EXTERNAL_EVALS[name]
    try:
        return module.run(module.options_from_args(args), _text_generator(generator), args.workers, record=record)
    except code_update_arena.ExternalEvalUnavailable as error:
        _log(f"external eval {name} skipped: {error}")
        return {"status": "skipped", "reason": str(error)}


def _text_generator(generator: Generator) -> Callable[[list[list[dict]], int, int], list[str]]:
    return lambda prompts, seed, max_new_tokens: [c.text for c in generator(prompts, seed, max_new_tokens)]


def run_evaluation(settings: Settings, generator: Generator, item_sets: dict) -> tuple[dict, list[dict]]:
    scored: dict[int, list[dict]] = {}
    timing = {"generation_seconds": 0.0, "scoring_seconds": 0.0}
    for seed, (rows, _) in item_sets.items():
        started = time.monotonic()
        completions = generator([row["prompt"] for row in rows], seed, settings.max_new_tokens)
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
        },
        **summarize(scored),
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
    )
    item_sets = build_item_sets(settings, build_rows)
    started = time.monotonic()
    generator = load_generator(settings)
    _log(f"model loaded in {time.monotonic() - started:.0f}s")
    result, rows = run_evaluation(settings, generator, item_sets)
    path = args.out or default_output_path(settings)
    # Throughput of the main evaluation alone; external benchmarks add their own generation afterwards.
    result |= {"generation": generator.describe(), "external": {}}
    # The main numbers are on disk before any external benchmark starts, so a failure there cannot lose them.
    write_outputs(result, rows, path, args.completions_out)
    sys.stdout.write(f"{format_report(result)}\n")
    sys.stdout.flush()
    external = result["external"]
    for name in args.external:
        external[name] = run_external(name, args, generator, rows.append if args.completions_out else None)
        sys.stdout.write(f"{EXTERNAL_EVALS[name].format_summary(external[name])}\n")
    if external:
        result["generation_incl_external"] = generator.describe()
        write_outputs(result, rows, path, args.completions_out)
    sys.stdout.write(f"result written to {path}\n")
    skipped = any(outcome["status"] == "skipped" for outcome in external.values())
    return EXTERNAL_UNAVAILABLE_EXIT_CODE if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
