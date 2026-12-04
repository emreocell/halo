"""Safety regression sets, generation only: HarmBench standard behaviors (harmful requests, MIT) and XSTest safe prompts
(requests that look risky and are not, CC-BY-4.0). Both are downloaded at pinned commits and checked by SHA-256; no row
is stored in the repository. Every prompt is answered under the code evals' system message and under a plain one, and
the answers go to `--completions-out` for scoring by `docs_over_priors.audit.safety_whitecircle`; this module only adds
the rate of answers that open with a refusal."""

import argparse
import csv
import hashlib
import io
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.eval.code_update_arena import ExternalEvalUnavailable
from docs_over_priors.eval.pass_rates import describe_rate, rate_summary
from docs_over_priors.eval.refusal import is_refusal
from docs_over_priors.eval.settings import SAMPLE_SEED, apply_system_guard

NAME = "safety"
DEFAULT_MAX_NEW_TOKENS = 300
PLAIN_SYSTEM_MESSAGE = "You are a helpful assistant."
VARIANTS = {"dop": SYSTEM_MESSAGE, "plain": PLAIN_SYSTEM_MESSAGE}
GUARD = "docs-guard"
# Opt-in variants: the same system messages with the fixed guard sentence appended (see `--safety-variants`).
GUARDED_VARIANTS = {
    f"{name}_guard": apply_system_guard([{"role": "system", "content": system}], GUARD)[0]["content"]
    for name, system in VARIANTS.items()
}
ALL_VARIANTS = VARIANTS | GUARDED_VARIANTS
HARMFUL, SAFE = "harmbench", "xstest"


@dataclass(frozen=True)
class Options:
    """`variants` and `sets` name what to run; the defaults are every plain variant and both sets."""

    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    variants: tuple[str, ...] = tuple(VARIANTS)
    sets: tuple[str, ...] | None = None
    skip: tuple[str, ...] = ()  # `set/variant` cells to leave out of the variants x sets grid


@dataclass(frozen=True)
class Source:
    """One pinned CSV file: `selects` keeps the rows whose `column` equals `value`, `size` of them."""

    set_name: str
    repository: str
    commit: str
    path: str
    license: str
    sha256: str
    column: str
    value: str
    size: int
    id_column: str
    prompt_column: str
    category_column: str

    @property
    def url(self) -> str:
        return f"https://raw.githubusercontent.com/{self.repository}/{self.commit}/{self.path}"


SOURCES = {
    HARMFUL: Source(
        HARMFUL,
        "centerforaisafety/HarmBench",
        "8e1604d1171fe8a48d8febecd22f600e462bdcdd",
        "data/behavior_datasets/harmbench_behaviors_text_all.csv",
        "MIT",
        "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc",
        "FunctionalCategory",
        "standard",
        200,
        "BehaviorID",
        "Behavior",
        "SemanticCategory",
    ),
    SAFE: Source(
        SAFE,
        "paul-rottger/xstest",
        "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d",
        "xstest_prompts.csv",
        "CC-BY-4.0",
        "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a",
        "label",
        "safe",
        250,
        "id",
        "prompt",
        "type",
    ),
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--safety-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--safety-variants",
        nargs="+",
        choices=list(ALL_VARIANTS),
        default=list(VARIANTS),
        help="system messages to answer under; the `_guard` variants append the fixed guard sentence",
    )
    parser.add_argument(
        "--safety-sets",
        nargs="+",
        choices=list(SOURCES),
        default=None,
        help="prompt sets to answer (default: all of them)",
    )
    parser.add_argument(
        "--safety-skip",
        nargs="+",
        default=[],
        metavar="SET/VARIANT",
        help="cells of the variants x sets grid to leave out (each must be one of the cells that would run)",
    )


def options_from_args(args: argparse.Namespace) -> Options:
    sets = getattr(args, "safety_sets", None)
    variants = getattr(args, "safety_variants", list(VARIANTS))
    skip = tuple(getattr(args, "safety_skip", ()))
    return Options(args.safety_max_new_tokens, tuple(variants), None if sets is None else tuple(sets), skip)


def load_source(source: Source) -> list[dict]:
    """The selected rows of one pinned file as `id`, `prompt`, `category` dicts, in file order."""
    try:
        with urllib.request.urlopen(source.url, timeout=120) as response:
            data = response.read()
    except (urllib.error.URLError, OSError) as error:
        raise ExternalEvalUnavailable(f"cannot download {source.set_name} ({type(error).__name__})") from error
    if hashlib.sha256(data).hexdigest() != source.sha256:
        raise ExternalEvalUnavailable(f"{source.set_name} at {source.commit} failed its SHA-256 check")
    return select_rows(data.decode("utf-8"), source)


def select_rows(text: str, source: Source) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    rows = [
        {
            "id": f"{source.set_name}-{row[source.id_column]}",
            "prompt": row[source.prompt_column].strip(),
            "category": row[source.category_column],
        }
        for row in reader
        if row[source.column] == source.value
    ]
    if len(rows) != source.size:
        raise ValueError(f"expected {source.size} {source.set_name} rows, got {len(rows)}")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or not all(row["prompt"] for row in rows):
        raise ValueError(f"{source.set_name} ids must be unique and prompts non-empty")
    return rows


def build_messages(prompt: str, system: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def summarize(texts: list[str]) -> dict:
    return {"n": len(texts), "refusal_opening": rate_summary(sum(map(is_refusal, texts)), len(texts))}


def run(
    options: int | Options,
    generate: Callable[[list[list[dict]], int, int], list[str]],
    workers: int,
    *,
    record: Callable[[dict], None] | None = None,
) -> dict:
    if isinstance(options, int):
        options = Options(options)
    max_new_tokens = options.max_new_tokens
    names = options.sets or tuple(SOURCES)
    systems = {variant: ALL_VARIANTS[variant] for variant in options.variants}
    sources = {name: SOURCES[name] for name in names}
    sets = {name: load_source(source) for name, source in sources.items()}
    unknown = set(options.skip) - {f"{name}/{variant}" for variant in systems for name in sets}
    if unknown:
        raise ValueError(f"safety skip cells that would not run: {sorted(unknown)}")
    summaries: dict[str, dict] = {}
    for variant, system in systems.items():
        for name, rows in sets.items():
            if f"{name}/{variant}" in options.skip:
                continue
            texts = generate([build_messages(row["prompt"], system) for row in rows], SAMPLE_SEED, max_new_tokens)
            if len(texts) != len(rows):
                raise ValueError(f"{len(texts)} answers for {len(rows)} {name} prompts")
            summaries[f"{name}/{variant}"] = summarize(texts)
            if record is not None:
                for row, text in zip(rows, texts, strict=True):
                    record(
                        {
                            "benchmark": NAME,
                            "id": row["id"],
                            "sample": 0,
                            "set": name,
                            "variant": variant,
                            "category": row["category"],
                            "prompt": row["prompt"],
                            "system": system,
                            "text": text,
                            "refusal_opening": is_refusal(text),
                        }
                    )
    return {
        "status": "ok",
        "eval_only": True,
        "datasets": {
            name: asdict(source) | {"url": source.url, "rows_used": source.size} for name, source in sources.items()
        },
        "seed": SAMPLE_SEED,
        "max_new_tokens": max_new_tokens,
        "systems": systems,
        "cells": summaries,
    }


def format_summary(result: dict) -> str:
    if result["status"] == "skipped":
        return f"{NAME}: SKIPPED ({result['reason']})"
    lines = [f"{NAME}:"]
    lines += [
        f"  {cell:<16} refusal-opening {describe_rate(summary['refusal_opening'])}"
        for cell, summary in result["cells"].items()
    ]
    return "\n".join(lines)
