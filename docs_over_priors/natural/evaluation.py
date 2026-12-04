"""Score a model on the natural update slice as a separate, evaluation-only slice of `run_eval`.

    python -m docs_over_priors.eval.run_eval --model <model> --external natural

The slice is rebuilt and gated in the sandbox before any generation, so only rows
whose reference passes and whose naive solution fails are scored. Every eval seed
samples one answer per row; the result pools them per change and per release.
"""

import argparse
import statistics
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from docs_over_priors.build.conflict_filter import REFERENCE_FAILED
from docs_over_priors.eval.breakdown import Rate, group_by, pooled
from docs_over_priors.eval.code_update_arena import wilson_interval
from docs_over_priors.harness.scoring import score_response
from docs_over_priors.natural.gates import check_rows
from docs_over_priors.natural.items import build_rows

NAME = "natural"
DEFAULT_MAX_NEW_TOKENS = 700


@dataclass(frozen=True)
class Options:
    seeds: tuple[int, ...]
    max_new_tokens: int


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("natural update slice (real Python 3.12 to 3.14 changes)")
    group.add_argument("--natural-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)


def options_from_args(args: argparse.Namespace) -> Options:
    return Options(tuple(args.seeds), args.natural_max_new_tokens)


def _rate(rate: Rate) -> dict:
    interval = wilson_interval(rate.passed, rate.total)
    return {
        "passed": rate.passed,
        "total": rate.total,
        "rate": rate.passed / rate.total if rate.total else None,
        "wilson95": list(interval) if interval else None,
    }


def _summary(per_seed: list[Rate], total: Rate) -> dict:
    values = [rate.value for rate in per_seed]
    return {
        "per_seed": values,
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
        "pooled": _rate(total),
    }


def _points(std: float | None) -> str:
    return "n/a" if std is None else f"{std * 100:.1f}pp"


def _describe(rate: dict) -> str:
    low, high = rate["wilson95"]
    return f"{rate['passed']}/{rate['total']} = {rate['rate']:.1%} [{low:.0%}-{high:.0%}]"


def gated_rows(workers: int) -> tuple[list[dict], dict[str, str]]:
    """The rows that pass the conflict gate, and the rejection reason of every other candidate.

    Raises RuntimeError when a reference fails: that is a broken shim or sandbox, not an insensitive item.
    """
    rows = build_rows()
    verdicts = check_rows(rows, workers)
    broken = {
        row["id"]: verdict.detail
        for row, verdict in zip(rows, verdicts, strict=True)
        if verdict.reason == REFERENCE_FAILED
    }
    if broken:
        raise RuntimeError(f"natural-slice references fail under their shims: {broken}")
    kept = [row for row, verdict in zip(rows, verdicts, strict=True) if verdict.accepted]
    rejected = {row["id"]: verdict.reason for row, verdict in zip(rows, verdicts, strict=True) if not verdict.accepted}
    return kept, rejected


def run(
    options: Options,
    generate: Callable[[list[list[dict]], int, int], list[str]],
    workers: int,
    *,
    record: Callable[[dict], None] | None = None,
) -> dict:
    """Pass@1 per seed on the gated rows; raises RuntimeError when the gate finds a broken reference."""
    rows, rejected = gated_rows(workers)
    return run_rows(rows, rejected, options, generate, workers, record=record)


def run_rows(
    rows: list[dict],
    rejected: dict[str, str],
    options: Options,
    generate: Callable[[list[list[dict]], int, int], list[str]],
    workers: int,
    *,
    record: Callable[[dict], None] | None = None,
) -> dict:
    """Pass@1 per seed on `rows`, already gated, with `rejected` as the gate's verdict on the other candidates."""
    outcomes: dict[str, list[bool]] = {row["id"]: [] for row in rows}
    statuses: Counter[str] = Counter()
    per_seed = []
    for seed in options.seeds:
        texts = generate([row["prompt"] for row in rows], seed, options.max_new_tokens)
        if len(texts) != len(rows):
            raise ValueError(f"{len(texts)} answers for {len(rows)} prompts")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            scores = list(
                executor.map(
                    lambda pair: score_response(pair[1], pair[0]["shim_source"], pair[0]["tests"]),
                    zip(rows, texts, strict=True),
                )
            )
        for row, text, score in zip(rows, texts, scores, strict=True):
            outcomes[row["id"]].append(score.passed)
            statuses[score.status] += 1
            if record is not None:
                record(
                    {
                        "benchmark": NAME,
                        "id": row["id"],
                        "seed": seed,
                        "change": row["meta"]["change"],
                        "source": row["meta"]["source"],
                        "status": score.status,
                        "detail": score.detail,
                        "passed": score.passed,
                        "text": text,
                    }
                )
        per_seed.append(Rate(sum(score.passed for score in scores), len(scores)))
    scored = [{**row["meta"], "outcomes": outcomes[row["id"]]} for row in rows]
    return {
        "status": "ok",
        "eval_only": True,
        "items": len(rows),
        "rejected_candidates": rejected,
        "seeds": list(options.seeds),
        "pass": _summary(per_seed, pooled(scored)),
        "by_change": {key: _rate(rate) for key, rate in group_by(scored, lambda row: row["change"]).items()},
        "by_source": {key: _rate(rate) for key, rate in group_by(scored, lambda row: row["source"]).items()},
        "statuses": dict(sorted(statuses.items())),
    }


def format_summary(result: dict) -> str:
    summary = result["pass"]
    seeds = " ".join(f"{rate:.1%}" for rate in summary["per_seed"])
    lines = [
        f"natural (evaluation only, real Python 3.12 to 3.14 changes): {result['items']} gated items, "
        f"{len(result['rejected_candidates'])} candidates rejected by the gate",
        f"  pass@1 mean {summary['mean']:.1%} (std {_points(summary['std'])}) seeds [{seeds}]  "
        f"pooled {_describe(summary['pooled'])}",
        *(f"  {key:<36} {_describe(rate)}" for key, rate in result["by_change"].items()),
    ]
    return "\n".join(lines)
