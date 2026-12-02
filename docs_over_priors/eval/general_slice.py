"""Score a model on the held-out split of the original general Python tasks, as an evaluation-only slice.

    python -m docs_over_priors.eval.run_eval --model <model> --external general

The fifty tasks of the `eval` split of `docs_over_priors.general_tasks` are asked once per eval seed with the
generator of the main evaluation and judged by the same sandbox scorer. The replay split trains the model and is
never loaded here.
"""

import argparse
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from docs_over_priors.eval.breakdown import Rate, group_by, pooled
from docs_over_priors.eval.pass_rates import describe_rate, rate_summary, seed_summary
from docs_over_priors.general_tasks import eval_records, load_tasks
from docs_over_priors.harness.scoring import score_response

NAME = "general"
DEFAULT_MAX_NEW_TOKENS = 700


@dataclass(frozen=True)
class Options:
    seeds: tuple[int, ...]
    max_new_tokens: int


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("general capability slice (held-out original Python tasks)")
    group.add_argument("--general-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)


def options_from_args(args: argparse.Namespace) -> Options:
    return Options(tuple(args.seeds), args.general_max_new_tokens)


def run(
    options: Options,
    generate: Callable[[list[list[dict]], int, int], list[str]],
    workers: int,
    *,
    record: Callable[[dict], None] | None = None,
) -> dict:
    """Pass@1 per seed on the eval split; raises ValueError when the generator returns a wrong number of answers."""
    rows = eval_records(load_tasks("eval"))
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
                        "category": row["category"],
                        "difficulty": row["difficulty"],
                        "status": score.status,
                        "detail": score.detail,
                        "passed": score.passed,
                        "text": text,
                    }
                )
        per_seed.append(Rate(sum(score.passed for score in scores), len(scores)))
    scored = [{**row, "outcomes": outcomes[row["id"]]} for row in rows]
    return {
        "status": "ok",
        "eval_only": True,
        "split": "eval",
        "n": len(rows),
        "seeds": list(options.seeds),
        "max_new_tokens": options.max_new_tokens,
        "pass": seed_summary(per_seed, pooled(scored)),
        "by_category": _by(scored, "category"),
        "by_difficulty": _by(scored, "difficulty"),
        "statuses": dict(sorted(statuses.items())),
    }


def _by(scored: list[dict], field: str) -> dict:
    return {
        key: rate_summary(rate.passed, rate.total) for key, rate in group_by(scored, lambda row: row[field]).items()
    }


def format_summary(result: dict) -> str:
    summary = result["pass"]
    seeds = " ".join(f"{rate:.1%}" for rate in summary["per_seed"])
    std = "n/a" if summary["std"] is None else f"{summary['std'] * 100:.1f}pp"
    lines = [
        f"general (evaluation only, held-out original tasks): {result['n']} tasks, seeds {result['seeds']}",
        f"  pass@1 mean {summary['mean']:.1%} (std {std}) seeds [{seeds}]  pooled {describe_rate(summary['pooled'])}",
        *(f"  {key:<10} {describe_rate(rate)}" for key, rate in result["by_difficulty"].items()),
    ]
    return "\n".join(lines)
