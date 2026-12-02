"""Pass-rate summaries shared by the evaluation-only slices: a Wilson-interval rate and a per-seed summary."""

import statistics

from docs_over_priors.eval.breakdown import Rate
from docs_over_priors.eval.code_update_arena import wilson_interval


def rate_summary(passed: int, total: int) -> dict:
    interval = wilson_interval(passed, total)
    return {
        "passed": passed,
        "total": total,
        "rate": passed / total if total else None,
        "wilson95": list(interval) if interval else None,
    }


def seed_summary(per_seed: list[Rate], total: Rate) -> dict:
    """Per-seed rates with their mean and sample standard deviation, next to the rate pooled over every seed."""
    values = [rate.value for rate in per_seed]
    return {
        "per_seed": values,
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
        "pooled": rate_summary(total.passed, total.total),
    }


def describe_rate(rate: dict) -> str:
    if rate["rate"] is None:
        return "n/a"
    low, high = rate["wilson95"]
    return f"{rate['passed']}/{rate['total']} = {rate['rate']:.1%} [{low:.0%}-{high:.0%}]"
