"""Paired comparison of two evaluation runs from their `--completions-out` files, matched item by item.

    python -m docs_over_priors.eval.paired --a base.jsonl --b tuned.jsonl

The difference is b minus a. With one sample per item, binary metrics use exact McNemar and other scores use an
exact sign test. With several samples, a sign test and sign-flip permutation test use the per-item means; the
permutation p is exact (every sign pattern counted) when those means are fractions with a small denominator.
`--clusters` adds, for CodeUpdateArena, sign-flip p-values over API and update clusters (items sharing one API or one
update are not independent); `--half dev|test` keeps only that half of CodeUpdateArena.
"""

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from fractions import Fraction
from pathlib import Path

from docs_over_priors.catalog.in_place import MODULE
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import faithqa, general_slice, gsm8k, humaneval, libevol, mbpp_test
from docs_over_priors.eval.code_update_arena import CLUSTER_LEVELS, WILSON_Z, is_dev, resolve_cluster
from docs_over_priors.natural import evaluation as natural_evaluation

DEFAULT_RESAMPLES = 100_000
CUA_BENCHMARK = "code_update_arena"
CUA_CONDITIONS = ("documented", "undocumented")
CUA_METRIC_PREFIX = "cua_"
HALVES = ("dev", "test")
PASS_BENCHMARKS = (
    general_slice.NAME,
    humaneval.NAME,
    natural_evaluation.NAME,
    mbpp_test.NAME,
    gsm8k.NAME,
    faithqa.NAME,
)
# Differences are compared on an integer grid of 10**-MAGNITUDE_DIGITS, so float noise between equal per-item means
# neither splits one magnitude in two nor drops a sign pattern that ties the observed sum.
MAGNITUDE_DIGITS = 9
# The sign-flip p is exact when every difference is a fraction with at most this denominator (lcm of 1..10 samples)
# and the dynamic programme over reachable sums stays under this many steps; otherwise it is drawn.
EXACT_MAX_DENOMINATOR = 2520
EXACT_MAX_STEPS = 20_000_000

# metric name -> item key -> one value per sample
Metrics = dict[str, dict[tuple, list[float]]]
# cluster level -> item key -> cluster name
Clusterings = Mapping[str, Callable[[tuple], str]]


def _add(metrics: Metrics, name: str, key: tuple, values: list[float]) -> None:
    items = metrics.setdefault(name, {})
    if key in items:
        raise ValueError(f"{name}: item {key!r} appears twice")
    items[key] = values


def _require_distinct_samples(samples: list[dict], label: str) -> None:
    indices = [sample.get("sample", 0) for sample in samples]
    if len(set(indices)) != len(indices):
        raise ValueError(f"{label}: a sample index repeats")


def collect_metrics(rows: list[dict]) -> Metrics:
    """Per-item sample values of the synthetic slices, of each pass/fail external slice and, per condition, of
    CodeUpdateArena and LibEvolutionEval. LibEvolutionEval also compares the within-item doc gain.

    UPass leaves out the samples whose stale run timed out or crashed; an item with none left has no UPass value.
    """
    metrics: Metrics = {}
    cua: dict[tuple[str, str], list[dict]] = defaultdict(list)
    libevol_pairs: dict[tuple[int, str], dict[str, dict]] = defaultdict(dict)
    passes: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("benchmark") == CUA_BENCHMARK:
            cua[row["condition"], row["id"]].append(row)
        elif row.get("benchmark") == libevol.NAME:
            pair = libevol_pairs[row["seed"], row["id"]]
            condition = row["condition"]
            if condition not in libevol.CONDITIONS or condition in pair:
                raise ValueError(f"libevol {row['id']}: invalid or repeated condition {condition!r}")
            pair[condition] = row
        elif row.get("benchmark") in PASS_BENCHMARKS:
            passes[row["benchmark"], row.get("seed"), row["id"]].append(row)
        elif "outcomes" in row and "control" in row:
            kind = "control" if row["control"] else "mutated"
            values = [float(outcome) for outcome in row["outcomes"]]
            key = (row["seed"], row["id"])
            _add(metrics, kind, key, values)
            _add(metrics, f"{kind}_{row.get('presentation', MODULE)}", key, values)
    for (benchmark, seed, item), samples in passes.items():
        _require_distinct_samples(samples, f"{benchmark} {item}")
        _add(metrics, benchmark, (seed, item), [float(row["passed"]) for row in samples])
        if benchmark == faithqa.NAME:
            _add(metrics, f"{benchmark}_memorized", (seed, item), [float(row["memorized"]) for row in samples])
    for (condition, item), samples in cua.items():
        _require_distinct_samples(samples, f"cua {condition} {item}")
        _add(metrics, f"cua_{condition}_new_env_pass", (item,), [float(row["new_all"]) for row in samples])
        decided = [float(row["upass"]) for row in samples if not row.get("stale_unrun")]
        if decided:
            _add(metrics, f"cua_{condition}_upass", (item,), decided)
    for key, pair in libevol_pairs.items():
        if set(pair) != set(libevol.CONDITIONS):
            raise ValueError(f"libevol {key}: expected both documentation conditions")
        for metric in libevol.METRICS:
            values = {
                condition: float(row[metric]) / (100 if metric == "es" else 1) for condition, row in pair.items()
            }
            for condition, value in values.items():
                _add(metrics, f"libevol_{condition}_{metric}", key, [value])
            gain = values[libevol.WITH_DOCS] - values[libevol.WITHOUT_DOCS]
            _add(metrics, f"libevol_doc_gain_{metric}", key, [gain])
    return metrics


def exact_binomial_p(wins: int, losses: int) -> float:
    """Two-sided exact p of a fair coin giving this split; with `wins`/`losses` as the discordant counts it is McNemar."""
    total = wins + losses
    if not total:
        return 1.0
    tail = sum(math.comb(total, count) for count in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**total)


def _on_lattice(units: list[int]) -> list[int] | None:
    """Nonzero grid values as signed integers on their coarsest common rational step (thirds, sixths, tenths...), or
    None when a fraction with denominator up to EXACT_MAX_DENOMINATOR cannot reproduce the rounded value."""
    scale = 10**MAGNITUDE_DIGITS
    steps = [Fraction(unit, scale).limit_denominator(EXACT_MAX_DENOMINATOR) for unit in units]
    if any(round(step * scale) != unit for step, unit in zip(steps, units, strict=True)):
        return None
    denominator = math.lcm(*(step.denominator for step in steps))
    integers = [int(step * denominator) for step in steps]
    divisor = math.gcd(*integers)
    return [value // divisor for value in integers]


def _exact_tail(values: list[int]) -> Fraction | None:
    """Share of the 2**n sign patterns of `values` whose |sum| reaches the observed |sum|, by a dynamic programme over
    the reachable sums; None when that programme would exceed EXACT_MAX_STEPS."""
    magnitudes = Counter(abs(value) for value in values)
    width = 2 * sum(abs(value) for value in values) + 1
    if width * sum(count + 1 for count in magnitudes.values()) > EXACT_MAX_STEPS:
        return None
    counts = {0: 1}
    for size, count in magnitudes.items():
        weights = {size * (2 * plus - count): math.comb(count, plus) for plus in range(count + 1)}
        merged: dict[int, int] = defaultdict(int)
        for total, ways in counts.items():
            for shift, weight in weights.items():
                merged[total + shift] += ways * weight
        counts = merged
    observed = abs(sum(values))
    return Fraction(sum(ways for total, ways in counts.items() if abs(total) >= observed), 2 ** len(values))


def sign_flip_test(differences: list[float], resamples: int, seed: int) -> tuple[float, str]:
    """Two-sided sign-flip p of the summed differences and how it was found: "exact" over every sign pattern when the
    differences sit on a small rational lattice, else "monte_carlo" over `resamples` seeded draws (ties counted, as
    observed and flipped sums share one integer grid)."""
    units = [unit for unit in (round(value * 10**MAGNITUDE_DIGITS) for value in differences) if unit]
    if not units:
        return 1.0, "exact"
    lattice = _on_lattice(units)
    tail = None if lattice is None else _exact_tail(lattice)
    if tail is not None:
        return float(tail), "exact"
    values = units if lattice is None else lattice
    magnitudes = Counter(abs(value) for value in values)
    observed = abs(sum(values))
    rng = random.Random(seed)
    hits = 0
    for _ in range(resamples):
        flipped = sum(size * (2 * rng.getrandbits(count).bit_count() - count) for size, count in magnitudes.items())
        hits += abs(flipped) >= observed
    return (hits + 1) / (resamples + 1), "monte_carlo"


def permutation_p(differences: list[float], resamples: int, seed: int) -> float:
    """Two-sided sign-flip p of the mean difference (see `sign_flip_test`)."""
    return sign_flip_test(differences, resamples, seed)[0]


def _cluster_totals(differences: list[float], clusters: list[str]) -> list[float]:
    totals: dict[str, float] = defaultdict(float)
    for difference, cluster in zip(differences, clusters, strict=True):
        totals[cluster] += difference
    return list(totals.values())


def cluster_permutation_p(differences: list[float], clusters: list[str], resamples: int, seed: int) -> float:
    """Sign-flip permutation p of the mean difference, flipping each cluster's items together."""
    return permutation_p(_cluster_totals(differences, clusters), resamples, seed)


def compare_metric(
    first: dict[tuple, list[float]],
    second: dict[tuple, list[float]],
    resamples: int,
    seed: int,
    *,
    binary: bool = True,
    clusterings: Clusterings | None = None,
) -> dict:
    """Paired difference (second minus first) over the items both runs scored, with the test for its sample count.

    Each of `clusterings` adds `cluster_p[level]`: the cluster count and the clustered sign-flip p.
    """
    keys = sorted(first.keys() & second.keys(), key=repr)
    means_a = [statistics.fmean(first[key]) for key in keys]
    means_b = [statistics.fmean(second[key]) for key in keys]
    differences = [b - a for a, b in zip(means_a, means_b, strict=True)]
    if not binary:
        differences = [round(value, MAGNITUDE_DIGITS) for value in differences]
    samples_a = max((len(first[key]) for key in keys), default=0)
    samples_b = max((len(second[key]) for key in keys), default=0)
    wins, losses = sum(value > 0 for value in differences), sum(value < 0 for value in differences)
    result = {
        "n": len(keys),
        "unpaired": {"a": len(first) - len(keys), "b": len(second) - len(keys)},
        "samples": {"a": samples_a, "b": samples_b},
        "mean_a": statistics.fmean(means_a) if keys else None,
        "mean_b": statistics.fmean(means_b) if keys else None,
        "difference": statistics.fmean(differences) if keys else None,
        "ci95": None,
        "b_better": wins,
        "a_better": losses,
    }
    if len(keys) > 1:
        half = WILSON_Z * statistics.stdev(differences) / math.sqrt(len(keys))
        result["ci95"] = [result["difference"] - half, result["difference"] + half]
    if samples_a == samples_b == 1:
        result |= {"test": "mcnemar_exact" if binary else "sign_exact", "p": exact_binomial_p(wins, losses)}
    elif keys:
        p, method = sign_flip_test(differences, resamples, seed)
        result |= {
            "test": "sign_and_permutation",
            "p": p,
            "sign_p": exact_binomial_p(wins, losses),
            "permutation": method,
            "permutation_resamples": resamples,
        }
    if clusterings and keys:
        result["cluster_p"] = {}
        for level, cluster_of in clusterings.items():
            clusters = [cluster_of(key) for key in keys]
            p, method = sign_flip_test(_cluster_totals(differences, clusters), resamples, seed)
            result["cluster_p"][level] = {"clusters": len(set(clusters)), "p": p, "permutation": method}
    return result


def _cua_clusterings() -> Clusterings:
    return {level: lambda key, level=level: resolve_cluster(key[0], level) for level in CLUSTER_LEVELS}


def _keep_half(metrics: Metrics, half: str) -> Metrics:
    """Only the CodeUpdateArena metrics, restricted to the DEV or TEST half of their items."""
    if half not in HALVES:
        raise ValueError(f"half must be one of {HALVES}, not {half!r}")
    return {
        name: {key: values for key, values in items.items() if is_dev(key[0]) == (half == "dev")}
        for name, items in metrics.items()
        if name.startswith(CUA_METRIC_PREFIX)
    }


def compare_runs(
    first: list[dict],
    second: list[dict],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    *,
    clusters: bool = False,
    half: str | None = None,
) -> dict:
    """Every metric both runs hold; `clusters` adds API- and update-clustered p-values to the CodeUpdateArena ones."""
    metrics_a, metrics_b = collect_metrics(first), collect_metrics(second)
    if half is not None:
        metrics_a, metrics_b = _keep_half(metrics_a, half), _keep_half(metrics_b, half)
    return {
        name: compare_metric(
            metrics_a[name],
            metrics_b[name],
            resamples,
            seed,
            binary=not (
                name.startswith("libevol_doc_gain_") or (name.startswith("libevol_") and name.endswith("_es"))
            ),
            clusterings=_cua_clusterings() if clusters and name.startswith(CUA_METRIC_PREFIX) else None,
        )
        for name in sorted(metrics_a.keys() & metrics_b.keys())
    }


def _format_row(name: str, entry: dict) -> str:
    if not entry["n"]:
        return f"{name:<32}{0:>5}  no item scored by both runs"
    interval = "n/a" if entry["ci95"] is None else f"[{entry['ci95'][0]:+.3f}, {entry['ci95'][1]:+.3f}]"
    samples = f"{entry['samples']['a']}/{entry['samples']['b']}"
    row = (
        f"{name:<32}{entry['n']:>5}{samples:>7}{entry['mean_a']:>8.3f}{entry['mean_b']:>8.3f}"
        f"{entry['difference']:>+8.3f}  {interval:<17}{entry['test']:<22}{entry['p']:>7.4f}"
    )
    for level, cluster in entry.get("cluster_p", {}).items():
        row += f"  {level} {cluster['p']:.4f} ({cluster['clusters']})"
    return row


def format_report(report: dict) -> str:
    """The table; a row with clustered p-values ends with `<level> <p> (<clusters>)` per level."""
    lines = [f"{'metric':<32}{'n':>5}{'k a/b':>7}{'a':>8}{'b':>8}{'b - a':>8}  {'95% CI':<17}{'test':<22}{'p':>7}"]
    lines += [_format_row(name, entry) for name, entry in report.items()]
    unpaired = {name: entry["unpaired"] for name, entry in report.items() if any(entry["unpaired"].values())}
    if unpaired:
        lines.append(f"items scored by one run only (a/b): {unpaired}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.eval.paired", description=__doc__)
    parser.add_argument("--a", type=Path, required=True, help="completions file of the first run (the baseline)")
    parser.add_argument("--b", type=Path, required=True, help="completions file of the second run")
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES, help="permutation draws when samples > 1")
    parser.add_argument("--seed", type=int, default=0, help="seed of the permutation draws")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--clusters", action="store_true", help="add API- and update-clustered p-values to CodeUpdateArena metrics"
    )
    parser.add_argument("--half", choices=HALVES, help="only CodeUpdateArena, on this half of its items")
    args = parser.parse_args(argv)
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    try:
        report = compare_runs(
            read_jsonl(args.a), read_jsonl(args.b), args.resamples, args.seed, clusters=args.clusters, half=args.half
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if not report:
        parser.error("the two files share no metric")
    sys.stdout.write(json.dumps(report, indent=2) + "\n" if args.json else format_report(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
