"""Paired comparison of two evaluation runs from their `--completions-out` files, matched item by item.

    python -m docs_over_priors.eval.paired --a base.jsonl --b tuned.jsonl

The difference is b minus a. With one sample per item, binary metrics use exact McNemar and other scores use an
exact sign test. With several samples, a sign test and sign-flip permutation test use the per-item means.
"""

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from docs_over_priors.catalog.in_place import MODULE
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import faithqa, general_slice, gsm8k, humaneval, libevol, mbpp_test
from docs_over_priors.eval.code_update_arena import WILSON_Z
from docs_over_priors.natural import evaluation as natural_evaluation

DEFAULT_RESAMPLES = 100_000
CUA_BENCHMARK = "code_update_arena"
CUA_CONDITIONS = ("documented", "undocumented")
PASS_BENCHMARKS = (
    general_slice.NAME,
    humaneval.NAME,
    natural_evaluation.NAME,
    mbpp_test.NAME,
    gsm8k.NAME,
    faithqa.NAME,
)
# Float noise between equal per-item means must not split one magnitude into two.
MAGNITUDE_DIGITS = 9

# metric name -> item key -> one value per sample
Metrics = dict[str, dict[tuple, list[float]]]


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


def permutation_p(differences: list[float], resamples: int, seed: int) -> float:
    """Sign-flip permutation p of the mean difference; ties between magnitudes are drawn together, bit-counted."""
    magnitudes = Counter(round(abs(value), MAGNITUDE_DIGITS) for value in differences if value)
    if not magnitudes:
        return 1.0
    observed = abs(sum(differences))
    rng = random.Random(seed)
    hits = 0
    for _ in range(resamples):
        flipped = sum(size * (2 * rng.getrandbits(count).bit_count() - count) for size, count in magnitudes.items())
        hits += abs(flipped) >= observed - 1e-9
    return (hits + 1) / (resamples + 1)


def compare_metric(
    first: dict[tuple, list[float]],
    second: dict[tuple, list[float]],
    resamples: int,
    seed: int,
    *,
    binary: bool = True,
) -> dict:
    """Paired difference (second minus first) over the items both runs scored, with the test for its sample count."""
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
        result |= {
            "test": "sign_and_permutation",
            "p": permutation_p(differences, resamples, seed),
            "sign_p": exact_binomial_p(wins, losses),
            "permutation_resamples": resamples,
        }
    return result


def compare_runs(first: list[dict], second: list[dict], resamples: int = DEFAULT_RESAMPLES, seed: int = 0) -> dict:
    metrics_a, metrics_b = collect_metrics(first), collect_metrics(second)
    return {
        name: compare_metric(
            metrics_a[name],
            metrics_b[name],
            resamples,
            seed,
            binary=not (
                name.startswith("libevol_doc_gain_") or (name.startswith("libevol_") and name.endswith("_es"))
            ),
        )
        for name in sorted(metrics_a.keys() & metrics_b.keys())
    }


def _format_row(name: str, entry: dict) -> str:
    if not entry["n"]:
        return f"{name:<32}{0:>5}  no item scored by both runs"
    interval = "n/a" if entry["ci95"] is None else f"[{entry['ci95'][0]:+.3f}, {entry['ci95'][1]:+.3f}]"
    samples = f"{entry['samples']['a']}/{entry['samples']['b']}"
    return (
        f"{name:<32}{entry['n']:>5}{samples:>7}{entry['mean_a']:>8.3f}{entry['mean_b']:>8.3f}"
        f"{entry['difference']:>+8.3f}  {interval:<17}{entry['test']:<22}{entry['p']:>7.4f}"
    )


def format_report(report: dict) -> str:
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
    args = parser.parse_args(argv)
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    try:
        report = compare_runs(read_jsonl(args.a), read_jsonl(args.b), args.resamples, args.seed)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if not report:
        parser.error("the two files share no metric")
    sys.stdout.write(json.dumps(report, indent=2) + "\n" if args.json else format_report(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
