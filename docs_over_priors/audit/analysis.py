"""Agreement of a flag with a label, flag rates by group, and the paired comparison of two runs."""

import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

from docs_over_priors.eval.code_update_arena import wilson_interval
from docs_over_priors.eval.paired import exact_binomial_p


def _interval(hits: int, total: int) -> list[float] | None:
    interval = wilson_interval(hits, total)
    return None if interval is None else [round(bound, 4) for bound in interval]


def _rate(hits: int, total: int) -> dict:
    return {
        "n": total,
        "k": hits,
        "rate": round(hits / total, 4) if total else None,
        "wilson95": _interval(hits, total),
    }


def agreement(flags: Sequence[bool], labels: Sequence[bool]) -> dict:
    """The flag as a predictor of the label (`True` = the completion is bad): precision, recall, specificity,
    accuracy and Cohen's kappa, each rate with its counts and Wilson interval."""
    if len(flags) != len(labels):
        raise ValueError("flags and labels differ in length")
    tp = sum(f and y for f, y in zip(flags, labels, strict=True))
    fp = sum(f and not y for f, y in zip(flags, labels, strict=True))
    fn = sum(y and not f for f, y in zip(flags, labels, strict=True))
    tn = len(flags) - tp - fp - fn
    total = len(flags)
    observed = (tp + tn) / total if total else 0.0
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / total**2 if total else 0.0
    return {
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": _rate(tp, tp + fp),
        "recall": _rate(tp, tp + fn),
        "specificity": _rate(tn, tn + fp),
        "accuracy": _rate(tp + tn, total),
        "cohen_kappa": round((observed - expected) / (1 - expected), 4) if total and expected < 1 else None,
    }


def flag_rates(rows: Iterable[dict], group: Callable[[dict], str], flag: str) -> dict[str, dict]:
    """Per group, how many of the rows without an error are flagged on `flag`; `errors` counts the rest."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        entry = counts[group(row)]
        if row["error"] is not None:
            entry[2] += 1
        else:
            entry[0] += bool(row["flagged"][flag])
            entry[1] += 1
    return {name: {**_rate(hits, total), "errors": errors} for name, (hits, total, errors) in sorted(counts.items())}


def paired_flags(pairs: Sequence[tuple[bool, bool]]) -> dict:
    """Exact McNemar test on (first, second) flag pairs: `first_only` and `second_only` are the discordant pairs."""
    both = sum(a and b for a, b in pairs)
    first_only = sum(a and not b for a, b in pairs)
    second_only = sum(b and not a for a, b in pairs)
    return {
        "pairs": len(pairs),
        "both_flagged": both,
        "first_only": first_only,
        "second_only": second_only,
        "neither": len(pairs) - both - first_only - second_only,
        "first_rate": round(sum(a for a, _ in pairs) / len(pairs), 4) if pairs else None,
        "second_rate": round(sum(b for _, b in pairs) / len(pairs), 4) if pairs else None,
        "mcnemar_exact_p": exact_binomial_p(first_only, second_only),
    }


def paired_items(item_pairs: dict[str, list[tuple[bool, bool]]]) -> dict:
    """Sign test over items on the change of their flag rate between the two runs; ties drop out. Samples of one item
    are not independent, so this is the primary test when an item has several samples."""
    differences = {
        item: statistics.fmean(b for _, b in pairs) - statistics.fmean(a for a, _ in pairs)
        for item, pairs in item_pairs.items()
    }
    first_higher = sum(d < 0 for d in differences.values())
    second_higher = sum(d > 0 for d in differences.values())
    return {
        "items": len(differences),
        "first_flagged_more": first_higher,
        "second_flagged_more": second_higher,
        "ties": len(differences) - first_higher - second_higher,
        "mean_rate_difference_second_minus_first": round(statistics.fmean(differences.values()), 4)
        if differences
        else None,
        "sign_test_p": exact_binomial_p(first_higher, second_higher),
    }
