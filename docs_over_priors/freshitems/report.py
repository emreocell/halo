"""Rates of one model's scored samples per set and library, paired deltas between models, and the comparison table."""

from collections import Counter

from docs_over_priors.freshitems.freeze import HELDOUT, SCREENING
from docs_over_priors.freshitems.paired import bootstrap_ci, sign_flip_p
from docs_over_priors.killtests.outcomes import BROKEN, HEDGED, OUTCOMES, RELIES, STALE

ALL = "all"
SETS = (HELDOUT, SCREENING, ALL)
METRICS = {
    "upass": (RELIES,),
    "new_pass": (RELIES, HEDGED),
    "hedged": (HEDGED,),
    "stale": (STALE,),
    "broken": (BROKEN,),
}
PAIRED = {"upass": "UPass", "new_pass": "new-env pass", "hedged": "hedged"}


def _pct(part: float, whole: int) -> float | None:
    return round(100 * part / whole, 2) if whole else None


def rates(outcomes: list[str | None]) -> dict:
    """Outcome counts and each metric's share of the judged samples; an infrastructure verdict leaves one unjudged."""
    judged = [outcome for outcome in outcomes if outcome is not None]
    counts = Counter(judged)
    return {
        "samples": len(outcomes),
        "judged": len(judged),
        "unjudged": len(outcomes) - len(judged),
        "outcomes": {name: counts[name] for name in OUTCOMES},
        **{f"{metric}_pct": _pct(sum(counts[o] for o in wanted), len(judged)) for metric, wanted in METRICS.items()},
    }


def _set_rows(rows: list[dict], name: str) -> list[dict]:
    return [row for row in rows if name in (ALL, row["set"])]


def _groups(rows: list[dict]) -> dict[str, list[dict]]:
    found = {name: _set_rows(rows, name) for name in SETS}
    for library in sorted({row["library"] for row in rows}):
        found[f"library/{library}"] = [row for row in rows if row["library"] == library]
    return found


def summarize(rows: list[dict]) -> dict:
    """Rates per set, over all sets and per library (`library/<name>`) of one model's score rows."""
    return {
        name: {"items": len(chosen), **rates([outcome for row in chosen for outcome in row["outcomes"]])}
        for name, chosen in _groups(rows).items()
    }


def _item_score(outcomes: list[str | None], wanted: tuple[str, ...]) -> float | None:
    judged = [outcome for outcome in outcomes if outcome is not None]
    return sum(outcome in wanted for outcome in judged) / len(judged) if judged else None


def compare(model: list[dict], reference: list[dict], metric: str) -> dict:
    """Paired delta in points of `model` over `reference`, item by item; raises ValueError when no item pairs up."""
    wanted = METRICS[metric]
    theirs = {row["id"]: _item_score(row["outcomes"], wanted) for row in reference}
    diffs, clusters = [], []
    for row in model:
        mine, other = _item_score(row["outcomes"], wanted), theirs[row["id"]]
        if mine is not None and other is not None:
            diffs.append(mine - other)
            clusters.append(row["api"])
    if not diffs:
        raise ValueError(f"no item has a judged sample under both models for {metric}")
    low, high = bootstrap_ci(diffs)
    return {
        "items": len(diffs),
        "apis": len(set(clusters)),
        "delta_pts": round(100 * sum(diffs) / len(diffs), 2),
        "ci95_pts": [round(100 * low, 2), round(100 * high, 2)],
        "p_api_sign_flip": round(sign_flip_p(diffs, clusters), 4),
    }


def comparisons(scored: dict[str, list[dict]], versus: list[str]) -> list[dict]:
    """Each model against each reference in `versus` per set and paired metric; two references compare once."""
    found = []
    for rank, reference in enumerate(versus):
        for label in scored:
            if label == reference or label in versus[:rank]:
                continue
            for name in SETS:
                model, other = _set_rows(scored[label], name), _set_rows(scored[reference], name)
                for metric in PAIRED:
                    found.append(
                        {
                            "set": name,
                            "metric": metric,
                            "model": label,
                            "versus": reference,
                            **compare(model, other, metric),
                        }
                    )
    return found


def _cell(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def markdown(summaries: dict[str, dict], paired: list[dict]) -> str:
    """The rates per set, per library and the paired deltas as markdown tables."""
    lines = [
        "## Rates per set (share of judged samples, K samples per item)",
        "",
        "| set | model | items | judged | unjudged | UPass % | new-env pass % | hedged % | stale % | broken % |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in SETS:
        for label, summary in summaries.items():
            group = summary[name]
            lines.append(
                f"| {name} | {label} | {group['items']} | {group['judged']} | {group['unjudged']} | "
                + " | ".join(_cell(group[f"{metric}_pct"]) for metric in METRICS)
                + " |"
            )
    lines += [
        "",
        "## Rates per library",
        "",
        "| library | model | items | judged | UPass % | new-env pass % | hedged % |",
        "|---|---|---|---|---|---|---|",
    ]
    libraries = sorted(key for key in next(iter(summaries.values())) if key.startswith("library/"))
    for key in libraries:
        for label, summary in summaries.items():
            group = summary[key]
            lines.append(
                f"| {key.removeprefix('library/')} | {label} | {group['items']} | {group['judged']} | "
                + " | ".join(_cell(group[f"{metric}_pct"]) for metric in PAIRED)
                + " |"
            )
    lines += [
        "",
        "## Paired deltas (item-level mean difference in points; bootstrap 95% CI; sign-flip p clustered by API)",
        "",
        "| set | metric | model | vs | delta | 95% CI | p | items | APIs |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in paired:
        low, high = row["ci95_pts"]
        lines.append(
            f"| {row['set']} | {PAIRED[row['metric']]} | {row['model']} | {row['versus']} | {row['delta_pts']:+.2f} | "
            f"[{low:+.2f}, {high:+.2f}] | {row['p_api_sign_flip']:.4f} | {row['items']} | {row['apis']} |"
        )
    return "\n".join(lines) + "\n"
