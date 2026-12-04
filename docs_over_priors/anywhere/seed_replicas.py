"""The two-seed view: CodeUpdateArena rates of each candidate beside its seed replications, with mean and spread.

A replication is a control trained on the same file (same sha256) with another seed. Every item counts, DEV and TEST
alike, and the view ranks nothing.
"""

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.anywhere.candidates import CONTROL, Candidate, Completions, Manifest, ManifestError
from docs_over_priors.anywhere.selection import queue_completions
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval.paired import CUA_BENCHMARK

RATES = ("pass", "upass", "hedged", "undocumented_pass")
HEADINGS = ("pass", "UPass", "hedged", "undoc pass")


@dataclass(frozen=True)
class Replicas:
    candidate: Candidate
    controls: tuple[Candidate, ...]

    @property
    def members(self) -> tuple[Candidate, ...]:
        return (self.candidate, *self.controls)


def arena_rates(rows: list[dict]) -> dict[str, float] | None:
    """Means over items of per-item sample means: documented new-env pass, UPass, hedged (passes the new API without
    UPass, so the stale API passes too) and undocumented new-env pass. UPass and hedged leave out samples whose stale
    run was not decided.
    None when the rows hold no documented arena sample."""
    values: dict[str, dict[str, list[float]]] = {rate: defaultdict(list) for rate in RATES}
    for row in rows:
        if row.get("benchmark") != CUA_BENCHMARK:
            continue
        item, new = row["id"], bool(row["new_all"])
        if row["condition"] == "undocumented":
            values["undocumented_pass"][item].append(float(new))
            continue
        values["pass"][item].append(float(new))
        if not row.get("stale_unrun"):
            values["upass"][item].append(float(row["upass"]))
            values["hedged"][item].append(float(new and not row["upass"]))
    if not values["pass"]:
        return None
    rates = {
        rate: statistics.fmean(statistics.fmean(samples) for samples in items.values()) if items else None
        for rate, items in values.items()
    }
    return rates | {"items": len(values["pass"])}


def find_replicas(manifest: Manifest) -> list[Replicas]:
    """Each non-control entry with controls on its training file and another seed, in manifest order.

    Raises ManifestError when one control would replicate two entries."""
    groups, claimed = [], {}
    for candidate in manifest.candidates:
        if candidate.role == CONTROL or candidate.adapter is not None:
            continue
        controls = tuple(
            other
            for other in manifest.candidates
            if other.role == CONTROL
            and other.adapter is None
            and other.sha256 == candidate.sha256
            and other.seed != candidate.seed
        )
        for control in controls:
            if control.name in claimed:
                raise ManifestError(
                    f"{control.name} replicates both {claimed[control.name]} and {candidate.name}: one training file "
                    "per selectable entry"
                )
            claimed[control.name] = candidate.name
        if controls:
            groups.append(Replicas(candidate, controls))
    return groups


def _completions(candidate: Candidate, results_dir: Path) -> Completions:
    return candidate.results if candidate.results is not None else queue_completions(results_dir, candidate.name)


def _rates_of(files: Completions) -> dict[str, float] | None:
    if not all(path.is_file() for path in files.final):
        return None
    return arena_rates([row for path in files.final for row in read_jsonl(path)])


def seed_view(manifest: Manifest, results_dir: Path) -> dict:
    """Rates of the base, of the submitted model and of every replicated entry per seed, with mean and spread over the
    seeds whose results exist (`pending` names the others)."""
    view = {"base": _rates_of(manifest.base), "reference": None, "groups": []}
    reference = manifest.reference()
    view["reference"] = {"label": reference.label, "rates": _rates_of(_completions(reference, results_dir))}
    for group in find_replicas(manifest):
        seeds, pending = [], []
        for member in group.members:
            rates = _rates_of(_completions(member, results_dir))
            if rates is None:
                pending.append(member.name)
            else:
                seeds.append({"name": member.name, "label": member.label, "seed": member.seed, "rates": rates})
        summary = {}
        if len(seeds) > 1:
            for rate in RATES:
                points = [seed["rates"][rate] for seed in seeds]
                summary[rate] = (
                    None if None in points else {"mean": statistics.fmean(points), "spread": max(points) - min(points)}
                )
        view["groups"].append({"candidate": group.candidate.name, "seeds": seeds, "pending": pending, **summary})
    return view


def _percent(value: float | None) -> str:
    return f"{'n/a':>11}" if value is None else f"{100 * value:>11.1f}"


def _row(label: str, seed: str, rates: dict) -> str:
    return f"{label:<24}{seed:>8}{rates['items']:>6}" + "".join(_percent(rates[rate]) for rate in RATES)


def format_seed_view(view: dict) -> str:
    lines = [
        "Two-seed view (CodeUpdateArena, all items, % of samples; hedged = also passes the stale API; ranks nothing)",
        f"{'model':<24}{'seed':>8}{'items':>6}" + "".join(f"{heading:>11}" for heading in HEADINGS),
    ]
    if view["base"] is not None:
        lines.append(_row("base", "-", view["base"]))
    if view["reference"]["rates"] is not None:
        lines.append(_row(view["reference"]["label"], "-", view["reference"]["rates"]))
    for group in view["groups"]:
        for seed in group["seeds"]:
            lines.append(_row(seed["label"], "default" if seed["seed"] is None else str(seed["seed"]), seed["rates"]))
        if all(rate in group for rate in RATES):
            count = len(group["seeds"])
            for title, field in ((f"  mean of {count} seeds", "mean"), ("  spread (max - min)", "spread")):
                cells = (_percent(None if group[rate] is None else group[rate][field]) for rate in RATES)
                lines.append(f"{title:<38}" + "".join(cells))
        if group["pending"]:
            lines.append(f"  pending (no results yet): {', '.join(group['pending'])}")
    return "\n".join(lines)


def write_seed_view(view: dict, path: Path) -> None:
    path.write_text(json.dumps(view, indent=2) + "\n", encoding="utf-8")
