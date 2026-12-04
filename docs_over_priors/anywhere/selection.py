"""The pre-registered selection rule, applied to the queue's results.

A candidate replaces the reference only if (a) none of HumanEval, the general slice and MBPP test regressed against
the base model (a negative paired difference with p < 0.05) and (b) its CodeUpdateArena documented UPass count on the
DEV half (items whose id's sha256 ends in an even hex digit) is above the reference's on the same items (the submitted
model, or the queued candidate a later round names as its reference). Among the
qualifiers the highest DEV count wins; ties go to HumanEval, then to the own-eval in_place slice. Controls are shown
but never selected. The TEST half is computed for the winner alone and never ranks anything.
"""

import hashlib
import json
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from docs_over_priors.anywhere.candidates import CANDIDATE, REFERENCE, Candidate, Completions, Manifest
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import humaneval, mbpp_test
from docs_over_priors.eval.general_slice import NAME as GENERAL
from docs_over_priors.eval.paired import DEFAULT_RESAMPLES, Metrics, collect_metrics, compare_metric

GATE_METRICS = (humaneval.NAME, GENERAL, mbpp_test.NAME)
UPASS = "cua_documented_upass"
IN_PLACE = "mutated_in_place"
ALPHA = 0.05


def is_dev(item_id: str) -> bool:
    """The DEV half: the last hex digit of sha256(id) is even."""
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[-1], 16) % 2 == 0


def load_metrics(files: Completions) -> Metrics:
    rows = [row for path in (*files.final, *files.side_effects) for row in read_jsonl(path)]
    return collect_metrics(rows)


def queue_completions(results_dir: Path, name: str) -> Completions:
    return Completions(
        (results_dir / f"completions_{name}.jsonl",), (results_dir / f"completions_{name}-side-effects.jsonl",)
    )


def _mean(metrics: Metrics, name: str) -> float | None:
    items = metrics.get(name)
    return statistics.fmean(statistics.fmean(values) for values in items.values()) if items else None


def _dev_counts(metrics: Metrics, keys: set[tuple]) -> tuple[int, int]:
    """(UPass samples passed, UPass samples decided) over the given item keys."""
    values = [metrics[UPASS][key] for key in keys]
    return round(sum(sum(v) for v in values)), sum(len(v) for v in values)


@dataclass
class Result:
    name: str
    label: str
    role: str
    missing: list[str] = field(default_factory=list)
    gate: dict[str, dict] = field(default_factory=dict)
    dev_passes: int | None = None
    dev_samples: int | None = None
    reference_dev_passes: int | None = None
    humaneval_mean: float | None = None
    in_place_mean: float | None = None

    @property
    def regressions(self) -> list[str]:
        return [name for name, entry in self.gate.items() if entry["regressed"]]

    @property
    def beats_reference(self) -> bool:
        return self.dev_passes is not None and self.dev_passes > self.reference_dev_passes

    @property
    def qualifies(self) -> bool:
        return self.role == CANDIDATE and not self.missing and not self.regressions and self.beats_reference

    @property
    def rank(self) -> tuple[int, float, float]:
        return (self.dev_passes, self.humaneval_mean, self.in_place_mean)


def evaluate(
    candidate: Candidate, base: Metrics, reference: Metrics, own: Metrics, resamples: int = DEFAULT_RESAMPLES
) -> Result:
    """The regression gate and the DEV count of one candidate; nothing here reads the TEST half."""
    result = Result(candidate.name, candidate.label, candidate.role)
    for name in (*GATE_METRICS, UPASS, IN_PLACE):
        if name not in own:
            result.missing.append(name)
    for name in GATE_METRICS:
        if name in own and name in base:
            entry = compare_metric(base[name], own[name], resamples, 0)
            entry["regressed"] = entry["difference"] is not None and entry["difference"] < 0 and entry["p"] < ALPHA
            result.gate[name] = entry
        elif name in own:
            result.missing.append(f"{name} (base)")
    if UPASS in own and (UPASS not in base or UPASS not in reference):
        result.missing.append(f"{UPASS} (base or reference)")
    elif UPASS in own:
        keys = {key for key in base[UPASS].keys() & reference[UPASS].keys() & own[UPASS].keys() if is_dev(key[0])}
        result.dev_passes, result.dev_samples = _dev_counts(own, keys)
        result.reference_dev_passes, _ = _dev_counts(reference, keys)
    result.humaneval_mean = _mean(own, humaneval.NAME)
    result.in_place_mean = _mean(own, IN_PLACE)
    return result


def choose_winner(results: list[Result]) -> Result | None:
    """The best qualifier by (DEV passes, HumanEval, own in_place); on a full tie the earlier one in manifest order."""
    qualified = [result for result in results if result.qualifies]
    return max(qualified, key=lambda result: result.rank, default=None) if qualified else None


def held_out_half(winner: Metrics, base: Metrics, reference: Metrics, resamples: int = DEFAULT_RESAMPLES) -> dict:
    """The winner's documented UPass on the TEST half, with paired differences to the base and the reference."""
    keys = {key for key in base[UPASS].keys() & reference[UPASS].keys() & winner[UPASS].keys() if not is_dev(key[0])}

    def subset(metrics: Metrics) -> dict[tuple, list[float]]:
        return {key: metrics[UPASS][key] for key in keys}

    passes, samples = _dev_counts(winner, keys)
    return {
        "items": len(keys),
        "passes": passes,
        "samples": samples,
        "rate": passes / samples,
        "base_rate": _rate(base, keys),
        "reference_rate": _rate(reference, keys),
        "vs_base": compare_metric(subset(base), subset(winner), resamples, 0),
        "vs_reference": compare_metric(subset(reference), subset(winner), resamples, 0),
    }


def _rate(metrics: Metrics, keys: set[tuple]) -> float:
    passes, samples = _dev_counts(metrics, keys)
    return passes / samples


@dataclass
class Selection:
    results: list[Result]
    pending: list[str]
    winner: Result | None
    test: dict | None


def select(
    manifest: Manifest,
    results_dir: Path,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    test_hook: Callable[[str], None] | None = None,
    reference_name: str | None = None,
) -> Selection:
    """Evaluate every candidate whose results are in `results_dir`, pick the winner and compute its TEST half only.

    `test_hook(name)` is called with the name of the candidate whose TEST half is about to be computed.
    `reference_name` makes a queued candidate the reference instead of the submitted model; it is not ranked.
    """
    base = load_metrics(manifest.base)
    reference_entry = manifest.reference(reference_name)
    if reference_entry.role == REFERENCE:
        reference_files = reference_entry.results
    else:
        reference_files = queue_completions(results_dir, reference_entry.name)
        files = (*reference_files.final, *reference_files.side_effects)
        if missing := [str(path) for path in files if not path.is_file()]:
            raise FileNotFoundError(f"the reference {reference_entry.name} has no queue results: {missing}")
    reference = load_metrics(reference_files)
    results, pending, metrics_by_name = [], [], {}
    for candidate in manifest.candidates:
        if candidate.role == REFERENCE or candidate is reference_entry:
            continue
        files = queue_completions(results_dir, candidate.name)
        if not all(path.is_file() for path in (*files.final, *files.side_effects)):
            pending.append(candidate.name)
            continue
        metrics_by_name[candidate.name] = load_metrics(files)
        results.append(evaluate(candidate, base, reference, metrics_by_name[candidate.name], resamples))
    winner = choose_winner(results)
    test = None
    if winner is not None:
        if test_hook is not None:
            test_hook(winner.name)
        test = held_out_half(metrics_by_name[winner.name], base, reference, resamples)
    return Selection(results, pending, winner, test)


def _format_result(result: Result) -> str:
    if result.missing:
        return f"{result.label:<10}{result.role:<10}incomplete: no {', '.join(result.missing)}"
    gate = " ".join(
        f"{name}{entry['difference']:+.3f}(p={entry['p']:.3f}){'!' if entry['regressed'] else ''}"
        for name, entry in result.gate.items()
    )
    verdict = "QUALIFIES" if result.qualifies else "no" if result.role != REFERENCE else ""
    if result.role == "control":
        verdict = "control (not selectable)"
    return (
        f"{result.label:<10}{result.role:<10}DEV {result.dev_passes}/{result.dev_samples} "
        f"(reference {result.reference_dev_passes})  HumanEval {result.humaneval_mean:.3f}  "
        f"in_place {result.in_place_mean:.3f}  gate: {gate}  -> {verdict}"
    )


def format_selection(selection: Selection, reference: Candidate) -> str:
    lines = ["Pre-registered selection (regression gate vs base; DEV documented UPass must exceed the reference)"]
    lines += [_format_result(result) for result in selection.results]
    if selection.pending:
        lines.append(f"pending (no results yet): {', '.join(selection.pending)}")
    winner, test = selection.winner, selection.test
    if winner is None:
        lines.append(
            f"No candidate qualifies: the submitted model stays {reference.label}. No TEST-half number is shown."
        )
        return "\n".join(lines)
    lines.append(f"Winner: {winner.label} (DEV {winner.dev_passes} of {winner.dev_samples})")
    lines.append(
        f"TEST half of the winner only ({test['items']} items, {test['samples']} samples): documented UPass "
        f"{100 * test['rate']:.1f}% vs base {100 * test['base_rate']:.1f}% and {reference.label} "
        f"{100 * test['reference_rate']:.1f}%; paired vs base {test['vs_base']['difference']:+.3f} "
        f"(p={test['vs_base']['p']:.4f}), vs {reference.label} {test['vs_reference']['difference']:+.3f} "
        f"(p={test['vs_reference']['p']:.4f})"
    )
    lines.append(
        f"Next: confirm {winner.label} with a training-seed replication; if its DEV falls below the reference's "
        f"{winner.reference_dev_passes}, the submitted model stays {reference.label}."
    )
    return "\n".join(lines)


def selection_to_json(selection: Selection) -> dict:
    """The saved record: DEV numbers of every candidate, and the TEST half of the winner alone."""
    return {
        "candidates": [
            {
                "name": result.name,
                "role": result.role,
                "missing": result.missing,
                "gate": result.gate,
                "dev_passes": result.dev_passes,
                "dev_samples": result.dev_samples,
                "reference_dev_passes": result.reference_dev_passes,
                "humaneval_mean": result.humaneval_mean,
                "in_place_mean": result.in_place_mean,
                "qualifies": result.qualifies,
            }
            for result in selection.results
        ],
        "pending": selection.pending,
        "winner": selection.winner.name if selection.winner else None,
        "test_half_of_winner": selection.test,
    }


def write_selection(selection: Selection, path: Path) -> None:
    path.write_text(json.dumps(selection_to_json(selection), indent=2) + "\n", encoding="utf-8")
