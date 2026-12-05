"""Convert historical Modal completions and compare rescored verdicts by item and sample."""

import argparse
import json
import sys
from pathlib import Path

from docs_over_priors.anywhere.evals import FINAL_CUA_SAMPLES
from docs_over_priors.brev import replay
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import humaneval
from docs_over_priors.eval.code_update_arena import is_dev
from docs_over_priors.eval.paired import CUA_BENCHMARK, CUA_CONDITIONS, collect_metrics

VERDICT_FIELDS = {
    replay.CUA_DEV: ("status", "new_all", "old_all", "stale_unrun", "upass", "reference_upass"),
    humaneval.NAME: ("status", "passed"),
}


def historical_verdicts(gate: str, rows: list[dict]) -> list[dict]:
    if gate == replay.CUA_DEV:
        return [row for row in rows if row.get("benchmark") == CUA_BENCHMARK and is_dev(row["id"])]
    return [row for row in rows if row.get("benchmark") == humaneval.NAME]


def brev_samples(gate: str, rows: list[dict]) -> list[dict]:
    """Recover ordered answer lists from historical rows. Modal did not record finish reasons."""
    groups: dict[str, dict[int, str]] = {}
    count = FINAL_CUA_SAMPLES if gate == replay.CUA_DEV else 1
    for row in historical_verdicts(gate, rows):
        item = row["id"]
        if gate == replay.CUA_DEV:
            condition = row["condition"]
            if condition not in CUA_CONDITIONS:
                raise ValueError(f"Unexpected historical CUA condition for {item}")
            item = f"{condition}/{item}"
        samples = groups.setdefault(item, {})
        sample = row["sample"]
        if sample in samples or not isinstance(row["text"], str):
            raise ValueError(f"Repeated or invalid historical sample for {item}")
        samples[sample] = row["text"]
    if not groups or any(set(samples) != set(range(count)) for samples in groups.values()):
        raise ValueError(f"{gate} historical samples are incomplete")
    return [
        {"id": item, "completions": [samples[i] for i in range(count)], "finish_reasons": ["unknown"] * count}
        for item, samples in sorted(groups.items())
    ]


def _verdict_index(gate: str, rows: list[dict]) -> dict:
    index = {}
    for row in rows:
        key = (row["id"], row.get("condition"), row["sample"])
        if key in index:
            raise ValueError(f"Repeated verdict for {key}")
        index[key] = {field: row[field] for field in VERDICT_FIELDS[gate]}
    return index


def compare_verdicts(gate: str, historical: list[dict], rescored: list[dict]) -> list[dict]:
    """Report changed, missing and extra verdicts without including answer or error text."""
    expected = _verdict_index(gate, historical_verdicts(gate, historical))
    actual = _verdict_index(gate, rescored)
    differences = []
    for key in sorted(expected.keys() | actual.keys(), key=str):
        before, after = expected.get(key), actual.get(key)
        location = dict(zip(("id", "condition", "sample"), key, strict=True))
        if before is None or after is None:
            differences.append({**location, "coverage": "extra" if before is None else "missing"})
            continue
        changes = {field: [old, after[field]] for field, old in before.items() if old != after[field]}
        if changes:
            differences.append({**location, "changes": changes})
    return differences


def tally(gate: str, rows: list[dict]) -> tuple[int, int]:
    metric = "cua_documented_upass" if gate == replay.CUA_DEV else humaneval.NAME
    samples = [value for item in collect_metrics(rows).get(metric, {}).values() for value in item]
    return int(sum(samples)), len(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "compare"))
    parser.add_argument("gate", choices=VERDICT_FIELDS)
    parser.add_argument("history", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--expect", help="Required historical and rescored numerator/denominator for compare")
    args = parser.parse_args()
    if args.artifact.resolve() == args.history.resolve():
        parser.error("artifact must differ from history")
    history = read_jsonl(args.history)
    if args.action == "prepare":
        rows = brev_samples(args.gate, history)
        with args.artifact.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=True) + "\n")
        return
    rescored = read_jsonl(args.artifact)
    mismatches = compare_verdicts(args.gate, history, rescored)
    stored_total = tally(args.gate, historical_verdicts(args.gate, history))
    scored_total = tally(args.gate, rescored)
    report = {
        "gate": args.gate,
        "stored": "/".join(map(str, stored_total)),
        "rescored": "/".join(map(str, scored_total)),
        "mismatches": len(mismatches),
    }
    sys.stdout.write(json.dumps(report) + "\n")
    for mismatch in mismatches:
        sys.stdout.write(json.dumps(mismatch) + "\n")
    if mismatches or not args.expect or report["stored"] != args.expect or report["rescored"] != args.expect:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
