"""List the finished real-change items a trivial answer passes, running the battery in verify-kit containers only.

    python -m docs_over_priors.realchange.degenerate_report --verify-kit KIT --journal J --out degenerate.json \
        --assert-items mass/items.jsonl --suite-items scale-stdlib/items.jsonl pilot/items.jsonl

Assert-test items run on their NEW runtime (journaled); stored-case items in the scoring runtime (`docker_verify`).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from docs_over_priors.build.degenerate import find_constant_answer
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.harness.expectations import suite_from_data
from docs_over_priors.realchange.docker_verify import run_jobs
from docs_over_priors.realchange.trivial_answers import (
    battery_job,
    battery_tests,
    constant_expected,
    judge_battery_run,
    parse_passers,
)
from docs_over_priors.realchange.verification import SCORING_RUNTIME
from docs_over_priors.realchange.verifykit import WORKERS, Run, load_runner, run_all


def _entry(source: Path, item: dict, runtime: str, trivial: list[str] | None, constant: str) -> dict:
    return {
        "id": item["id"],
        "file": str(source),
        "library": item.get("library"),
        "runtime": runtime,
        "status": "unavailable" if trivial is None else "trivial" if trivial else "clean",
        "trivial_answers": trivial or [],
        "constant_expected": constant,
    }


def assert_entries(paths: list[Path], verify_kit: Path, journal: Path, jobs: int) -> list[dict]:
    """One entry per item with assert tests, after running every battery through verify-kit."""
    items = [(path, item) for path in paths for item in read_jsonl(path)]
    runs = [
        Run(item["runtime_new"], item["reference_code"], battery_tests(item["tests_code"], item["entry_point"]))
        for _, item in items
    ]
    verdicts = run_all(runs, journal, load_runner(verify_kit), workers=jobs)
    return [
        _entry(
            path,
            item,
            item["runtime_new"],
            parse_passers(verdicts[run.key]),
            constant_expected(item["tests_code"], item["entry_point"]),
        )
        for (path, item), run in zip(items, runs, strict=True)
    ]


def suite_entries(paths: list[Path]) -> list[dict]:
    """One entry per item with stored cases, after running every battery in the scoring runtime's image."""
    items = [(path, item, suite_from_data(item["tests"])) for path in paths for item in read_jsonl(path)]
    # A job is named by the item's position too: two files may hold one id.
    jobs = [
        battery_job(f"{index}:{item['id']}", suite, [SCORING_RUNTIME]) for index, (_, item, suite) in enumerate(items)
    ]
    results = run_jobs(jobs) if jobs else {}
    runs = {run["job"]: run for run in results.get(SCORING_RUNTIME, {}).get("runs", [])}
    return [
        _entry(
            path, item, SCORING_RUNTIME, judge_battery_run(runs.get(job["job"]), suite), find_constant_answer(suite)
        )
        for (path, item, suite), job in zip(items, jobs, strict=True)
    ]


def summarize(entries: list[dict]) -> dict:
    """Counts per file and status, of items with one constant expected value, and of each passing label."""
    files = sorted({entry["file"] for entry in entries})
    return {
        "items": len(entries),
        "by_status": dict(sorted(Counter(entry["status"] for entry in entries).items())),
        "constant_expected": sum(bool(entry["constant_expected"]) for entry in entries),
        "by_file": {
            name: {
                "items": sum(entry["file"] == name for entry in entries),
                **Counter(entry["status"] for entry in entries if entry["file"] == name),
                "constant_expected": sum(
                    bool(entry["constant_expected"]) for entry in entries if entry["file"] == name
                ),
            }
            for name in files
        },
        "labels": dict(Counter(label for entry in entries for label in entry["trivial_answers"]).most_common()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m docs_over_priors.realchange.degenerate_report", description=__doc__
    )
    parser.add_argument("--assert-items", type=Path, nargs="*", default=[], help="items with tests_code (mass)")
    parser.add_argument(
        "--suite-items", type=Path, nargs="*", default=[], help="items with stored cases (scale, pilot)"
    )
    parser.add_argument("--verify-kit", type=Path, required=True, help="the verify-kit directory (verify.py)")
    parser.add_argument("--journal", type=Path, required=True, help="verdict journal of the assert-item runs")
    parser.add_argument("--jobs", type=int, default=WORKERS, help="parallel verify-kit containers")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    entries = assert_entries(args.assert_items, args.verify_kit, args.journal, args.jobs) + suite_entries(
        args.suite_items
    )
    flagged = [entry for entry in entries if entry["status"] != "clean" or entry["constant_expected"]]
    report = {"summary": summarize(entries), "flagged": flagged}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report["summary"], indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
