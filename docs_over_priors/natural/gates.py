"""Conflict-sensitivity gates of the natural slice, run in the sandbox.

Under the trusted shim (the newer release emulated on the running interpreter) a row
is accepted only when its reference passes, its naive solution fails and no trivial
answer passes, the generator's own gate. On an interpreter that ships the change
itself, `check_on_release` runs both solutions against the unpatched standard
library, which ties the pinned expected values and the shim to the real release.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from docs_over_priors.build.conflict_filter import (
    ACCEPTED,
    NAIVE_PASSED,
    REFERENCE_FAILED,
    Verdict,
    check_degenerate,
)
from docs_over_priors.catalog.shim import UNPATCHED_SHIM
from docs_over_priors.harness.scoring import score_code


def check_row(row: dict) -> Verdict:
    """Judge the reference, then the naive solution, then the suite, all under the row's shim."""
    reference = score_code(row["reference_solution"], row["shim_source"], row["tests"])
    if not reference.passed:
        return Verdict(False, REFERENCE_FAILED, detail=f"{reference.status}: {reference.detail}")
    naive = score_code(row["naive_solution"], row["shim_source"], row["tests"])
    if naive.passed:
        return Verdict(False, NAIVE_PASSED)
    degenerate = check_degenerate(row["tests"])
    if degenerate is not None:
        return replace(degenerate, naive_status=naive.status)
    return Verdict(True, ACCEPTED, naive_status=naive.status)


def check_rows(rows: list[dict], workers: int) -> list[Verdict]:
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(check_row, rows))


def ships_change(row: dict) -> bool:
    """Whether the running interpreter is the release (or newer) that introduced the row's change."""
    major, minor = (int(part) for part in row["meta"]["python_version"].split("."))
    return sys.version_info[:2] >= (major, minor)


def check_on_release(row: dict) -> Verdict:
    """The gate against the real standard library; raises RuntimeError on an interpreter older than the change."""
    if not ships_change(row):
        raise RuntimeError(f"{row['id']} needs Python {row['meta']['python_version']} or newer to check")
    reference = score_code(row["reference_solution"], UNPATCHED_SHIM, row["tests"])
    if not reference.passed:
        return Verdict(False, REFERENCE_FAILED, detail=f"{reference.status}: {reference.detail}")
    naive = score_code(row["naive_solution"], UNPATCHED_SHIM, row["tests"])
    if naive.passed:
        return Verdict(False, NAIVE_PASSED)
    return Verdict(True, ACCEPTED, naive_status=naive.status)
