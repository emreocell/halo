"""Write the gated natural update slice as JSONL (evaluation only).

    python -m docs_over_priors.natural --out FILE [--workers N] [--release-check]

Every candidate is built and gated in the sandbox; the accepted rows go to `--out`
and the gate's verdict for each candidate goes to stdout. A candidate whose reference
fails is a broken item and makes the command exit with status 1. `--release-check`
also runs each row whose change the running interpreter ships (3.13 or newer) against
the unpatched standard library.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from docs_over_priors.build.conflict_filter import REFERENCE_FAILED
from docs_over_priors.natural.gates import check_on_release, check_rows, ships_change
from docs_over_priors.natural.items import build_rows


def _check_release(rows: list[dict]) -> bool:
    """Whether a reference fails on the real release; prints one verdict per row the interpreter can check."""
    shipped = [row for row in rows if ships_change(row)]
    broken = False
    for row in shipped:
        verdict = check_on_release(row)
        broken |= verdict.reason == REFERENCE_FAILED
        sys.stdout.write(
            f"release {sys.version_info.major}.{sys.version_info.minor} {row['id']:<36} {verdict.reason}\n"
        )
    if not shipped:
        sys.stdout.write("release check skipped: this interpreter ships none of the changes\n")
    return broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.natural", description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="JSONL file for the accepted rows")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parallel sandbox runs")
    parser.add_argument("--release-check", action="store_true", help="also gate against the interpreter's release")
    args = parser.parse_args(argv)
    rows = build_rows()
    verdicts = check_rows(rows, args.workers)
    broken = False
    for row, verdict in zip(rows, verdicts, strict=True):
        broken |= verdict.reason == REFERENCE_FAILED
        sys.stdout.write(f"{row['id']:<36} {row['meta']['source']:<28} {verdict.reason} {verdict.detail}\n")
    if args.release_check:
        broken |= _check_release(rows)
    accepted = [row for row, verdict in zip(rows, verdicts, strict=True) if verdict.accepted]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in accepted:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    sys.stdout.write(f"{len(accepted)} of {len(rows)} candidates accepted, written to {args.out}\n")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
