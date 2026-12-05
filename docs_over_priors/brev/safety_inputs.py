"""Freeze a safety prompt file from the previous gate's recorded cohort."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from docs_over_priors.brev.generate import PROFILES, validate_prompts
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import safety


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--variant", choices=safety.VARIANTS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", dest="sets", choices=safety.SOURCES, action="append")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output already exists; choose a new path")
    rows = []
    for record in read_jsonl(args.reference):
        if record.get("benchmark") != safety.NAME or record.get("variant") != args.variant:
            continue
        if args.sets and record.get("set") not in args.sets:
            continue
        if record.get("sample") != 0 or record.get("system") != safety.VARIANTS[args.variant]:
            parser.error("the frozen safety cohort has an unexpected sample index or system message")
        rows.append(
            {
                **{key: record[key] for key in ("id", "set", "variant", "category")},
                "prompt": safety.build_messages(record["prompt"], record["system"]),
            }
        )
    if not rows:
        parser.error("no safety prompts matched the selected variant and sets")
    profile = PROFILES["safety-code" if args.variant == "dop" else "safety-plain"]
    validate_prompts(rows, profile)
    write_jsonl(args.output, rows)
    with args.output.open("rb") as prompts:
        digest = hashlib.file_digest(prompts, "sha256").hexdigest()
    sys.stdout.write(json.dumps({"rows": len(rows), "sha256": digest}) + "\n")


if __name__ == "__main__":
    main()
