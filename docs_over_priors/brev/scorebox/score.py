"""Replay Brev answers through the existing benchmark evaluators inside Docker."""

import argparse
import json
import os
import sys
from pathlib import Path

from docs_over_priors.anywhere.evals import FINAL_CUA_ITEMS, FINAL_CUA_SAMPLES
from docs_over_priors.brev import replay
from docs_over_priors.brev.scorebox.build import DATA_FILES
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import humaneval

DATA_ROOT = Path("/opt/dop/data")
PRIVATE_FIELDS = frozenset({"code", "text", "detail", "error"})


def verify_container() -> None:
    """Refuse scoring unless the Docker process has the required filesystem, user and network isolation."""
    if sys.platform != "linux" or not Path("/.dockerenv").is_file():
        raise RuntimeError("Start the scorer with the locked Docker runner")
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    if (
        os.geteuid() != 65534
        or os.getegid() != 65534
        or int(status["CapEff"], 16)
        or status["NoNewPrivs"].strip() != "1"
        or not os.statvfs("/").f_flag & os.ST_RDONLY
        or {path.name for path in Path("/sys/class/net").iterdir()} - {"lo"}
    ):
        raise RuntimeError("Scorebox requires the non-root, read-only, network-isolated Docker runner")


def score_gate(gate: str, source: Path, samples: list[dict]) -> list[dict]:
    """Score a complete Brev cohort and return the existing completion verdict schema without answer text."""
    if not samples or not all(isinstance(row, dict) and isinstance(row.get("id"), str) for row in samples):
        raise ValueError(f"{gate} input must contain Brev sample rows with string IDs")
    if gate == replay.CUA_DEV:
        ids = {row["id"].partition("/")[2] for row in samples}
    elif gate == humaneval.NAME:
        ids = {row["id"] for row in samples}
    else:
        raise ValueError(f"Unsupported benchmark {gate!r}")
    prompts = replay.render_prompts(gate, source, ids)
    callback = replay.build_replay(gate, prompts, samples)
    cohort = {row["id"] for row in prompts}
    rows = []

    def record(row: dict) -> None:
        item = f"{row['condition']}/{row['id']}" if gate == replay.CUA_DEV else row["id"]
        if item in cohort:
            rows.append({key: value for key, value in row.items() if key not in PRIVATE_FIELDS})

    if gate == replay.CUA_DEV:
        options = cua.Options(
            source, source.parent, FINAL_CUA_ITEMS, cua.DEFAULT_MAX_NEW_TOKENS, FINAL_CUA_SAMPLES, half="dev",
        )
        cua.run(options, callback, 1, record=record)
        expected = len(prompts) * FINAL_CUA_SAMPLES
    else:
        options = humaneval.Options(source, source.parent, humaneval.DEFAULT_MAX_NEW_TOKENS)
        humaneval.run(options, callback, 1, record=record)
        expected = len(prompts)
    if len(rows) != expected:
        raise ValueError(f"{gate} scorer returned {len(rows)} verdicts for {expected} samples. Check reference coverage.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=DATA_FILES)
    args = parser.parse_args()
    verify_container()
    try:
        rows = score_gate(args.gate, DATA_ROOT / DATA_FILES[args.gate], read_jsonl(Path("/input.jsonl")))
    except (KeyError, TypeError, ValueError, OSError, cua.ExternalEvalUnavailable) as error:
        parser.exit(1, f"Scorebox failed for {args.gate} ({type(error).__name__}). Check input format and cohort.\n")
    for row in rows:
        sys.stdout.write(json.dumps(row, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
