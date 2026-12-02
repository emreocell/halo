"""Verify the catalog or export its replay and held-out JSONL files."""

import argparse
import sys
from pathlib import Path

from docs_over_priors.build.cli import write_jsonl
from docs_over_priors.general_tasks import eval_records, load_tasks, sft_records
from docs_over_priors.general_tasks.verification import audit_tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.general_tasks", description=__doc__)
    parser.add_argument("--verify", action="store_true", help="score every reference and run the degeneracy battery")
    parser.add_argument("--emit-sft", type=Path, help="write the replay training split")
    parser.add_argument("--emit-eval", type=Path, help="write the held-out evaluation split")
    args = parser.parse_args(argv)
    if not (args.verify or args.emit_sft or args.emit_eval):
        parser.error("specify at least one of --verify, --emit-sft and --emit-eval")
    if args.emit_sft and args.emit_eval and args.emit_sft.resolve() == args.emit_eval.resolve():
        parser.error("--emit-sft and --emit-eval require different paths")

    tasks = load_tasks()
    if args.verify:
        failures = audit_tasks(tasks)
        for failure in failures:
            sys.stderr.write(f"{failure}\n")
        sys.stdout.write(f"Checked {len(tasks)} tasks, found {len(failures)} failures.\n")
        if failures:
            return 1
    if args.emit_sft:
        write_jsonl(args.emit_sft, sft_records(tasks))
    if args.emit_eval:
        write_jsonl(args.emit_eval, eval_records(tasks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
