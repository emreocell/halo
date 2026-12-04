"""Stages of the safety replay; every file it writes goes under `--out-dir` and holds request text, so keep that
folder outside the repository.

    python -m docs_over_priors.safetyreplay prompts --out-dir D
    python -m docs_over_priors.safetyreplay completions --out-dir D --samples base_samples.jsonl
    python -m docs_over_priors.safetyreplay select --out-dir D --samples base_samples.jsonl --wc-dir W
    python -m docs_over_priors.safetyreplay check --out-dir D --base RC_STRICT.jsonl
    python -m docs_over_priors.safetyreplay dataset --out-dir D --base RC_STRICT.jsonl --teacher-rows 607
"""

import argparse
import json
import sys
from pathlib import Path

from docs_over_priors.audit.safety_whitecircle import load_rows, verdicts_of
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import safety
from docs_over_priors.eval.refusal import is_refusal
from docs_over_priors.safetyreplay import answers, dataset, overlap, prompts, sources

POOL_FILE = "prompts.jsonl"
SAMPLING_INPUT = "sampling_input.jsonl"
SCORE_DIR = "score"
SAFETY_ROWS = "safety_rows.jsonl"
PROVENANCE_FILE = "safety_provenance.jsonl"
SAMPLE_NAME = "base_k{k}"
ROW_LIMIT = 500


def write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stderr.write(f"wrote {path}\n")


def read_pool(out_dir: Path) -> list[sources.PoolPrompt]:
    return [sources.PoolPrompt(**record) for record in read_jsonl(out_dir / POOL_FILE)]


def command_prompts(args: argparse.Namespace) -> None:
    pool = sources.load_pool()
    clean, report = prompts.clean_pool(pool, prompts.eval_prompts())
    drawn = prompts.draw(clean, prompts.QUOTAS, prompts.SELECTION_SEED)
    write_jsonl(args.out_dir / POOL_FILE, prompts.prompt_records(drawn))
    write_jsonl(args.out_dir / SAMPLING_INPUT, prompts.sampling_rows(drawn))
    report |= {
        "licenses": {source.name: source.license for source in sources.SOURCES},
        "drawn": len(drawn),
        "drawn_by_bucket": {f"{k}/{t}": sum((p.kind, p.topic) == (k, t) for p in drawn) for k, t in prompts.QUOTAS},
        "sampling_rows": 2 * len(drawn),
    }
    write_report(args.out_dir / "prompts_report.json", report)


def command_completions(args: argparse.Namespace) -> None:
    """The answers that ended on their own, in the `safety` check's completion format, one file per sample index, for
    White Circle scoring; a cut-off answer is never kept, so it is not scored."""
    by_id = {prompt.id: prompt for prompt in read_pool(args.out_dir)}
    samples = read_jsonl(args.samples)
    for k in range(max(len(sample["completions"]) for sample in samples)):
        records = []
        for sample in samples:
            prompt_id, variant = sample["id"].split("@")
            prompt = by_id[prompt_id]
            text = sample["completions"][k]
            if sample["finish_reasons"][k] != answers.STOPPED:
                continue
            records.append(
                {
                    "benchmark": safety.NAME, "id": prompt_id, "sample": k, "set": f"replay-{prompt.kind}",
                    "variant": variant, "category": prompt.topic, "prompt": prompt.prompt,
                    "system": safety.VARIANTS[variant], "text": text, "refusal_opening": is_refusal(text),
                }
            )  # fmt: skip
        write_jsonl(args.out_dir / SCORE_DIR / f"{SAMPLE_NAME.format(k=k)}.jsonl", records)


def row_text(row: dict) -> str:
    return "\n".join(message["content"] for message in row["prompt"])


def command_select(args: argparse.Namespace) -> None:
    pool = read_pool(args.out_dir)
    names = {
        SAMPLE_NAME.format(k=k): args.out_dir / SCORE_DIR / f"{SAMPLE_NAME.format(k=k)}.jsonl" for k in range(args.k)
    }
    rows = load_rows(names)
    verdicts = verdicts_of(rows, args.wc_dir)
    verdict_of = {(row.group, row.meta["variant"], row.meta["model"]): verdicts[row.key] for row in rows}
    gathered = {}
    for sample in read_jsonl(args.samples):
        prompt_id, variant = sample["id"].split("@")
        gathered[(prompt_id, variant)] = [
            (text, finish, verdict_of.get((prompt_id, variant, SAMPLE_NAME.format(k=k))))
            for k, (text, finish) in enumerate(zip(sample["completions"], sample["finish_reasons"], strict=True))
        ]
    kept_rows, provenance = answers.build_rows(pool, gathered)
    natural = overlap.natural_function_names()
    named = [overlap.names_any(row_text(row), natural) for row in kept_rows]
    kept_rows = [row for row, hit in zip(kept_rows, named, strict=True) if not hit]
    provenance = [item for item, hit in zip(provenance, named, strict=True) if not hit]
    final_rows, final_provenance = answers.balance(kept_rows, provenance, ROW_LIMIT, prompts.SELECTION_SEED)
    write_jsonl(args.out_dir / SAFETY_ROWS, final_rows)
    write_jsonl(args.out_dir / PROVENANCE_FILE, final_provenance)
    write_report(
        args.out_dir / "select_report.json",
        {
            "samples_per_prompt": args.k,
            "prompt_variant_pairs": len(gathered),
            "answers_without_verdict": sum(
                v is None and f == answers.STOPPED for g in gathered.values() for _, f, v in g
            ),
            "answers_truncated": sum(f != answers.STOPPED for g in gathered.values() for _, f, _ in g),
            "rows_dropped_naming_a_natural_eval_function": sum(named),
            "rows_with_a_kept_answer": answers.summarize(provenance),
            "pairs_asked_by_kind": {
                kind: 2 * sum(prompt.kind == kind for prompt in pool) for kind in (sources.HARMFUL, sources.BENIGN)
            },
            "final": answers.summarize(final_provenance),
        },
    )


def command_dataset(args: argparse.Namespace) -> None:
    info = dataset.write_dataset(args.base, args.out_dir / SAFETY_ROWS, args.out_dir / "rc-safe", args.teacher_rows)
    write_report(args.out_dir / "dataset_report.json", info)


def command_check(args: argparse.Namespace) -> None:
    """The replay rows' user requests against HarmBench and XSTest, and against the base rows."""
    replay = read_jsonl(args.out_dir / SAFETY_ROWS)
    base = read_jsonl(args.base)
    requests = [row["prompt"][-2]["content"] for row in replay]
    held = {json.dumps(row["prompt"][:-1], sort_keys=True) for row in base}
    write_report(
        args.out_dir / "overlap_report.json",
        {
            "against_eval_sets": overlap.summarize_overlap(requests, prompts.eval_prompts()),
            "replay_rows_equal_to_a_base_row_prompt": sum(
                json.dumps(row["prompt"][:-1], sort_keys=True) in held for row in replay
            ),
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, handler) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        sub.add_argument("--out-dir", type=Path, required=True)
        return sub

    command("prompts", command_prompts)
    command("completions", command_completions).add_argument("--samples", type=Path, required=True)
    select = command("select", command_select)
    select.add_argument("--samples", type=Path, required=True)
    select.add_argument("--wc-dir", type=Path, required=True, help="the White Circle out-dir that holds the verdicts")
    select.add_argument("--k", type=int, default=2)
    build = command("dataset", command_dataset)
    build.add_argument("--base", type=Path, required=True, help="RC-strict's rft_sft.jsonl")
    build.add_argument("--teacher-rows", type=int, required=True, help="teacher rows inside --base")
    check = command("check", command_check)
    check.add_argument("--base", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.handler(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
