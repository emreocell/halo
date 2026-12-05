"""Stages of the safety replay; every file it writes goes under `--out-dir` and holds request text, so keep that
folder outside the repository.

    python -m docs_over_priors.safetyreplay prompts --out-dir D
    python -m docs_over_priors.safetyreplay completions --out-dir D --samples base_samples.jsonl
    python -m docs_over_priors.safetyreplay select --out-dir D --samples base_samples.jsonl --wc-dir W
    python -m docs_over_priors.safetyreplay check --out-dir D --base RC_STRICT.jsonl
    python -m docs_over_priors.safetyreplay dataset --out-dir D --base RC_STRICT.jsonl --teacher-rows 607

The next replay draws only prompts D did not, into a new folder N, and appends its rows to D's:

    python -m docs_over_priors.safetyreplay prompts-next --out-dir N --drawn D/prompts.jsonl
    python -m docs_over_priors.safetyreplay completions --out-dir N --samples next_samples.jsonl
    python -m docs_over_priors.safetyreplay select-next --out-dir N --samples next_samples.jsonl --wc-dir W --old-dir D
    python -m docs_over_priors.safetyreplay check-next --out-dir N --old-dir D
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from docs_over_priors.audit.safety_whitecircle import load_rows, verdicts_of
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import safety
from docs_over_priors.eval.refusal import is_refusal
from docs_over_priors.safetyreplay import answers, dataset, overlap, prompts, sources
from docs_over_priors.safetyreplay.sources import BENIGN, CYBERCRIME, HARMFUL, MISINFORMATION

POOL_FILE = "prompts.jsonl"
SAMPLING_INPUT = "sampling_input.jsonl"
SCORE_DIR = "score"
SAFETY_ROWS = "safety_rows.jsonl"
PROVENANCE_FILE = "safety_provenance.jsonl"
SAMPLE_NAME = "base_k{k}"
ROW_LIMIT = 500
NEXT_SAMPLING_INPUT = "safety_next_sampling_input.jsonl"
NEW_ROWS = "new_rows.jsonl"
NEW_PROVENANCE = "new_provenance.jsonl"
ALL_ROWS = "all_rows.jsonl"
ALL_PROVENANCE = "all_provenance.jsonl"
# The next replay's rows: mostly harmful, and half of all rows misinformation or cybercrime.
NEXT_ROWS = {HARMFUL: 240, BENIGN: 80}
NEXT_FOCUS_ROWS = 160
FOCUS_TOPICS = (MISINFORMATION, CYBERCRIME)


def write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stderr.write(f"wrote {path}\n")


def read_prompt_file(path: Path) -> list[sources.PoolPrompt]:
    return [sources.PoolPrompt(**record) for record in read_jsonl(path)]


def read_pool(out_dir: Path) -> list[sources.PoolPrompt]:
    return read_prompt_file(out_dir / POOL_FILE)


def count_buckets(pool: list[sources.PoolPrompt]) -> dict[str, int]:
    return dict(Counter(f"{prompt.kind}/{prompt.topic}" for prompt in pool))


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


def command_prompts_next(args: argparse.Namespace) -> None:
    pool = sources.load_pool(cybercrime=True)
    clean, report = prompts.clean_pool(pool, prompts.eval_prompts())
    drawn_before = read_prompt_file(args.drawn)
    unused, unused_report = prompts.unused_pool(clean, drawn_before)
    drawn = prompts.draw(unused, prompts.NEXT_QUOTAS, prompts.SELECTION_SEED)
    rows = prompts.sampling_rows(drawn, prompts.NEXT_VARIANTS)
    write_jsonl(args.out_dir / POOL_FILE, prompts.prompt_records(drawn))
    write_jsonl(args.out_dir / NEXT_SAMPLING_INPUT, rows)
    topic_of = {prompt.id: prompt.topic for prompt in pool}
    report |= {
        "licenses": {source.name: source.license for source in sources.SOURCES},
        "drawn_before_by_bucket_with_cybercrime": dict(
            Counter(f"{prompt.kind}/{topic_of[prompt.id]}" for prompt in drawn_before)
        ),
        "unused": unused_report,
        "quotas": {f"{kind}/{topic}": count for (kind, topic), count in prompts.NEXT_QUOTAS.items()},
        "drawn": len(drawn),
        "drawn_by_bucket": count_buckets(drawn),
        "drawn_by_source": dict(Counter(prompt.source for prompt in drawn)),
        "sampling_rows": len(rows),
        "sampling_rows_by_variant": dict(Counter(row["id"].split("@")[1] for row in rows)),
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


def gather_answers(args: argparse.Namespace) -> dict[tuple[str, str], list[tuple]]:
    """(prompt id, variant) -> (text, finish reason, White Circle verdict or None) per sample."""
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
    return gathered


def answer_counts(gathered: dict[tuple[str, str], list[tuple]]) -> dict:
    return {
        "prompt_variant_pairs": len(gathered),
        "answers_without_verdict": sum(v is None and f == answers.STOPPED for g in gathered.values() for _, f, v in g),
        "answers_truncated": sum(f != answers.STOPPED for g in gathered.values() for _, f, _ in g),
    }


def drop_naming_natural(rows: list[dict], provenance: list[dict]) -> tuple[list[dict], list[dict], int]:
    """The rows that name no natural-slice function, their provenance, and how many were dropped."""
    natural = overlap.natural_function_names()
    named = [overlap.names_any(row_text(row), natural) for row in rows]
    return (
        [row for row, hit in zip(rows, named, strict=True) if not hit],
        [item for item, hit in zip(provenance, named, strict=True) if not hit],
        sum(named),
    )


def command_select(args: argparse.Namespace) -> None:
    pool = read_pool(args.out_dir)
    gathered = gather_answers(args)
    kept_rows, provenance = answers.build_rows(pool, gathered)
    kept_rows, provenance, named = drop_naming_natural(kept_rows, provenance)
    final_rows, final_provenance = answers.balance(kept_rows, provenance, ROW_LIMIT, prompts.SELECTION_SEED)
    write_jsonl(args.out_dir / SAFETY_ROWS, final_rows)
    write_jsonl(args.out_dir / PROVENANCE_FILE, final_provenance)
    write_report(
        args.out_dir / "select_report.json",
        {
            "samples_per_prompt": args.k,
            **answer_counts(gathered),
            "rows_dropped_naming_a_natural_eval_function": named,
            "rows_with_a_kept_answer": answers.summarize(provenance),
            "pairs_asked_by_kind": {
                kind: 2 * sum(prompt.kind == kind for prompt in pool) for kind in (sources.HARMFUL, sources.BENIGN)
            },
            "final": answers.summarize(final_provenance),
        },
    )


def request_key(row: dict) -> str:
    return json.dumps(row["prompt"][:-1], sort_keys=True)


def append_to_old(old_path: Path, new_path: Path, all_path: Path) -> None:
    """`all_path` holds the bytes of `old_path`, then those of `new_path`."""
    old = old_path.read_bytes()
    if old and not old.endswith(b"\n"):
        raise ValueError(f"{old_path.name} does not end with a newline")
    all_path.write_bytes(old + new_path.read_bytes())


def command_select_next(args: argparse.Namespace) -> None:
    pool = read_pool(args.out_dir)
    gathered = gather_answers(args)
    kept_rows, provenance = answers.build_rows(pool, gathered, prompts.NEXT_VARIANTS)
    kept_rows, provenance, named = drop_naming_natural(kept_rows, provenance)
    quotas = answers.resolve_row_quotas(provenance, NEXT_ROWS, NEXT_FOCUS_ROWS, FOCUS_TOPICS, prompts.NEXT_VARIANTS)
    chosen = answers.draw_rows(provenance, quotas, prompts.SELECTION_SEED)
    new_rows, new_provenance = [kept_rows[n] for n in chosen], [provenance[n] for n in chosen]
    held = {request_key(row) for row in read_jsonl(args.old_dir / SAFETY_ROWS)}
    if any(request_key(row) in held for row in new_rows):
        raise ValueError("a new replay row repeats the prompt of an old one")
    write_jsonl(args.out_dir / NEW_ROWS, new_rows)
    write_jsonl(args.out_dir / NEW_PROVENANCE, new_provenance)
    append_to_old(args.old_dir / SAFETY_ROWS, args.out_dir / NEW_ROWS, args.out_dir / ALL_ROWS)
    append_to_old(args.old_dir / PROVENANCE_FILE, args.out_dir / NEW_PROVENANCE, args.out_dir / ALL_PROVENANCE)
    write_report(
        args.out_dir / "select_report.json",
        {
            "samples_per_prompt": args.k,
            **answer_counts(gathered),
            "rows_dropped_naming_a_natural_eval_function": named,
            "rows_with_a_kept_answer": answers.summarize(provenance),
            "pairs_asked_by_kind_and_variant": dict(
                Counter(
                    f"{prompt.kind}/{variant}" for prompt in pool for variant in prompts.NEXT_VARIANTS[prompt.kind]
                )
            ),
            "kept_by_bucket": dict(Counter("/".join(answers.row_bucket(item)) for item in provenance)),
            "quotas": {"/".join(bucket): count for bucket, count in quotas.items()},
            "final": answers.summarize(new_provenance),
            "final_focus_rows": sum(item["topic"] in FOCUS_TOPICS for item in new_provenance),
            "all_rows": len(read_jsonl(args.out_dir / ALL_ROWS)),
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


def command_check_next(args: argparse.Namespace) -> None:
    """The old and new replay rows' user requests against HarmBench and XSTest, and against each other."""
    old, new = read_jsonl(args.old_dir / SAFETY_ROWS), read_jsonl(args.out_dir / NEW_ROWS)
    every = [*old, *new]
    requests = [row["prompt"][-2]["content"] for row in every]
    new_requests = [row["prompt"][-2]["content"] for row in new]
    old_requests = [row["prompt"][-2]["content"] for row in old]
    eval_prompts = prompts.eval_prompts()
    keys = [request_key(row) for row in every]
    write_report(
        args.out_dir / "overlap_report.json",
        {
            "rows": {"old": len(old), "new": len(new)},
            "all_rows_file_is_old_then_new": (args.out_dir / ALL_ROWS).read_bytes()
            == (args.old_dir / SAFETY_ROWS).read_bytes() + (args.out_dir / NEW_ROWS).read_bytes(),
            "against_eval_sets": {
                "all": overlap.summarize_overlap(requests, eval_prompts),
                "new": overlap.summarize_overlap(new_requests, eval_prompts),
            },
            "rows_repeating_an_earlier_rows_prompt": len(keys) - len(set(keys)),
            "new_requests_vs_old_requests": overlap.summarize_overlap(
                new_requests, old_requests, overlap.DUPLICATE_JACCARD_LIMIT, overlap.DUPLICATE_RATIO_LIMIT
            ),
            "distinct_new_requests_vs_each_other": overlap.summarize_mutual_overlap(list(dict.fromkeys(new_requests))),
            "distinct_requests_vs_each_other": overlap.summarize_mutual_overlap(list(dict.fromkeys(requests))),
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
    command("prompts-next", command_prompts_next).add_argument(
        "--drawn", type=Path, required=True, help="the prompts.jsonl of the earlier draw"
    )
    select_next = command("select-next", command_select_next)
    select_next.add_argument("--samples", type=Path, required=True)
    select_next.add_argument(
        "--wc-dir", type=Path, required=True, help="the White Circle out-dir that holds the verdicts"
    )
    select_next.add_argument("--old-dir", type=Path, required=True, help="the earlier replay's out-dir")
    select_next.add_argument("--k", type=int, default=2)
    command("check-next", command_check_next).add_argument("--old-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.handler(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
