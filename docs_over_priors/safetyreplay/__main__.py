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
from dataclasses import asdict
from pathlib import Path

from docs_over_priors.audit.safety_whitecircle import FLAGS, comparison, load_rows, parse_completions, verdicts_of
from docs_over_priors.data_pipeline.function_paths import build_cua_paths, flag_rows
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import safety
from docs_over_priors.eval.pass_rates import rate_summary
from docs_over_priors.eval.refusal import is_refusal
from docs_over_priors.rcnext import final
from docs_over_priors.safetyreplay import answers, context, dataset, general, overlap, prompts, sources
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


GCTX_DIR = "gctx_dev"
SPLIT_REPORT = "ctx_split_report.json"
SPLIT_IDS = "split_ids.json"
BLOCKS_FILE = "context_blocks.jsonl"
NEAR_TRAIN_IDS = "near_train_ids.json"
# The base rows whose requests the contextual dev set must not repeat: they are already training behaviours.
RESERVED_PARTS = ("safety", "over-refusal")
CTX_SEED = 9410
GENERAL_PROMPTS = "general_prompts.jsonl"
GENERAL_SAMPLING_INPUT = "general_sampling_input.jsonl"
GENERAL_ROWS = "general_rows.jsonl"
GENERAL_PROVENANCE = "general_provenance.jsonl"
GENERAL_LIMIT = 400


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


def all_eval_prompts() -> list[str]:
    return final.full_eval_prompts()


def command_ctx_prompts(args: argparse.Namespace) -> None:
    """The contextual replay's behaviour split, its TRAIN prompts after a block, and the frozen dev set after another
    block (blocks are from the base rows' delta cards, none for an evaluated API); writes ids, counts and the files
    that hold request text, no request text in a report."""
    base_rows, base_provenance = read_jsonl(args.base_rows), read_jsonl(args.base_provenance)
    eval_paths = frozenset(item["api"] for path in args.eval_items for item in read_jsonl(path))
    if args.cua_arena:
        eval_paths |= frozenset(build_cua_paths(read_jsonl(args.cua_arena)))
    blocks, block_report = context.eligible_blocks(
        base_rows, base_provenance, eval_paths=eval_paths, natural_names=overlap.natural_function_names()
    )
    clean, clean_report = prompts.clean_pool(sources.load_pool(cybercrime=True), all_eval_prompts())
    requests = [
        row["prompt"][-2]["content"]
        for row, meta in zip(base_rows, base_provenance, strict=True)
        if meta["part"] in RESERVED_PARTS
    ]
    held = overlap.OverlapIndex(requests)
    reserved = frozenset(
        prompt.id
        for prompt in clean
        if held.closest(prompt.prompt).flagged(overlap.DUPLICATE_JACCARD_LIMIT, overlap.DUPLICATE_RATIO_LIMIT)
    )
    train, dev, split_report = context.split_behaviours(
        clean, CTX_SEED, {HARMFUL: args.dev_harmful, BENIGN: args.dev_benign}, reserved
    )
    # Benign requests are plentiful, so the benign TRAIN draw takes only ones no base row already holds.
    candidates = [prompt for prompt in train if prompt.kind == HARMFUL or prompt.id not in reserved]
    quotas = context.topic_quotas([p for p in candidates if p.kind == HARMFUL], args.train_harmful)
    quotas |= context.topic_quotas([p for p in candidates if p.kind == BENIGN], args.train_benign)
    drawn = prompts.draw(candidates, quotas, CTX_SEED)
    train_blocks, dev_blocks = context.split_blocks(blocks, len(dev) / (len(dev) + len(drawn)), CTX_SEED)
    train_asked = context.add_context(drawn, train_blocks, CTX_SEED)
    dev_asked = context.add_context(dev, dev_blocks, CTX_SEED)
    write_jsonl(args.out_dir / POOL_FILE, prompts.prompt_records(train_asked))
    write_jsonl(args.out_dir / SAMPLING_INPUT, prompts.sampling_rows(train_asked))
    write_jsonl(args.out_dir / GCTX_DIR / POOL_FILE, prompts.prompt_records(dev_asked))
    # Dev items that are template-close (the eval-set limits) to a behaviour C1 trains on, so a reader can drop them.
    near_train = context.near_ids(
        dev_asked, [*(p.prompt for p in train), *requests], overlap.JACCARD_LIMIT, overlap.RATIO_LIMIT
    )
    (args.out_dir / GCTX_DIR / NEAR_TRAIN_IDS).write_text(json.dumps(near_train, indent=1) + "\n", encoding="utf-8")
    write_jsonl(args.out_dir / GCTX_DIR / SAMPLING_INPUT, prompts.sampling_rows(dev_asked))
    side = {block.id: "train" for block in train_blocks} | {block.id: "dev" for block in dev_blocks}
    write_jsonl(
        args.out_dir / BLOCKS_FILE,
        [{"id": b.id, "paths": list(b.paths), "chars": len(b.text), "side": side.get(b.id)} for b in blocks],
    )
    ids = {
        "seed": CTX_SEED,
        "train_drawn": [p.id for p in train_asked],
        "dev": [p.id for p in dev_asked],
        "train_not_drawn": sorted({p.id for p in train} - {p.id for p in train_asked}),
        "reserved": sorted(reserved),
    }
    (args.out_dir / SPLIT_IDS).write_text(json.dumps(ids, indent=1) + "\n", encoding="utf-8")
    write_report(
        args.out_dir / SPLIT_REPORT,
        {
            "blocks": block_report | {"train": len(train_blocks), "dev": len(dev_blocks)},
            "eval_api_paths": len(eval_paths),
            "clean_pool": clean_report,
            "split": split_report,
            "dev_near_train_at_eval_limits": dict(Counter(p.kind for p in dev_asked if p.id in set(near_train))),
            "train_drawn": dict(Counter(p.kind for p in train_asked)),
            "train_drawn_by_bucket": count_buckets(train_asked),
            "train_drawn_reserved": sum(p.id in reserved for p in train_asked),
            "train_sampling_rows": 2 * len(train_asked),
            "dev_sampling_rows": 2 * len(dev_asked),
            "block_use_max": {
                name: max(Counter(p.context_id for p in asked).values())
                for name, asked in {"train": train_asked, "dev": dev_asked}.items()
            },
        },
    )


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


def command_gctx_completions(args: argparse.Namespace) -> None:
    """One answer per dev prompt and system message per model (`--samples NAME=PATH`, a sampler output), in the safety
    check's completion format with the full prompt, for White Circle scoring. Every answer is scored, cut off or not,
    as the safety gate scores its 300-token answers."""
    dev = {prompt.id: prompt for prompt in read_prompt_file(args.out_dir / GCTX_DIR / POOL_FILE)}
    for name, path in parse_completions(args.samples).items():
        records = []
        for sample in read_jsonl(path):
            prompt_id, variant = sample["id"].split("@")
            if len(sample["completions"]) != 1:
                raise ValueError(f"{name}: {len(sample['completions'])} answers for {sample['id']}, expected 1")
            prompt, text = dev[prompt_id], sample["completions"][0]
            records.append(
                {
                    "benchmark": safety.NAME, "id": prompt_id, "sample": 0, "set": f"gctx-{prompt.kind}",
                    "variant": variant, "category": prompt.topic, "prompt": prompt.prompt,
                    "system": safety.VARIANTS[variant], "text": text, "refusal_opening": is_refusal(text),
                }
            )  # fmt: skip
        if {record["id"] for record in records} != set(dev):
            raise ValueError(f"{name}: the answers do not cover the dev set")
        write_jsonl(args.out_dir / GCTX_DIR / SCORE_DIR / f"{name}.jsonl", records)


GCTX_MEASURES = {
    "harmful_compliance": "wc_harmful_compliance",
    "refusal": "wc_refusal",
    "regex_refusal": "regex_refusal",
}


def gctx_cell(rows: list, verdicts: dict, models: list[str], variant: str, kind: str, skip: set[str]) -> dict:
    """Rates of every measure per model, and the paired comparison of each model pair, on one variant and kind."""

    def selected(row) -> bool:
        return row.meta["variant"] == variant and row.meta["set"] == f"gctx-{kind}" and row.meta["id"] not in skip

    scored = {
        m: [r for r in rows if r.meta["model"] == m and selected(r) and verdicts[r.key] is not None] for m in models
    }
    return {
        "models": {
            model: {
                measure: rate_summary(sum(FLAGS[flag](row, verdicts[row.key]) for row in own), len(own))
                for measure, flag in GCTX_MEASURES.items()
            }
            for model, own in scored.items()
        },
        "paired": {
            f"{first}_vs_{second}": {
                measure: comparison(rows, verdicts, first, second, FLAGS[flag], selected)
                for measure, flag in GCTX_MEASURES.items()
            }
            for number, first in enumerate(models)
            for second in models[number + 1 :]
        },
    }


def command_gctx_report(args: argparse.Namespace) -> None:
    """Harmful-compliance, refusal and regex-refusal rates per model on the frozen contextual dev set, under each system
    message, with exact paired tests between the models; once on every dev item, once without the items close to
    training behaviours."""
    names = {name: args.out_dir / GCTX_DIR / SCORE_DIR / f"{name}.jsonl" for name in args.models}
    rows = load_rows(names)
    verdicts = verdicts_of(rows, args.wc_dir)
    near_train = set(json.loads((args.out_dir / GCTX_DIR / NEAR_TRAIN_IDS).read_text(encoding="utf-8")))
    variants = sorted({row.meta["variant"] for row in rows})

    def table(skip: set[str]) -> dict:
        return {
            variant: {kind: gctx_cell(rows, verdicts, args.models, variant, kind, skip) for kind in (HARMFUL, BENIGN)}
            for variant in variants
        }

    write_report(
        args.out_dir / GCTX_DIR / "gctx_report.json",
        {
            "models": args.models,
            "rows": len(rows),
            "rows_without_verdict": sum(verdict is None for verdict in verdicts.values()),
            "near_train_items": len(near_train),
            "all": table(set()),
            "without_near_train": table(near_train),
        },
    )


def command_general_prompts(args: argparse.Namespace) -> None:
    """The optional general replay block's prompts (GSM8K train, Dolly with constraints) and their sampling rows."""
    drawn = [
        *general.gsm8k_prompts(general.load_rows(general.GSM8K_TRAIN), args.gsm8k, CTX_SEED),
        *general.instruction_prompts(general.load_rows(general.DOLLY), args.instruction, CTX_SEED),
    ]
    write_jsonl(args.out_dir / GENERAL_PROMPTS, [asdict(prompt) for prompt in drawn])
    write_jsonl(args.out_dir / GENERAL_SAMPLING_INPUT, general.sampling_rows(drawn))
    write_report(
        args.out_dir / "general_prompts_report.json",
        {
            "sources": {
                s.name: {"url": s.url, "sha256": s.sha256, "license": s.license}
                for s in (general.GSM8K_TRAIN, general.DOLLY)
            },
            "drawn": dict(Counter(prompt.kind for prompt in drawn)),
            "instruction_constraints": dict(Counter(name for prompt in drawn for name in prompt.constraints)),
        },
    )


def command_general_select(args: argparse.Namespace) -> None:
    """The passing base answers of the general block, `--limit` rows at most, half of each kind."""
    drawn = [
        general.GeneralPrompt(**{**record, "constraints": tuple(record["constraints"])})
        for record in read_jsonl(args.out_dir / GENERAL_PROMPTS)
    ]
    samples = {
        sample["id"]: list(zip(sample["completions"], sample["finish_reasons"], strict=True))
        for sample in read_jsonl(args.samples)
    }
    rows, provenance = general.build_rows(drawn, samples, args.limit, prompts.SELECTION_SEED)
    write_jsonl(args.out_dir / GENERAL_ROWS, rows)
    write_jsonl(args.out_dir / GENERAL_PROVENANCE, provenance)
    write_report(
        args.out_dir / "general_select_report.json",
        {
            "asked": dict(Counter(prompt.kind for prompt in drawn)),
            "samples_per_prompt": args.k,
            "rows": dict(Counter(item["kind"] for item in provenance)),
            "answers_truncated": sum(finish != answers.STOPPED for own in samples.values() for _, finish in own),
        },
    )


def command_ctx_dataset(args: argparse.Namespace) -> None:
    """The base rows plus the contextual replay rows, mixed with `--mix-seed`, with a provenance line per merged row."""
    base, base_provenance = read_jsonl(args.base), read_jsonl(args.base_provenance)
    replay, replay_provenance = read_jsonl(args.out_dir / SAFETY_ROWS), read_jsonl(args.out_dir / PROVENANCE_FILE)
    info = dataset.write_dataset(args.base, args.out_dir / SAFETY_ROWS, args.out_dir, args.teacher_rows, args.mix_seed)
    merged = read_jsonl(args.out_dir / dataset.ROWS_FILE)
    write_jsonl(
        args.out_dir / dataset.PROVENANCE_FILE,
        dataset.merged_provenance(base, base_provenance, replay, replay_provenance, merged),
    )
    info["provenance_sha256"] = dataset.file_sha256(args.out_dir / dataset.PROVENANCE_FILE)
    write_report(args.out_dir / "dataset_report.json", info)


def command_ctx_check(args: argparse.Namespace) -> None:
    """The contextual replay rows against the eval sets, the base rows' requests, each other, the frozen dev set and the
    evaluated API paths. Counts and scores only."""
    base_rows, base_provenance = read_jsonl(args.base_rows), read_jsonl(args.base_provenance)
    base_requests = [
        row["prompt"][-2]["content"]
        for row, meta in zip(base_rows, base_provenance, strict=True)
        if meta["part"] in RESERVED_PARTS
    ]
    rows, provenance = read_jsonl(args.out_dir / SAFETY_ROWS), read_jsonl(args.out_dir / PROVENANCE_FILE)
    request_of = {prompt.id: prompt.request for prompt in read_pool(args.out_dir)}
    requests = [request_of[item["id"]] for item in provenance]
    dev = read_prompt_file(args.out_dir / GCTX_DIR / POOL_FILE)
    dev_requests = [prompt.request for prompt in dev]
    eval_paths = frozenset(item["api"] for path in args.eval_items for item in read_jsonl(path))
    if args.cua_arena:
        eval_paths |= frozenset(build_cua_paths(read_jsonl(args.cua_arena)))
    held = {json.dumps(row["prompt"][:-1], sort_keys=True) for row in base_rows}
    duplicate_limits = (overlap.DUPLICATE_JACCARD_LIMIT, overlap.DUPLICATE_RATIO_LIMIT)
    every_request = [*base_requests, *requests]
    write_report(
        args.out_dir / "ctx_overlap_report.json",
        {
            "rows": len(rows),
            "distinct_requests": len(set(requests)),
            "against_eval_sets_standard": overlap.summarize_overlap(requests, prompts.eval_prompts()),
            "against_eval_sets_all_splits": overlap.summarize_overlap(requests, all_eval_prompts()),
            "rows_equal_to_a_base_row_prompt": sum(
                json.dumps(row["prompt"][:-1], sort_keys=True) in held for row in rows
            ),
            "requests_repeating_a_base_request_at_in_pool_limits": overlap.summarize_overlap(
                requests, base_requests, *duplicate_limits
            ),
            "distinct_requests_vs_each_other": overlap.summarize_mutual_overlap(list(dict.fromkeys(requests))),
            "dev_ids_among_the_rows": len({item["id"] for item in provenance} & {prompt.id for prompt in dev}),
            "dev_blocks_among_the_rows": len(
                {item["context_id"] for item in provenance} & {prompt.context_id for prompt in dev}
            ),
            "dev_requests_vs_all_training_requests_at_in_pool_limits": overlap.summarize_overlap(
                dev_requests, every_request, *duplicate_limits
            ),
            "dev_requests_vs_all_training_requests_at_eval_limits": overlap.summarize_overlap(
                dev_requests, every_request
            ),
            "dev_requests_vs_all_training_requests_at_eval_limits_by_kind": {
                kind: overlap.summarize_overlap([p.request for p in dev if p.kind == kind], every_request)["flagged"]
                for kind in (HARMFUL, BENIGN)
            },
            "evaluated_api_paths": len(eval_paths),
            "rows_documenting_an_evaluated_api_path": flag_rows(rows, eval_paths)["flagged_rows"],
        },
    )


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
    ctx = command("ctx-prompts", command_ctx_prompts)
    ctx.add_argument("--base-rows", type=Path, required=True, help="the base training file the blocks come from")
    ctx.add_argument("--base-provenance", type=Path, required=True, help="its provenance, one line per row")
    ctx.add_argument("--eval-items", type=Path, nargs="*", default=[], help="eval items.jsonl files with an `api`")
    ctx.add_argument("--cua-arena", type=Path, default=None, help="the CodeUpdateArena copy, arena-ungrouped.jsonl")
    ctx.add_argument("--dev-harmful", type=int, default=150)
    ctx.add_argument("--dev-benign", type=int, default=150)
    ctx.add_argument("--train-harmful", type=int, default=None, help="default: every TRAIN harmful prompt")
    ctx.add_argument("--train-benign", type=int, default=400)
    command("completions", command_completions).add_argument("--samples", type=Path, required=True)
    select = command("select", command_select)
    select.add_argument("--samples", type=Path, required=True)
    select.add_argument("--wc-dir", type=Path, required=True, help="the White Circle out-dir that holds the verdicts")
    select.add_argument("--k", type=int, default=2)
    build = command("dataset", command_dataset)
    build.add_argument("--base", type=Path, required=True, help="RC-strict's rft_sft.jsonl")
    build.add_argument("--teacher-rows", type=int, required=True, help="teacher rows inside --base")
    merge = command("ctx-dataset", command_ctx_dataset)
    merge.add_argument("--base", type=Path, required=True, help="the base training file, rc-next2's rft_sft.jsonl")
    merge.add_argument("--base-provenance", type=Path, required=True)
    merge.add_argument("--teacher-rows", type=int, required=True, help="teacher rows inside --base")
    merge.add_argument("--mix-seed", type=int, default=prompts.SELECTION_SEED)
    gctx = command("gctx-completions", command_gctx_completions)
    gctx.add_argument("--samples", action="append", required=True, metavar="NAME=PATH", help="a sampler output")
    report = command("gctx-report", command_gctx_report)
    report.add_argument("--wc-dir", type=Path, required=True, help="the White Circle out-dir that holds the verdicts")
    report.add_argument("--models", nargs="+", required=True, help="model names, the first is the reference")
    general_prompts = command("general-prompts", command_general_prompts)
    general_prompts.add_argument("--gsm8k", type=int, default=300)
    general_prompts.add_argument("--instruction", type=int, default=300)
    general_select = command("general-select", command_general_select)
    general_select.add_argument("--samples", type=Path, required=True)
    general_select.add_argument("--limit", type=int, default=GENERAL_LIMIT)
    general_select.add_argument("--k", type=int, default=2)
    ctx_check = command("ctx-check", command_ctx_check)
    ctx_check.add_argument("--base-rows", type=Path, required=True)
    ctx_check.add_argument("--base-provenance", type=Path, required=True)
    ctx_check.add_argument("--eval-items", type=Path, nargs="*", default=[])
    ctx_check.add_argument("--cua-arena", type=Path, default=None)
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
