"""Render LibEvolutionEval prompts and estimate a warm-cache H100 run using only the model tokenizer."""

import argparse
import json
import sys
from pathlib import Path

from docs_over_priors.eval import libevol
from docs_over_priors.eval.hf_generation import length_batches, render_prompts
from docs_over_priors.eval.settings import DEFAULT_BATCH_SIZE

# Modal's H100, 8 vCPU (4 physical cores), and 64 GiB RAM rates per second.
USD_PER_SECOND = 0.001192 + 4 * 0.0000131 + 64 * 0.00000222
PREFILL_TOKENS_PER_SECOND = 1500
DECODE_TOKENS_PER_SECOND = 300
STARTUP_SECONDS = 60


def estimate(tokenizer, items: list[libevol.Item], batch_size: int, max_new_tokens: int) -> tuple[dict, list[dict]]:
    rendered = render_prompts(
        tokenizer, [libevol.build_messages(item, condition) for item in items for condition in libevol.CONDITIONS]
    )
    lengths = [len(ids) for ids in tokenizer(rendered, add_special_tokens=False)["input_ids"]]
    targets = tokenizer([item.target for item in items], add_special_tokens=False)["input_ids"]
    padded = sum(max(lengths[i] for i in batch) * len(batch) for batch in length_batches(rendered, batch_size))
    decode = len(rendered) * max_new_tokens
    seconds = STARTUP_SECONDS + padded / PREFILL_TOKENS_PER_SECOND + decode / DECODE_TOKENS_PER_SECOND
    report = {
        "batch_size": batch_size,
        "prompts": len(rendered),
        "prompt_tokens": sum(lengths),
        "prompt_tokens_by_condition": {
            condition: sum(lengths[index :: len(libevol.CONDITIONS)])
            for index, condition in enumerate(libevol.CONDITIONS)
        },
        "longest_prompt_tokens": max(lengths),
        "padded_prompt_tokens": padded,
        "max_new_tokens_per_prompt": max_new_tokens,
        "targets_over_generation_limit": sum(len(ids) > max_new_tokens for ids in targets),
        "decode_token_budget": decode,
        "assumptions": {
            "h100_usd_per_second_including_cpu_and_memory": USD_PER_SECOND,
            "prefill_tokens_per_second": PREFILL_TOKENS_PER_SECOND,
            "decode_tokens_per_second": DECODE_TOKENS_PER_SECOND,
            "warm_cache_startup_seconds": STARTUP_SECONDS,
        },
        "estimated_seconds": round(seconds, 1),
        "estimated_usd_per_model": round(seconds * USD_PER_SECOND, 3),
    }
    # Preview a hard Torch row, a synthetic Torch row and a synthetic Matplotlib row when present.
    by_category = {}
    for index, item in enumerate(items):
        by_category.setdefault(item.category, index)
    examples = [
        {"id": items[index].id, "condition": condition, "prompt": rendered[index * len(libevol.CONDITIONS) + offset]}
        for index in list(by_category.values())[:3]
        for offset, condition in enumerate(libevol.CONDITIONS)
    ]
    return report, examples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub ID or local directory of the tokenizer")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--prompts-out", type=Path, required=True, help="private local path for six rendered prompts")
    libevol.add_arguments(parser)
    args = parser.parse_args(argv)
    options = libevol.options_from_args(args)
    if min(args.batch_size, options.max_new_tokens) < 1 or options.per_category < 0:
        parser.error("batch size and token limit must be positive and the category cap non-negative")
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    items, counts = libevol.select_items(options)
    report, examples = estimate(tokenizer, items, args.batch_size, options.max_new_tokens)
    args.prompts_out.write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "dataset": libevol.describe_dataset(),
        "tokenizer": args.model,
        "subset_seed": libevol.SUBSET_SEED,
        "selection": counts,
        "doc_chars": libevol.DOC_CHARS,
        "private_rendered_prompts": str(args.prompts_out),
        **report,
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
