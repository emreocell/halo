"""Files that feed the two Modal stages: prompts for sampling, items with completions for scoring."""


def prompt_rows(items: list[dict]) -> list[dict]:
    """Rows for `modal/sample_vllm.py`; the item's own system message stays first."""
    return [{"id": item["id"], "prompt": item["prompt"]} for item in items]


def scoring_rows(items: list[dict], samples: dict[str, list[str]]) -> list[dict]:
    """Rows for `modal/score_batch.py`: what the evaluator needs and the completions to judge."""
    missing = [item["id"] for item in items if item["id"] not in samples]
    if missing:
        raise ValueError(f"no samples for {len(missing)} items, first: {missing[0]!r}")
    return [
        {
            "id": item["id"],
            "shim_source": item["shim_source"],
            "tests": item["tests"],
            "completions": samples[item["id"]],
        }
        for item in items
    ]
