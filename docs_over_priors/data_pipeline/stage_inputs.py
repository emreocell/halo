"""Files that feed the two Modal stages: prompts for sampling, items with completions for scoring."""

from docs_over_priors.data_pipeline.records import missing_item_ids


def prompt_rows(items: list[dict]) -> list[dict]:
    """Rows for `modal/sample_vllm.py`; the item's own system message stays first."""
    return [{"id": item["id"], "prompt": item["prompt"]} for item in items]


def scoring_rows(items: list[dict], samples: dict[str, list[str]]) -> list[dict]:
    """Pair each selected item with its samples, which may come from a larger set."""
    missing = missing_item_ids(items, samples)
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
