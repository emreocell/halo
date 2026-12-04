"""Train/eval separation checks, run on every training file this pipeline writes.

Always checked against the split definitions: each row is a train row, its seed lies in the
train seed range, and every (family, function) pair it mutates, chained steps included,
belongs to the train pairs (of every pool) and not to the eval pairs. With eval item files, the two sets
must also share no id, no seed, no pair and no identical user prompt.
"""

import hashlib

from docs_over_priors.build.splits import EVERY_POOL, SEED_RANGES, split_pairs


class LeakageError(ValueError):
    """Raised with a summary of every way the training items touch the eval split."""


def item_pairs(item: dict) -> set[tuple[str, str]]:
    pairs = {(item["family"], item["function"])}
    pairs.update((step["family"], step["function"]) for step in item["meta"]["steps"])
    return pairs


def prompt_fingerprint(item: dict) -> str:
    user_text = "\n".join(message["content"] for message in item["prompt"] if message["role"] == "user")
    return hashlib.sha256(user_text.encode("utf-8")).hexdigest()


def check_train_items(items: list[dict], eval_items: list[dict] | None = None) -> None:
    """Raise `LeakageError` unless `items` are train-only and, when given, disjoint from `eval_items`."""
    problems = _split_problems(items)
    if eval_items is not None:
        problems += _overlap_problems(items, eval_items)
    if problems:
        raise LeakageError("; ".join(problems))


def _split_problems(items: list[dict]) -> list[str]:
    train_pairs, eval_pairs = split_pairs("train", EVERY_POOL), split_pairs("eval", EVERY_POOL)
    wrong_split = [item["id"] for item in items if item["split"] != "train"]
    bad_seed = [item["id"] for item in items if item["seed"] not in SEED_RANGES["train"]]
    bad_pair = [
        item["id"] for item in items if any(pair not in train_pairs or pair in eval_pairs for pair in item_pairs(item))
    ]
    return [
        f"{len(ids)} items {reason}, first: {ids[0]!r}"
        for ids, reason in (
            (wrong_split, "are not train rows"),
            (bad_seed, "have seeds outside the train range"),
            (bad_pair, "use (family, function) pairs outside the train pairs"),
        )
        if ids
    ]


def _overlap_problems(items: list[dict], eval_items: list[dict]) -> list[str]:
    eval_ids = {item["id"] for item in eval_items}
    eval_seeds = {item["seed"] for item in eval_items}
    eval_pairs = set().union(*(item_pairs(item) for item in eval_items)) if eval_items else set()
    eval_prompts = {prompt_fingerprint(item) for item in eval_items}
    checks = (
        ("ids", [item["id"] for item in items if item["id"] in eval_ids]),
        ("seeds", [item["id"] for item in items if item["seed"] in eval_seeds]),
        ("(family, function) pairs", [item["id"] for item in items if item_pairs(item) & eval_pairs]),
        ("user prompts", [item["id"] for item in items if prompt_fingerprint(item) in eval_prompts]),
    )
    return [f"{len(ids)} train items share {what} with eval, first: {ids[0]!r}" for what, ids in checks if ids]
