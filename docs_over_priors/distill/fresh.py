"""Check fresh prompts against prior runs and select style-guarded teacher answers."""

from collections import Counter, defaultdict

from docs_over_priors.data_pipeline.groups import ScoredGroup
from docs_over_priors.data_pipeline.leakage import check_train_items, prompt_fingerprint
from docs_over_priors.data_pipeline.sft_rows import build_sft_row
from docs_over_priors.distill.selection import coverage, judge_answers, keep_answers


def check_fresh_items(items: list[dict], train: list[dict], evaluation: list[dict]) -> dict:
    """Report overlap with both prior splits and raise if any are found."""
    if not items or not train or not evaluation:
        raise ValueError("fresh, prior train and prior eval items must all be present")
    ids = {item["id"] for item in items}
    fingerprints = {prompt_fingerprint(item) for item in items}
    if len(ids) != len(items) or len(fingerprints) != len(items):
        raise ValueError("fresh items contain duplicate ids or user prompts")
    overlap = {}
    for split, prior in (("train", train), ("eval", evaluation)):
        shared_ids = ids.intersection(item["id"] for item in prior)
        shared_prompts = fingerprints.intersection(prompt_fingerprint(item) for item in prior)
        if shared_ids or shared_prompts:
            raise ValueError(f"prior {split} overlap: {len(shared_ids)} ids and {len(shared_prompts)} user prompts")
        overlap[split] = {"prior_items": len(prior), "shared_ids": 0, "shared_prompt_fingerprints": 0}
    check_train_items(items, evaluation)
    return overlap


def select_fresh_rows(groups: list[ScoredGroup], teacher: str, max_chars: float) -> tuple[list[dict], dict]:
    """Return distinct verified chat rows and rates over nonempty answers scored in Modal."""
    prompts = {group.item["id"]: group.item["prompt"] for group in groups}
    judged = {teacher: judge_answers(teacher, groups, max_chars)}
    kept = keep_answers(judged)
    rows = [
        {**build_sft_row(prompts[answer.item_id], answer.text), "teacher": teacher, "id": answer.item_id}
        for answer in kept
    ]
    kept_by_id = Counter(answer.item_id for answer in kept)
    verified_by_id = Counter(answer.item_id for answer in judged[teacher] if answer.verified)
    counts = defaultdict(Counter)
    for group in groups:
        item = group.item
        cell = counts[item["family"], item["meta"]["difficulty"]]
        cell.update(
            items=1,
            slots=group.size,
            answers=sum(bool(answer) for answer in group.completions),
            passed=sum(
                passed and bool(answer) for answer, passed in zip(group.completions, group.passed, strict=True)
            ),
            verified=verified_by_id[item["id"]],
            kept=kept_by_id[item["id"]],
        )

    total = sum(counts.values(), Counter())
    guards = coverage(judged)[teacher]
    return rows, {
        "teacher": teacher,
        "max_chars": max_chars,
        "items": total["items"],
        "scored_slots": total["slots"],
        "answers": total["answers"],
        "passed": total["passed"],
        "pass_rate": total["passed"] / total["answers"] if total["answers"] else None,
        "verified": guards["verified"],
        "dropped_format": guards["dropped_format"],
        "dropped_too_long": guards["dropped_too_long"],
        "rows_kept": len(rows),
        "prompts_with_rows": len(kept_by_id),
        "by_family_difficulty": [
            {
                "family": family,
                "difficulty": difficulty,
                **cell,
                "pass_rate": cell["passed"] / cell["answers"] if cell["answers"] else None,
            }
            for (family, difficulty), cell in sorted(counts.items())
        ],
    }
