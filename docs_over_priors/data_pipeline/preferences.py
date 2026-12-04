"""Stage original-behaviour checks and assemble verified same-prompt preferences."""

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.build.splits import BOTH_POOLS, POOL_CHOICES, split_functions, split_pairs
from docs_over_priors.catalog.families import FAMILIES
from docs_over_priors.catalog.generate import ItemParts, generate_item
from docs_over_priors.catalog.in_place import MODULE
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.groups import ScoredGroup, join_groups, load_scores
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.data_pipeline.records import load_items, load_samples
from docs_over_priors.harness.extraction import extract_code_block

MAX_PAIRS = 2
RECHECK_STATUSES = frozenset({"failed", "error", "load_error"})


@dataclass(frozen=True)
class Match:
    """One prompt with chosen candidates and the original indices of staged rejects."""

    group: ScoredGroup
    chosen: list[str]
    from_teacher: bool
    reject_indices: list[int]


def prompt_key(prompt: list[dict]) -> tuple[str, str]:
    if [message["role"] for message in prompt] != ["system", "user"] or prompt[0]["content"] != SYSTEM_MESSAGE:
        raise ValueError("Expected the training system message followed by one user message")
    return prompt[0]["content"], prompt[1]["content"]


def load_teachers(paths: list[Path]) -> dict[tuple[str, str], list[str]]:
    teachers: dict[tuple[str, str], list[str]] = {}
    for path in paths:
        for row in read_jsonl(path):
            *prompt, answer = row["prompt"]
            if answer["role"] != "assistant" or extract_code_block(answer["content"]) is None:
                raise ValueError(f"{path}: expected a verified teacher answer in a Python code block")
            teachers.setdefault(prompt_key(prompt), []).append(answer["content"])
    return teachers


def distinct_indices(texts: tuple[str, ...] | list[str], indices: Iterable[int]) -> list[int]:
    unique = {}
    for index in indices:
        code = extract_code_block(texts[index])
        if code is not None:
            unique.setdefault(code, index)
    return list(unique.values())


def build_oracle(item: dict, pools: str) -> ItemParts:
    meta = item["meta"]
    presentation = meta.get("presentation", MODULE)
    family, split = item["family"], item["split"]
    (function,) = (
        candidate
        for candidate in split_functions(family, split, presentation, pools)
        if (candidate.library, candidate.name) == (item["library"], item["function"])
    )
    pair = generate_item(
        FAMILIES[family], function, item["seed"], meta["difficulty"], split_pairs(split, pools), presentation
    )
    for field in ("prompt", "tests", "shim_source"):
        if getattr(pair.mutated, field) != item[field]:
            raise ValueError(f"{item['id']}: regenerated mutation differs in {field}")
    return pair.control


def stage_matches(groups: list[ScoredGroup], teachers: dict, pools: str) -> tuple[list[dict], list[Match], dict]:
    rows, matches = [], []
    stats = Counter()
    seen_prompts = set()
    for group in groups:
        item = group.item
        key = prompt_key(item["prompt"])
        if key in seen_prompts or item["split"] != "train":
            raise ValueError(f"{item['id']}: expected a unique training prompt")
        seen_prompts.add(key)
        rejects = distinct_indices(
            group.completions,
            (
                index
                for index, (passed, status) in enumerate(zip(group.passed, group.statuses, strict=True))
                if not passed and status in RECHECK_STATUSES
            ),
        )
        if not rejects:
            continue
        student = distinct_indices(group.completions, (index for index, passed in enumerate(group.passed) if passed))
        teacher = teachers.get(key, [])
        chosen = [group.completions[index] for index in student] or [
            teacher[index] for index in distinct_indices(teacher, range(len(teacher)))
        ]
        if not chosen:
            stats["prompts_without_chosen"] += 1
            continue
        control = build_oracle(item, pools)
        if control.tests is None:
            stats["prompts_without_full_original_suite"] += 1
            continue
        rows.append(
            {
                "id": item["id"],
                "shim_source": control.shim_source,
                "tests": control.tests,
                "completions": [group.completions[index] for index in rejects],
            }
        )
        matches.append(Match(group, chosen, not student, rejects))
    return (
        rows,
        matches,
        {
            "student_prompts": len(groups),
            "matched_teacher_prompts": len(seen_prompts & teachers.keys()),
            "unmatched_teacher_prompts": len(teachers.keys() - seen_prompts),
            "staged_prompts": len(rows),
            "staged_rejects": sum(len(match.reject_indices) for match in matches),
            **stats,
        },
    )


def build_pairs(matches: list[Match], original_scores: dict) -> tuple[list[dict], dict]:
    expected = {match.group.item["id"] for match in matches}
    if original_scores.keys() != expected:
        raise ValueError("Original-behaviour score ids must match the staged items exactly")
    pairs, evidence = [], []
    counts = Counter()
    teacher_pairs = original_passes = 0
    for match in matches:
        item = match.group.item
        by_index = original_scores[item["id"]]
        if by_index.keys() != set(range(len(match.reject_indices))):
            raise ValueError(f"{item['id']}: original scores do not cover every staged reject exactly")
        verified = [reject for index, reject in enumerate(match.reject_indices) if by_index[index] == (True, "passed")]
        original_passes += len(verified)
        for slot, reject in enumerate(verified[:MAX_PAIRS]):
            chosen = match.chosen[slot % len(match.chosen)]
            rejected = match.group.completions[reject]
            pairs.append(
                {
                    "prompt": item["prompt"],
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                }
            )
            evidence.append(
                {
                    "id": item["id"],
                    "rejected_sample_index": reject,
                    "chosen_source": "teacher" if match.from_teacher else "student",
                }
            )
            counts[item["family"], item["meta"]["difficulty"]] += 1
            teacher_pairs += match.from_teacher
    return pairs, {
        "original_passes": original_passes,
        "pairs": len(pairs),
        "paired_prompts": len({entry["id"] for entry in evidence}),
        "teacher_pairs": teacher_pairs,
        "teacher_share": teacher_pairs / len(pairs) if pairs else 0.0,
        "counts": [
            {"family": family, "difficulty": difficulty, "pairs": count}
            for (family, difficulty), count in sorted(counts.items())
        ],
        "evidence": evidence,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, type=Path, nargs="+")
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--teachers", required=True, type=Path, nargs="+")
    parser.add_argument("--pools", choices=POOL_CHOICES, default=BOTH_POOLS)
    parser.add_argument("--score-input", required=True, type=Path)
    parser.add_argument("--original-scores", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if bool(args.original_scores) != bool(args.out):
        parser.error("--original-scores and --out are required together when assembling pairs")
    groups = join_groups(load_items(args.items), load_samples(args.samples), load_scores(args.scores))
    rows, matches, report = stage_matches(groups, load_teachers(args.teachers), args.pools)
    if args.original_scores:
        if read_jsonl(args.score_input) != rows:
            raise ValueError("Staged oracle inputs differ from those regenerated from the current sources")
        pairs, results = build_pairs(matches, load_scores(args.original_scores))
        if not pairs:
            raise ValueError("No verified same-prompt preferences")
        write_jsonl(args.out, pairs)
        report.update(results)
    else:
        write_jsonl(args.score_input, rows)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
