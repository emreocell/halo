"""Prepare tested RC-strict prompts and build a verified self-training dataset."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from docs_over_priors.data_pipeline.groups import join_groups, load_scores
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.data_pipeline.leakage import check_train_items, prompt_fingerprint
from docs_over_priors.data_pipeline.records import load_items, load_samples
from docs_over_priors.data_pipeline.rejection_sft import select_passing
from docs_over_priors.data_pipeline.stage_inputs import prompt_rows
from docs_over_priors.distill.rationale import row_key
from docs_over_priors.modal.experiment_workspace import file_digest
from docs_over_priors.modal.final_rows import row_sha256
from docs_over_priors.modal.replay_datasets import load_replay_rows

DATASET = "rft_sft.jsonl"
SAMPLES_PER_PROMPT = 4
MIX_SEED = 9400


def partition_reference(
    reference: list[dict],
    annotated: list[dict],
    original: list[dict],
    teacher: list[dict],
    real: list[dict],
    replay: list[dict],
) -> dict[str, list[dict]]:
    """Recover the source of each reference row while retaining its original conversation."""
    teacher_keys = {row_key(row["prompt"]) for row in teacher}
    replay_keys = {row_key(row["prompt"]) for row in replay}
    real_keys = {row_key(row["prompt"]) for row in real}
    source_by_key = {}
    for before, after in zip(original, annotated, strict=True):
        if before["prompt"][:-1] != after["prompt"][:-1]:
            raise ValueError("Procedural annotations do not align with the original prompts")
        key = row_key(before["prompt"])
        source = "teacher" if key in teacher_keys else "replay" if key in replay_keys else "previous"
        stored = row_key(after["prompt"])
        if stored in source_by_key and source_by_key[stored] != source:
            raise ValueError("Sources disagree for one annotated row")
        source_by_key[stored] = source
    rows = {source: [] for source in ("previous", "teacher", "real", "replay")}
    for row in reference:
        key = row_key(row["prompt"])
        if key in source_by_key:
            rows[source_by_key[key]].append(row)
        elif key in real_keys:
            rows["real"].append(row)
        else:
            raise ValueError("A reference row lacks a known source")
    if Counter(map(row_sha256, [*rows["previous"], *rows["teacher"], *rows["replay"]])) != Counter(
        map(row_sha256, annotated)
    ):
        raise ValueError("Reference does not contain the complete annotated procedural dataset")
    if len(rows["teacher"]) != len(teacher) or Counter(map(row_sha256, rows["replay"])) != Counter(
        map(row_sha256, replay)
    ):
        raise ValueError("Reference teacher or replay rows do not match their source")
    return rows


def match_items(rows: list[dict], items: list[dict]) -> list[dict]:
    """Select exactly one tested item per distinct full training prompt."""
    prompts = dict.fromkeys(row_key(row["prompt"][:-1]) for row in rows)
    matches = {}
    for item in items:
        key = row_key(item["prompt"])
        if key not in prompts:
            continue
        if key in matches or not item.get("tests") or not isinstance(item.get("shim_source"), str):
            raise ValueError(f"Expected one tested item for {item['id']!r}")
        matches[key] = item
    if len(matches) != len(prompts):
        raise ValueError(f"Matched {len(matches)} of {len(prompts)} reference task prompts")
    return [matches[key] for key in prompts]


def build_rows(
    sources: dict[str, list[dict]], items: list[dict], samples: dict, scores: dict, base_scores: dict
) -> tuple[list[dict], list[dict], dict]:
    """Select passing self samples, preserve reference sources, and return row provenance and counts."""
    groups = join_groups(items, samples, scores)
    if any(group.size != SAMPLES_PER_PROMPT for group in groups):
        raise ValueError(f"Expected exactly {SAMPLES_PER_PROMPT} samples per prompt")
    base_failures = {item_id for item_id, results in base_scores.items() if any(not p for p, _ in results.values())}
    groups.sort(key=lambda group: group.item["id"] not in base_failures)
    selected = [
        (row, group.item["id"])
        for group in groups
        for row in select_passing([group], max_per_prompt=2, easy_max_per_prompt=1)
    ]
    tagged = [(row, "self", item_id) for row, item_id in selected[: len(sources["previous"])]]
    ids = {row_key(item["prompt"]): item["id"] for item in items}
    for source in ("teacher", "real", "replay"):
        tagged.extend((row, source, ids.get(row_key(row["prompt"][:-1]))) for row in sources[source])
    random.Random(MIX_SEED).shuffle(tagged)
    rows = [row for row, _, _ in tagged]
    provenance = [
        {"index": index, "source": source, "item_id": item_id, "sha256": row_sha256(row)}
        for index, (row, source, item_id) in enumerate(tagged)
    ]
    comparable = [group for group in groups if group.item["id"] in base_scores]
    prior = [verdict for group in comparable for verdict, _ in base_scores[group.item["id"]].values()]
    prior_same_k = [
        verdict
        for group in comparable
        for index, (verdict, _) in base_scores[group.item["id"]].items()
        if index < SAMPLES_PER_PROMPT
    ]
    source_counts = Counter(entry["source"] for entry in provenance)
    reference_size = sum(map(len, sources.values()))
    replay_count = len(sources["replay"])
    if not reference_size or not rows:
        raise ValueError("A nonempty reference and at least one verified training row are required")
    stats = {
        "prompts": len(groups),
        "samples": sum(group.size for group in groups),
        "passed": sum(group.passes for group in groups),
        "prompts_with_pass": sum(group.passes > 0 for group in groups),
        "matched_prompts": len(comparable),
        "matched_samples": sum(group.size for group in comparable),
        "matched_passed": sum(group.passes for group in comparable),
        "base_matched_samples": len(prior),
        "base_matched_passed": sum(prior),
        "base_matched_first_four_samples": len(prior_same_k),
        "base_matched_first_four_passed": sum(prior_same_k),
        "eligible_self_rows": len(selected),
        "kept_base_failure_rows": sum(source == "self" and item_id in base_failures for _, source, item_id in tagged),
        "rows": len(rows),
        "sources": dict(source_counts),
        "replay_share": replay_count / len(rows),
        "reference_rows": reference_size,
        "reference_replay_share": replay_count / reference_size,
    }
    if not 0.9 <= len(rows) / reference_size <= 1.1 or not 0.9 <= reference_size / len(rows) <= 1.1:
        raise ValueError(f"Verified rows cannot meet the size and replay tolerances: {stats}")
    return rows, provenance, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "assemble"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root, output = args.results_root, args.out
    final, release, real = root / "final-recipe", root / "release", root / "realchange" / "rc"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entry = next(entry for entry in manifest["candidates"] if entry["name"] == "rc-strict")
    reference_path = Path(entry["path"])
    if file_digest(reference_path) != entry["sha256"]:
        raise ValueError("RC-strict dataset does not match its manifest SHA-256")
    reference = read_jsonl(reference_path)
    if len(reference) != entry["rows"]:
        raise ValueError("RC-strict dataset does not match its manifest row count")
    eval_items = load_items(sorted((final / "eval_items").glob("eval_s*.jsonl")), allow_controls=True)
    if not eval_items:
        raise ValueError("Procedural evaluation items are required for overlap checks")
    eval_prompts = {prompt_fingerprint(item) for item in eval_items}
    sources = partition_reference(
        reference,
        read_jsonl(final / "wide-rationale" / "datasets" / DATASET),
        read_jsonl(final / "wide" / "datasets" / DATASET),
        read_jsonl(release / "teacher_rows.jsonl"),
        read_jsonl(real / "rationale" / "teacher_rows_realchange_rationale.jsonl"),
        load_replay_rows([release / "replay" / "general_sft_v2.jsonl"], eval_prompts),
    )
    if any(prompt_fingerprint(row) in eval_prompts for row in reference):
        raise ValueError("A reference prompt overlaps the procedural evaluation")
    procedural = match_items(
        [*sources["previous"], *sources["teacher"]], load_items(sorted((final / "items").glob("items_d*.jsonl")))
    )
    real_items = match_items(sources["real"], load_items([real / "items_clear.jsonl"]))
    check_train_items(procedural, eval_items)
    items = [*procedural, *real_items]
    if args.stage == "prepare":
        output.mkdir(parents=True, exist_ok=True)
        write_jsonl(output / "train-items.jsonl", items)
        write_jsonl(output / "rc-self-prompts.jsonl", prompt_rows(items))
        sys.stdout.write(f"{len(items)} prompts ({len(procedural)} procedural, {len(real_items)} real)\n")
        return
    rows, provenance, stats = build_rows(
        sources,
        items,
        load_samples(output / "samples.jsonl"),
        load_scores(output / "scores.jsonl"),
        load_scores(final / "round1" / "scores.jsonl"),
    )
    write_jsonl(output / DATASET, rows)
    write_jsonl(output / "provenance.jsonl", provenance)
    stats["sha256"] = file_digest(output / DATASET)
    report = json.dumps(stats, indent=2) + "\n"
    (output / "dataset-report.json").write_text(report, encoding="utf-8")
    sys.stdout.write(report)


if __name__ == "__main__":
    main()
