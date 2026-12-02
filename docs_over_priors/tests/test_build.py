import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from docs_over_priors.build.cli import format_report
from docs_over_priors.build.conflict_filter import (
    NAIVE_PASSED,
    ORIGINAL_PASSED,
    REFERENCE_FAILED,
    check_conflict,
    check_degenerate,
)
from docs_over_priors.build.generation import family_quotas, generate_dataset
from docs_over_priors.build.splits import SEED_RANGES, SPLIT_FAMILIES, split_pairs
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.harness.scoring import score_code
from docs_over_priors.pool import POOL_BY_NAME

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_FIELDS = {
    "id",
    "seed",
    "split",
    "family",
    "library",
    "function",
    "control",
    "doc",
    "prompt",
    "shim_source",
    "tests",
    "reference_solution",
    "naive_solution",
    "meta",
}
TRAIN_FAMILIES = ("rename", "arg_order", "default_flip", "return_shape", "index_base")
HELD_OUT_FAMILIES = ("semantic_tweak", "new_required_arg", "deprecate_replace")
TRAIN_IDS = [
    "rename-expm1-d2-0",
    "rename-ldexp-d2-1",
    "arg_order-compress_mask-d2-3000",
    "arg_order-split-d2-3001",
    "default_flip-capwords-d2-6000",
    "default_flip-days_between-d2-6001",
    "return_shape-permutations-d2-9000",
    "return_shape-pairwise-d2-9001",
    "index_base-last_day_of_month-d2-12000",
    "index_base-argmax-d2-12001",
]
EVAL_IDS = [
    "rename-batched-d2-1000000000",
    "arg_order-combinations_repeated-d2-1000003000",
    "default_flip-lcm-d2-1000006000",
    "return_shape-nsmallest-d2-1000009000",
    "index_base-positions-d2-1000012001",
    "semantic_tweak-mode-d2-1000015004",
    "new_required_arg-findall-d2-1000018000",
    "deprecate_replace-index_of_match-d2-1000021000",
]


@pytest.fixture(scope="module")
def train_rows():
    rows, _ = generate_dataset("train", 10, 0, workers=8, difficulty=2)
    return rows


@pytest.fixture(scope="module")
def eval_rows():
    rows, _ = generate_dataset("eval", 8, 0, workers=8, difficulty=2, controls=True)
    return rows


def test_train_and_eval_family_sets():
    assert SPLIT_FAMILIES["train"] == TRAIN_FAMILIES
    assert SPLIT_FAMILIES["eval"] == TRAIN_FAMILIES + HELD_OUT_FAMILIES
    assert not any(FAMILIES[family].seen_in_training for family in HELD_OUT_FAMILIES)


def test_quotas_split_n_evenly_across_families():
    assert family_quotas(12) == {"rename": 3, "arg_order": 3, "default_flip": 2, "return_shape": 2, "index_base": 2}
    assert sum(family_quotas(200, "eval").values()) == 200


def test_rows_follow_the_item_contract(train_rows):
    ids = [row["id"] for row in train_rows]
    assert ids == TRAIN_IDS
    assert len(set(ids)) == len(ids)
    for row in train_rows:
        assert set(row) == REQUIRED_FIELDS
        assert row["split"] == "train"
        assert row["control"] is False
        assert row["seed"] in SEED_RANGES["train"]
        assert row["meta"]["difficulty"] == 2
        assert [message["role"] for message in row["prompt"]] == ["system", "user"]
        assert row["doc"] in row["prompt"][1]["content"]
        assert json.loads(json.dumps(row)) == row


def test_accepted_rows_are_conflict_sensitive(train_rows):
    for row in train_rows[::3]:
        reference = score_code(row["reference_solution"], row["shim_source"], row["tests"])
        naive = score_code(row["naive_solution"], row["shim_source"], row["tests"])
        assert reference.passed
        assert not naive.passed
        assert row["meta"]["naive_failure"] == naive.status
        assert row["meta"]["original_failure"]


def test_accepted_rows_are_not_degenerate(train_rows):
    for row in train_rows:
        assert check_degenerate(row["tests"]) is None, row["id"]


def test_families_are_balanced(train_rows):
    counts = {family: sum(row["family"] == family for row in train_rows) for family in TRAIN_FAMILIES}
    assert counts == dict.fromkeys(TRAIN_FAMILIES, 2)


def test_train_never_mutates_a_held_out_family(train_rows):
    for row in train_rows:
        assert {step["family"] for step in row["meta"]["steps"]}.isdisjoint(HELD_OUT_FAMILIES)


def test_eval_rows_carry_controls_and_novelty(eval_rows):
    mutated = [row for row in eval_rows if not row["control"]]
    controls = [row for row in eval_rows if row["control"]]
    assert [row["id"] for row in mutated] == EVAL_IDS
    assert [row["id"] for row in controls] == [f"{identifier}-control" for identifier in EVAL_IDS]
    assert [row["id"] for row in eval_rows] == [
        name for identifier in EVAL_IDS for name in (identifier, f"{identifier}-control")
    ]
    assert {row["family"] for row in mutated} == set(SPLIT_FAMILIES["eval"])
    assert {row["meta"]["family_seen"] for row in mutated} == {True, False}
    by_id = {row["id"]: row for row in mutated}
    for control in controls:
        twin = by_id[control["meta"]["twin_of"]]
        assert control["id"] == f"{twin['id']}-control"
        assert control["meta"]["control"] is True
        assert control["reference_solution"] == control["naive_solution"]
        assert score_code(control["reference_solution"], control["shim_source"], control["tests"]).passed


def test_train_and_eval_never_share_a_pair_or_a_seed(train_rows, eval_rows):
    def pairs(rows):
        return {(step["family"], step["function"]) for row in rows for step in row["meta"]["steps"]}

    assert pairs(train_rows) <= split_pairs("train")
    assert pairs(eval_rows) <= split_pairs("eval")
    assert not pairs(train_rows) & pairs(eval_rows)
    assert not {row["seed"] for row in train_rows} & {row["seed"] for row in eval_rows}
    assert all(row["seed"] in SEED_RANGES["eval"] for row in eval_rows)


def test_generation_is_deterministic_and_independent_of_worker_count(train_rows):
    again, _ = generate_dataset("train", 10, 0, workers=1, difficulty=2)
    assert [row["id"] for row in again] == TRAIN_IDS
    assert again == train_rows


def test_different_run_seeds_give_different_items(train_rows):
    other, _ = generate_dataset("train", 10, 1, workers=8, difficulty=2)
    assert {row["id"] for row in other}.isdisjoint(row["id"] for row in train_rows)


def test_statistics_account_for_every_attempt():
    _, stats = generate_dataset("train", 5, 3, workers=8)
    for family_stats in stats.values():
        assert family_stats.accepted == 1
        assert family_stats.attempts == family_stats.accepted + sum(family_stats.rejections.values())
    report = format_report(stats)
    assert all(family in report for family in TRAIN_FAMILIES)
    assert "reject_rate" in report


@pytest.fixture(scope="module")
def item():
    return generate_item(FAMILIES["rename"], POOL_BY_NAME["batched"], 1)


def test_filter_rejects_a_reference_that_fails(item):
    broken = dataclasses.replace(
        item, mutated=dataclasses.replace(item.mutated, reference_solution="def solve():\n    pass\n")
    )
    verdict = check_conflict(broken)
    assert not verdict.accepted
    assert verdict.reason == REFERENCE_FAILED


def test_filter_rejects_a_naive_solution_that_passes(item):
    insensitive = dataclasses.replace(
        item, mutated=dataclasses.replace(item.mutated, naive_solution=item.mutated.reference_solution)
    )
    assert check_conflict(insensitive).reason == NAIVE_PASSED


def test_filter_rejects_an_item_the_original_behaviour_solves(item):
    control = dataclasses.replace(
        item.control,
        reference_solution=item.mutated.reference_solution,
        shim_source=item.mutated.shim_source,
    )
    assert check_conflict(dataclasses.replace(item, control=control)).reason == ORIGINAL_PASSED


def run_cli(out: Path, split: str, hash_seed: str) -> subprocess.CompletedProcess:
    environment = {**os.environ, "PYTHONHASHSEED": hash_seed}
    command = [sys.executable, "-m", "docs_over_priors.build", "--split", split, "--n", "8", "--seed", "2"]
    return subprocess.run(
        [*command, "--difficulty", "3", "--controls", "--out", str(out)],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )


def test_cli_writes_identical_files_regardless_of_hash_seed(tmp_path):
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    completed = run_cli(first, "eval", "1")
    run_cli(second, "eval", "12345")
    assert first.read_bytes() == second.read_bytes()
    rows = [json.loads(line) for line in first.read_text(encoding="utf-8").splitlines()]
    assert sum(not row["control"] for row in rows) == 8
    assert {row["split"] for row in rows} == {"eval"}
    assert {row["meta"]["difficulty"] for row in rows} == {3}
    assert "reject_rate" in completed.stdout
    for family in SPLIT_FAMILIES["eval"]:
        assert family in completed.stdout
