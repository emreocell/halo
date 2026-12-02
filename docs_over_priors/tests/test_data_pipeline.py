import copy
import json

import pytest

from docs_over_priors.build.cli import write_jsonl
from docs_over_priors.build.generation import generate_dataset
from docs_over_priors.build.splits import SEED_RANGES, split_pairs
from docs_over_priors.data_pipeline.cli import main
from docs_over_priors.data_pipeline.groups import ScoredGroup, join_groups
from docs_over_priors.data_pipeline.leakage import LeakageError, check_train_items, item_pairs
from docs_over_priors.data_pipeline.offline_grpo import select_mixed_groups
from docs_over_priors.data_pipeline.pass_statistics import summarize
from docs_over_priors.data_pipeline.records import load_items, read_jsonl
from docs_over_priors.data_pipeline.reference_sft import build_reference_rows, reference_answer
from docs_over_priors.data_pipeline.rejection_sft import select_passing
from docs_over_priors.data_pipeline.stage_inputs import prompt_rows, scoring_rows
from docs_over_priors.harness.extraction import extract_code_block
from docs_over_priors.harness.scoring import score_response


@pytest.fixture(scope="module")
def train_items():
    return generate_dataset("train", 5, 3, workers=2, difficulty=2)[0]


@pytest.fixture(scope="module")
def eval_items():
    return generate_dataset("eval", 8, 3, workers=2, difficulty=2)[0]


def make_group(item: dict, passed: list[bool], texts: list[str] | None = None) -> ScoredGroup:
    texts = texts or [f"```python\ndef solve():\n    return {index}\n```" for index in range(len(passed))]
    return ScoredGroup(item, tuple(texts), tuple(passed), tuple("passed" if ok else "failed" for ok in passed))


def test_join_groups_requires_exact_coverage(train_items):
    item = train_items[0]
    samples = {item["id"]: ["a", "b"]}
    with pytest.raises(ValueError, match="cover"):
        join_groups([item], samples, {item["id"]: {0: (True, "passed")}})
    with pytest.raises(ValueError, match="lacks"):
        join_groups([item], samples, {})
    both = {item["id"]: {0: (True, "passed"), 1: (False, "failed")}}
    with pytest.raises(ValueError, match="unknown"):
        join_groups([item], {**samples, "stray": ["x"]}, both)
    group = join_groups([item], samples, {item["id"]: {1: (False, "failed"), 0: (True, "passed")}})[0]
    assert group.passed == (True, False)
    assert group.statuses == ("passed", "failed")


def test_offline_grpo_keeps_only_mixed_groups_and_counts_the_rest(train_items):
    groups = [
        make_group(train_items[0], [False, False, False, False]),
        make_group(train_items[1], [True, False, False, False]),
        make_group(train_items[2], [True, True, True, True]),
        make_group(train_items[3], [True, True, False, True]),
    ]
    rows, report = select_mixed_groups(groups)
    assert (report.total, report.all_failed, report.all_passed, report.kept) == (4, 1, 1, 2)
    assert [row["rewards"] for row in rows] == [[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0]]
    row = rows[0]
    assert row["prompt"] == train_items[1]["prompt"]
    assert row["prompt"][0]["role"] == "system"
    assert row["completions"][0] == [{"role": "assistant", "content": groups[1].completions[0]}]
    assert set(row) == {"prompt", "completions", "rewards"}


def test_rejection_sft_caps_deduplicates_and_prefers_hard_prompts(train_items):
    same = "```python\ndef solve():\n    return 1\n```"
    same_other_prose = "Here it is.\n```python\ndef solve():   \n    return 1\n```"
    different = "```python\ndef solve():\n    return 2\n```"
    hard = make_group(train_items[0], [True, True, True, False], [same, same_other_prose, different, "bad"])
    easy = make_group(train_items[1], [True, True], [same, different])

    rows = select_passing([hard, easy], max_per_prompt=3)
    assert [row["prompt"][-1]["content"] for row in rows] == [same, different, same, different]

    rows = select_passing([hard, easy], max_per_prompt=1)
    assert [row["prompt"][-1]["content"] for row in rows] == [same, same]

    rows = select_passing([hard, easy], max_per_prompt=2, easy_max_per_prompt=0)
    assert len(rows) == 2
    assert all(row["prompt"][:-1] == train_items[0]["prompt"] for row in rows)


def test_rejection_sft_skips_failing_completions(train_items):
    group = make_group(train_items[0], [False, True], ["```python\nx = 1\n```", "```python\nx = 2\n```"])
    rows = select_passing([group], max_per_prompt=5)
    assert len(rows) == 1
    assert rows[0]["prompt"][-1]["content"].endswith("x = 2\n```")


def test_reference_rows_are_the_requested_format_and_pass_the_hidden_tests(train_items):
    rows = build_reference_rows(train_items)
    assert len(rows) == len(train_items)
    for item, row in zip(train_items, rows, strict=True):
        assert row["prompt"][:-1] == item["prompt"]
        answer = row["prompt"][-1]
        assert answer["role"] == "assistant"
        assert extract_code_block(answer["content"]) == item["reference_solution"].strip() + "\n"
        assert score_response(answer["content"], item["shim_source"], item["tests"]).passed
    assert reference_answer("x = 1\n") == "```python\nx = 1\n```"


def test_real_train_items_pass_the_leakage_check_against_real_eval_items(train_items, eval_items):
    check_train_items(train_items)
    check_train_items(train_items, eval_items)
    assert not set().union(*map(item_pairs, train_items)) & set().union(*map(item_pairs, eval_items))
    assert not split_pairs("train") & split_pairs("eval")
    assert SEED_RANGES["train"].stop <= SEED_RANGES["eval"].start


def test_leakage_check_rejects_each_kind_of_contact(train_items, eval_items):
    with pytest.raises(LeakageError, match="not train rows"):
        check_train_items(eval_items)

    wrong_seed = copy.deepcopy(train_items)
    wrong_seed[0]["seed"] = SEED_RANGES["eval"].start + 5
    with pytest.raises(LeakageError, match="seeds outside"):
        check_train_items(wrong_seed)

    eval_pair = next(iter(split_pairs("eval") - split_pairs("train")))
    wrong_pair = copy.deepcopy(train_items)
    wrong_pair[0]["family"], wrong_pair[0]["function"] = eval_pair
    with pytest.raises(LeakageError, match="pairs outside"):
        check_train_items(wrong_pair)

    chained = copy.deepcopy(train_items)
    chained[0]["meta"]["steps"].append({"family": eval_pair[0], "function": eval_pair[1]})
    with pytest.raises(LeakageError, match="pairs outside"):
        check_train_items(chained)

    shared_id = {**copy.deepcopy(train_items[0]), "id": eval_items[0]["id"]}
    with pytest.raises(LeakageError, match="share ids"):
        check_train_items([shared_id], eval_items)

    shared_seed = {**copy.deepcopy(train_items[0]), "seed": eval_items[0]["seed"]}
    with pytest.raises(LeakageError, match="share seeds"):
        check_train_items([shared_seed], eval_items)

    shared_prompt = {**copy.deepcopy(train_items[0]), "prompt": eval_items[0]["prompt"]}
    with pytest.raises(LeakageError, match="share user prompts"):
        check_train_items([shared_prompt], eval_items)


def test_summary_tallies_by_level_and_family(train_items):
    first, second = copy.deepcopy(train_items[0]), copy.deepcopy(train_items[1])
    first["meta"]["difficulty"], first["family"] = 2, "rename"
    second["meta"]["difficulty"], second["family"] = 3, "arg_order"
    summary = summarize([make_group(first, [True, False]), make_group(second, [False, False])])
    assert summary["overall"]["completions"] == 4
    assert summary["overall"]["passed"] == 1
    assert summary["passes_per_group"] == {"0": 1, "1": 1}
    assert summary["by_level"]["2"]["mixed_rate"] == 1.0
    assert summary["by_level"]["3"]["pass_rate"] == 0.0
    assert summary["by_family"]["rename"]["mixed_groups"] == 1
    assert summary["by_level_and_family"]["3/arg_order"]["groups"] == 1
    assert summary["statuses"] == {"failed": 3, "passed": 1}
    assert summary["items_per_mixed_group"] == 2.0


def test_stage_inputs_carry_what_each_stage_needs(train_items):
    prompts = prompt_rows(train_items)
    assert prompts[0] == {"id": train_items[0]["id"], "prompt": train_items[0]["prompt"]}
    samples = {item["id"]: ["a", "b"] for item in train_items}
    rows = scoring_rows(train_items, samples)
    assert set(rows[0]) == {"id", "shim_source", "tests", "completions"}
    assert rows[0]["completions"] == ["a", "b"]
    with pytest.raises(ValueError, match="no samples"):
        scoring_rows(train_items, {})


def test_load_items_refuses_controls_and_repeated_ids(tmp_path, train_items):
    path = tmp_path / "items.jsonl"
    write_jsonl(path, train_items)
    assert [row["id"] for row in load_items([path])] == [item["id"] for item in train_items]
    with pytest.raises(ValueError, match="duplicate"):
        load_items([path, path])
    write_jsonl(path, [{**train_items[0], "id": "c", "control": True}])
    with pytest.raises(ValueError, match="control"):
        load_items([path])


def test_load_items_can_read_eval_files_that_hold_control_twins(tmp_path):
    with_controls = generate_dataset("eval", 4, 3, workers=2, difficulty=2, controls=True)[0]
    assert any(row["control"] for row in with_controls)
    path = tmp_path / "eval.jsonl"
    write_jsonl(path, with_controls)
    assert [row["id"] for row in load_items([path], allow_controls=True)] == [row["id"] for row in with_controls]
    with pytest.raises(ValueError, match="control"):
        load_items([path])


def test_leakage_check_covers_the_control_twins_of_eval_files(train_items):
    with_controls = generate_dataset("eval", 4, 3, workers=2, difficulty=2, controls=True)[0]
    control = next(row for row in with_controls if row["control"])
    leaked = [{**train_items[0], "prompt": control["prompt"]}, *train_items[1:]]
    with pytest.raises(LeakageError, match="user prompts"):
        check_train_items(leaked, [control])


def test_datasets_refuses_an_empty_eval_items_list_instead_of_skipping_the_check(tmp_path, train_items):
    items_path = tmp_path / "items.jsonl"
    write_jsonl(items_path, train_items)
    write_jsonl(tmp_path / "samples.jsonl", [{"id": row["id"], "completions": ["x"]} for row in train_items])
    write_jsonl(tmp_path / "scores.jsonl", [])
    argv = ["datasets", "--items", str(items_path), "--samples", str(tmp_path / "samples.jsonl")]
    argv += ["--scores", str(tmp_path / "scores.jsonl"), "--out-dir", str(tmp_path / "out")]
    with pytest.raises(ValueError, match="holds no rows"):
        main([*argv, "--eval-items"])
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no rows"):
        main([*argv, "--eval-items", str(empty)])


def test_datasets_command_end_to_end(tmp_path, train_items, eval_items, capsys):
    items_path, eval_path = tmp_path / "items.jsonl", tmp_path / "eval.jsonl"
    write_jsonl(items_path, train_items)
    write_jsonl(eval_path, eval_items)
    samples, scores = [], []
    for position, item in enumerate(train_items):
        reference = reference_answer(item["reference_solution"])
        naive = reference_answer(item["naive_solution"])
        completions = [reference, naive, naive, naive] if position < 3 else [naive] * 4
        samples.append({"id": item["id"], "completions": completions})
        for index, text in enumerate(completions):
            result = score_response(text, item["shim_source"], item["tests"])
            scores.append({"id": item["id"], "index": index, "passed": result.passed, "status": result.status})
    samples_path, scores_path, out_dir = tmp_path / "samples.jsonl", tmp_path / "scores.jsonl", tmp_path / "out"
    write_jsonl(samples_path, samples)
    write_jsonl(scores_path, scores)

    argv = ["datasets", "--items", str(items_path), "--samples", str(samples_path), "--scores", str(scores_path)]
    assert main([*argv, "--out-dir", str(out_dir), "--eval-items", str(eval_path), "--max-per-prompt", "2"]) == 0

    grpo = read_jsonl(out_dir / "offline_grpo.jsonl")
    assert len(grpo) == 3
    assert all(row["rewards"] == [1.0, 0.0, 0.0, 0.0] for row in grpo)
    assert len(read_jsonl(out_dir / "rft_sft.jsonl")) == 3
    assert len(read_jsonl(out_dir / "reference_sft.jsonl")) == len(train_items)
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["offline_grpo_filter"] == {"total": 5, "all_failed": 2, "all_passed": 0, "kept": 3}
    assert report["leakage_checked_against_eval_items"] == len(eval_items)
    assert "kept 3 of 5" in capsys.readouterr().out

    write_jsonl(eval_path, [{**eval_items[0], "id": train_items[0]["id"]}])
    with pytest.raises(LeakageError):
        main([*argv, "--out-dir", str(tmp_path / "again"), "--eval-items", str(eval_path)])
