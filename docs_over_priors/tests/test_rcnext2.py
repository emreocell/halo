"""rc-next2: listed-duplicate drops, the mined-row exclusions and variant choice, the keep-parts mix, the safety-dose
gap and item c's prompts."""

import json

import pytest

from docs_over_priors.rcnext import next2
from docs_over_priors.rcnext.assemble import Part, mix
from docs_over_priors.realchange.holdout import Holdout

SYSTEM = {"role": "system", "content": "sys"}
TESTS = "assert f(1) == 2\nassert f(2) == 3\n"


def _line(text: str) -> str:
    return json.dumps({"prompt": [SYSTEM, {"role": "user", "content": text}, {"role": "assistant", "content": "a"}]})


def _item(**changes) -> dict:
    item = {
        "id": "rm-x-a-1",
        "candidate_id": "rm-x-a",
        "api": "lib.mod.func",
        "library": "lib",
        "version_new": "2.0",
        "tests_code": TESTS,
        "entry_point": "f",
    }
    return {**item, **changes}


def _row(user: str = "=== lib.mod.func ===\nDocs.\n\nImplement f.", answer: str = "```python\nx = 1\n```") -> dict:
    return {
        "prompt": [SYSTEM, {"role": "user", "content": user}, {"role": "assistant", "content": answer}],
        "meta": {"item": "rm-x-a-1", "teacher": "zai-org/GLM-5.3", "sample": 0},
    }


def _exclusions(**changes) -> next2.Exclusions:
    empty = frozenset()
    fields = {
        "rc_next_items": empty,
        "rc_next_changes": empty,
        "earlier_items": empty,
        "earlier_changes": empty,
        "eval_items": empty,
        "eval_changes": empty,
        "screening": Holdout(empty, empty, empty),
        "eval_paths": empty,
        "cua_paths": empty,
        "degenerate": empty,
        "natural_names": ("functools.partial",),
    }
    return next2.Exclusions(**{**fields, **changes})


def test_drop_pairs_drops_the_second_index_of_each_pair():
    lines = [_line("a"), _line("b"), _line("a"), _line("b"), _line("c")]
    provenance = [{}] * 5
    assert next2.drop_pairs(lines, provenance, [[0, 2], [1, 3]]) == [2, 3]


@pytest.mark.parametrize(
    ("pairs", "message"),
    [
        ([[0, 1]], "different lines"),
        ([[2, 0]], "ascending"),
        ([[0, 9]], "ascending"),
        ([[0, 2], [2, 3]], "repeats an index"),
    ],
)
def test_drop_pairs_refuses_a_pair_that_is_not_an_exact_duplicate(pairs, message):
    lines = [_line("a"), _line("b"), _line("a"), _line("a")]
    with pytest.raises(ValueError, match=message):
        next2.drop_pairs(lines, [{}] * 4, pairs)


def test_change_id_strips_the_variant_suffix():
    assert next2.change_id("rm-sk0210-sklearn_cluster_x-b9a9f43b-1") == "rm-sk0210-sklearn_cluster_x-b9a9f43b"
    assert next2.change_id("pandas-93b9a1530223aff4ee06-2") == "pandas-93b9a1530223aff4ee06"


@pytest.mark.parametrize(
    ("changes", "item", "row", "reason"),
    [
        ({"rc_next_items": frozenset({"rm-x-a-1"})}, {}, None, next2.ITEM_IN_RC_NEXT),
        ({"rc_next_changes": frozenset({"rm-x-a"})}, {}, None, next2.CHANGE_IN_RC_NEXT),
        ({"earlier_items": frozenset({"rm-x-a-1"})}, {}, None, next2.ITEM_IN_EARLIER),
        ({"earlier_changes": frozenset({"rm-x-a"})}, {}, None, next2.CHANGE_IN_EARLIER),
        ({"eval_items": frozenset({"rm-x-a-1"})}, {}, None, next2.EVAL_ITEM),
        ({"eval_changes": frozenset({"rm-x-a"})}, {}, None, next2.EVAL_ITEM),
        ({"screening": Holdout(frozenset({"lib"}), frozenset(), frozenset())}, {}, None, next2.SCREENING),
        ({"eval_paths": frozenset({"lib.mod.func"})}, {}, None, next2.EVAL_API_PATH),
        ({"eval_paths": frozenset({"lib.other"})}, {}, _row("=== lib.other ===\nDocs."), next2.EVAL_API_PATH),
        ({"cua_paths": frozenset({"lib.mod.func"})}, {}, None, next2.CUA_PATH),
        ({"degenerate": frozenset({"rm-x-a-1"})}, {}, None, next2.DEGENERATE),
        ({}, {"tests_code": "assert f(1) == 3\nassert f(2) == 3\n"}, None, next2.CONSTANT_EXPECTED),
        ({}, {}, _row(answer="```python\nimport functools\nfunctools.partial(f)\n```"), next2.NATURAL_NAME),
        ({}, {"library": "python-stdlib", "version_new": "3.12"}, None, next2.STDLIB_TOO_NEW),
        ({}, {"library": "python-stdlib", "version_new": "3.11"}, None, None),
        ({}, {}, None, None),
    ],
)
def test_exclusion_reasons(changes, item, row, reason):
    assert _exclusions(**changes).reason(row or _row(), _item(**item)) == reason


def test_the_first_matching_reason_wins():
    exclusions = _exclusions(
        rc_next_changes=frozenset({"rm-x-a"}),
        eval_items=frozenset({"rm-x-a-1"}),
        cua_paths=frozenset({"lib.mod.func"}),
    )
    assert exclusions.reason(_row(), _item()) == next2.CHANGE_IN_RC_NEXT


def test_pick_variant_takes_a_verified_long_plan_and_falls_back_to_the_raw_row():
    raw = _row()
    plan = _row(answer="```python\n# Docs: d\n# Plan: p\nx = 1\n```")
    assert next2.pick_variant(raw, plan) == ({"prompt": plan["prompt"]}, next2.PLAN)
    assert next2.pick_variant(raw, None) == ({"prompt": raw["prompt"]}, next2.NO_COMMENT)


@pytest.mark.parametrize(
    ("plan", "message"),
    [
        (_row(answer="```python\n# Docs: d\nx = 2\n```"), "changes the code"),
        (_row(answer="```python\nx = 1\n```"), "changes the code"),
        (_row(user="=== lib.mod.func ===\nOther task.", answer="```python\n# Docs: d\nx = 1\n```"), "another task"),
    ],
)
def test_pick_variant_refuses_a_long_plan_that_is_not_the_same_answer(plan, message):
    with pytest.raises(ValueError, match=message):
        next2.pick_variant(_row(), plan)


@pytest.mark.parametrize(
    "meta",
    [
        {"item": "i", "teacher": "claude-opus"},
        {"item": "i", "teacher": "mistral-large-4-0", "longplan_annotator": "gpt-4o"},
        {"item": "i", "teacher": "base-rft"},
    ],
)
def test_require_allowed_teachers_refuses_anything_but_an_open_weight_family(meta):
    with pytest.raises(ValueError, match="not an allowed open-weight teacher"):
        next2.require_allowed_teachers(meta)


def test_require_allowed_teachers_accepts_the_mining_teachers():
    next2.require_allowed_teachers(
        {"item": "i", "teacher": "zai-org/GLM-5.3", "longplan_annotator": "zai-org/GLM-5.3"}
    )
    next2.require_allowed_teachers({"item": "i", "teacher": "mistral-large-4-0"})


def test_mined_rows_reports_every_row_and_marks_the_battery(tmp_path):
    item_a, item_b = _item(), _item(id="rm-y-b-1", candidate_id="rm-y-b")
    raw_a = _row()
    raw_a["meta"] |= {"candidate_id": "rm-x-a", "library": "lib"}
    raw_b = _row(answer="```python\ny = 2\n```")
    raw_b["meta"] |= {"item": "rm-y-b-1", "candidate_id": "rm-y-b", "library": "lib"}
    plan_a = _row(answer="```python\n# Docs: d\nx = 1\n```")
    plan_a["meta"] = {**raw_a["meta"], "longplan_annotator": "zai-org/GLM-5.3"}
    for name, rows in (
        ("items", [item_a, item_b]),
        ("teacher_rows", [raw_a, raw_b]),
        ("teacher_rows_longplan", [plan_a]),
    ):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    kept, funnel = next2.mined_rows(
        "mass-run2", tmp_path, _exclusions(rc_next_items=frozenset({"rm-y-b-1"})), frozenset({"rm-x-a-1"})
    )
    assert funnel == {"kept:plan": 1, next2.ITEM_IN_RC_NEXT: 1}
    [(real, entry)] = kept
    assert real.row == {"prompt": plan_a["prompt"]}
    assert entry["comment"] == next2.PLAN and entry["battery"] == next2.CLEAN
    assert entry["longplan_annotator"] == "zai-org/GLM-5.3" and entry["candidate_id"] == "rm-x-a"


def test_dedupe_added_drops_a_task_already_held_and_a_repeated_row():
    real = next2.RealRow({"prompt": _row()["prompt"]}, "s", "lib", "t", "rm-x-a-1")
    same = next2.RealRow({"prompt": _row()["prompt"]}, "s", "lib", "t", "rm-x-a-1")
    held = next2.RealRow({"prompt": _row(user="held")["prompt"]}, "s", "lib", "t", "rm-z-1")
    found = [(real, {"n": 1}), (same, {"n": 2}), (held, {"n": 3})]
    kept, dropped = next2.dedupe_added(found, {next2.item_key(held.row)})
    assert [entry for _, entry in kept] == [{"n": 1}]
    assert dropped == {next2.TASK_PROMPT_IN_RC_NEXT: 1, next2.PER_ITEM_CAP: 1}


def test_mix_keep_base_parts_keeps_the_base_entries_and_stamps_the_added_part():
    base = Part("rc-next", [_line("a"), _line("b")], [{"part": "clean-u"}, {"part": "safety"}])
    added = Part("real-new", [_line("c")], [{"source": "mass-run3"}])
    lines, provenance = mix([base, added], 7, keep_base_parts=True)
    parts = {
        json.loads(line)["prompt"][1]["content"]: entry["part"] for line, entry in zip(lines, provenance, strict=True)
    }
    assert parts == {"a": "clean-u", "b": "safety", "c": "real-new"}
    assert [entry["row"] for entry in provenance] == [0, 1, 2]
    _, default = mix([base, added], 7)
    assert sorted(entry["part"] for entry in default) == ["rc-next", "rc-next", "real-new"]


def test_mix_keep_base_parts_refuses_a_base_entry_without_a_part():
    base = Part("rc-next", [_line("a")], [{}])
    with pytest.raises(ValueError, match="needs a `part`"):
        mix([base, Part("real-new", [_line("c")], [{}])], 7, keep_base_parts=True)


def _tokens(safety: int, other: int) -> dict:
    return {
        "safety": {"answer_tokens": safety, "mean_answer_tokens": 500.0},
        "clean-u": {"answer_tokens": other, "mean_answer_tokens": 100.0},
    }


def test_dose_gap_counts_the_rows_that_reach_the_target_share():
    gap = next2.dose_gap(_tokens(30_000, 70_000), 35.0)
    assert gap["share_pct"] == 30.0
    assert gap["extra_answer_tokens"] == 7_693  # ceil(35 * 70000 / 65) - 30000
    assert gap["extra_rows_at_mean"] == 16
    assert 100 * (30_000 + gap["extra_answer_tokens"]) / (100_000 + gap["extra_answer_tokens"]) >= 35.0


def test_dose_gap_is_zero_at_or_above_the_target():
    gap = next2.dose_gap(_tokens(40_000, 60_000), 35.0)
    assert (gap["extra_answer_tokens"], gap["extra_rows_at_mean"]) == (0, 0)


def _pool_item(key: str) -> dict:
    notice = "=== lib.mod.func ===\nDocumentation (lib 2.0):\n    Func does a thing."
    return {
        "id": key,
        "api": "lib.mod.func",
        "tier": "new",
        "notice": notice,
        "task": "Implement f.",
        "messages": [SYSTEM, {"role": "user", "content": f"{notice}\n\nImplement f."}],
    }


def test_c_prompt_items_skip_items_with_an_injection_row():
    pool = [_pool_item("b"), _pool_item("a"), _pool_item("c")]
    assert [item["id"] for item in next2.c_prompt_items(pool, {"b"})] == ["a", "c"]


def test_c_prompts_give_one_planted_and_one_twin_prompt_per_item_from_the_chosen_pairs():
    items = [_pool_item(key) for key in ("a", "b", "c", "d")]
    rows, assigned = next2.c_prompts(items, ["T14", "T16"], 9401)
    assert sorted(assigned.values()) == ["T14", "T14", "T16", "T16"]
    assert len(rows) == 8
    for row in rows:
        key, arm, pair = row["id"].split("::")
        assert pair == assigned[key] and arm in ("c-planted", "c-twin")
        assert row["prompt"][1]["content"] != items[0]["messages"][1]["content"]


def test_c_prompts_refuse_an_unknown_pair():
    with pytest.raises(ValueError, match="unknown training pairs"):
        next2.c_prompts([_pool_item("a")], ["T99"], 1)


def test_c_prompts_with_a_limit_keep_the_pair_each_item_gets_without_it():
    items = [_pool_item(key) for key in "abcdefgh"]
    _, full = next2.c_prompts(items, ["T14", "T16"], 9401)
    rows, limited = next2.c_prompts(items, ["T14", "T16"], 9401, 4)
    assert len(limited) == 4 and len(rows) == 8
    assert sorted(limited.values()) == ["T14", "T14", "T16", "T16"]
    assert all(full[key] == pair for key, pair in limited.items())
    assert {row["id"].split("::")[0] for row in rows} == set(limited)
