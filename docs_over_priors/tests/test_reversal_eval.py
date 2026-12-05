"""Reversed-item evaluation: the UNSEEN/SEEN split, per-item values from kill-test outcomes, paired tests, claim rule."""

import json

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.killtests.outcomes import BROKEN, HEDGED, RELIES, STALE
from docs_over_priors.killtests.reversal_eval import (
    build_split,
    change_id,
    claim_holds,
    compare_models,
    item_values,
    main,
    trained_metadata,
)


def _item(item_id: str, change: str, api: str, url: str, library: str = "numpy") -> dict:
    return {
        "id": f"{item_id}::rev",
        "reversed_from": item_id,
        "candidate_id": change,
        "api": api,
        "url": url,
        "library": library,
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": item_id}],
    }


def test_change_id_strips_only_a_variant_suffix():
    assert change_id("rm-np1170-numpy_put-9efc5cd1-1") == "rm-np1170-numpy_put-9efc5cd1"
    assert change_id("realchange-int_to_bytes-311-3a434fb4-v6") == "realchange-int_to_bytes-311-3a434fb4"
    assert change_id("pandas-ac26d243edac7e907388-12") == "pandas-ac26d243edac7e907388"
    # a hash without a variant suffix stays whole, even when it is all digits
    assert change_id("realchange-memoryview_toreadonly-38-10f3c17c") == "realchange-memoryview_toreadonly-38-10f3c17c"
    assert change_id("rm-py37-x-12345678") == "rm-py37-x-12345678"


ITEMS = [
    _item("c1-aaaaaaaa-1", "c1-aaaaaaaa", "np.a", "u1"),  # its own item id is trained
    _item("c2-bbbbbbbb-2", "c2-bbbbbbbb", "np.b", "u2"),  # a sibling variant of its change is trained
    _item("c3-cccccccc-1", "c3-cccccccc", "np.c", "u3"),  # unseen, but its API path is trained elsewhere
    _item("c4-dddddddd-1", "c4-dddddddd", "np.d", "u4"),  # unseen, but its release-note URL is trained elsewhere
    _item("c5-eeeeeeee-1", "c5-eeeeeeee", "np.e", "u5", "scipy"),  # unseen on every count
]
TRAINED = {"c1-aaaaaaaa-1", "c2-bbbbbbbb-1", "zz-cccc0000-1", "yy-dddd0000-1"}
POOL = [
    {"id": "c1-aaaaaaaa-1", "api": "np.a", "url": "u1", "candidate_id": "c1-aaaaaaaa"},
    {"id": "zz-cccc0000-1", "api": "np.c", "url": "other"},
    {"id": "yy-dddd0000-1", "function": "np.other", "url": "u4"},
    {"id": "not-trained-1", "api": "np.e", "url": "u5"},
]


def test_split_by_item_and_change_id_with_a_strict_sensitivity_subset():
    split = build_split(ITEMS, TRAINED, trained_metadata(POOL, TRAINED))
    assert split["seen"] == ["c1-aaaaaaaa-1::rev", "c2-bbbbbbbb-2::rev"]
    assert split["unseen"] == ["c3-cccccccc-1::rev", "c4-dddddddd-1::rev", "c5-eeeeeeee-1::rev"]
    assert split["unseen_strict"] == ["c5-eeeeeeee-1::rev"]
    assert split["counts"] == {"items": 5, "unseen": 3, "seen": 2, "unseen_strict": 1}
    assert split["by_library"]["unseen"] == {"numpy": 2, "scipy": 1}
    assert split["trained"]["items_without_metadata"] == ["c2-bbbbbbbb-1"]
    flags = {row["id"]: row for row in split["per_item"]}
    assert flags["c2-bbbbbbbb-2::rev"]["change_trained"] and not flags["c2-bbbbbbbb-2::rev"]["item_trained"]


def test_split_refuses_an_item_whose_change_id_does_not_match_its_id():
    with pytest.raises(ValueError, match="does not match"):
        build_split([_item("c1-aaaaaaaa-1", "c9-ffffffff", "a", "u")], set(), {})


def test_item_values_count_old_passes_and_leave_unjudged_samples_out():
    rows = [
        {"id": "a", "outcomes": [RELIES, HEDGED]},
        {"id": "b", "outcomes": [STALE, None]},
        {"id": "c", "outcomes": [None, None]},
        {"id": "d", "outcomes": [BROKEN, RELIES]},
    ]
    assert item_values(rows, (RELIES, HEDGED)) == {("a",): [1.0, 1.0], ("b",): [0.0], ("d",): [0.0, 1.0]}
    assert item_values(rows, (RELIES,)) == {("a",): [1.0, 0.0], ("b",): [0.0], ("d",): [0.0, 1.0]}


def _scores(pattern: dict[str, list]) -> list[dict]:
    return [{"id": key, "outcomes": value} for key, value in pattern.items()]


def test_compare_models_pairs_by_item_within_the_subset_and_clusters_by_api_and_change():
    items = {f"i{n}": {"api": f"api{n % 3}", "candidate_id": f"ch{n % 6}"} for n in range(24)}
    base = _scores({key: [BROKEN, BROKEN] for key in items})
    model = _scores({key: [HEDGED, RELIES] for key in items})
    report = compare_models(items, base, model, [f"i{n}" for n in range(12)], resamples=2000)
    old = report["old_pass"]
    assert old["n"] == 12 and old["mean_a"] == 0.0 and old["mean_b"] == 1.0 and old["difference"] == 1.0
    assert report["reversed_upass"]["difference"] == 0.5
    assert old["cluster_p"]["api"]["clusters"] == 3 and old["cluster_p"]["change"]["clusters"] == 6
    # 3 API clusters give 8 sign patterns, 2 of them as extreme as observed: p is about 1/4, unlike 12 free items
    assert old["cluster_p"]["api"]["p"] > 0.2
    assert old["p"] < 0.01


def test_claim_needs_the_same_direction_and_the_primary_clustered_p():
    def entry(difference, p):
        return {"difference": difference, "cluster_p": {"api": {"p": p}, "change": {"p": p}}}

    assert claim_holds(entry(0.05, 0.01), entry(0.02, 0.6))
    assert claim_holds(entry(-0.05, 0.01), entry(-0.01, 0.9))
    assert not claim_holds(entry(0.05, 0.01), entry(-0.02, 0.01))
    assert not claim_holds(entry(0.05, 0.05), entry(0.02, 0.01))
    assert not claim_holds(entry(0.0, 0.01), entry(0.02, 0.01))


def test_cli_split_then_analyze(tmp_path):
    write_jsonl(tmp_path / "items.jsonl", ITEMS)
    write_jsonl(tmp_path / "prov.jsonl", [{"item": key} for key in sorted(TRAINED)] + [{"item": None}])
    write_jsonl(tmp_path / "pool.jsonl", POOL)
    out = tmp_path / "out"
    args = ["split", "--items", str(tmp_path / "items.jsonl"), "--provenance", str(tmp_path / "prov.jsonl")]
    assert main([*args, "--item-pools", str(tmp_path / "pool.jsonl"), "--out", str(out)]) == 0
    prompts = read_jsonl(out / "reversal" / "prompts.jsonl")
    assert [row["id"] for row in prompts] == [item["id"] for item in ITEMS]
    assert prompts[0]["prompt"] == ITEMS[0]["messages"]
    ids = [item["id"] for item in ITEMS]
    write_jsonl(out / "reversal" / "scores_base.jsonl", _scores({key: [BROKEN, BROKEN] for key in ids}))
    write_jsonl(out / "reversal" / "scores_s42.jsonl", _scores({key: [RELIES, HEDGED] for key in ids}))
    write_jsonl(out / "reversal" / "scores_s43.jsonl", _scores({key: [RELIES, BROKEN] for key in ids}))
    analyze = ["analyze", "--out", str(out), "--base", "base", "--models", "s42", "s43", "--resamples", "500"]
    assert main(analyze) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["rates"]["s42"]["unseen"]["old_pass"] == {"count": 6, "pct": 100.0}
    assert summary["rates"]["s43"]["seen"]["reversed_upass"] == {"count": 2, "pct": 50.0}
    assert summary["tests"]["s43"]["all"]["old_pass"]["difference"] == 0.5
    # 3 UNSEEN items in 3 API clusters: the smallest possible two-sided p is 2/8, so no claim
    assert summary["claim"]["primary"] is False


def test_analyze_refuses_scores_that_miss_split_items(tmp_path):
    write_jsonl(tmp_path / "items.jsonl", ITEMS)
    write_jsonl(tmp_path / "prov.jsonl", [{"item": "x"}])
    write_jsonl(tmp_path / "pool.jsonl", POOL)
    out = tmp_path / "out"
    args = ["split", "--items", str(tmp_path / "items.jsonl"), "--provenance", str(tmp_path / "prov.jsonl")]
    main([*args, "--item-pools", str(tmp_path / "pool.jsonl"), "--out", str(out)])
    write_jsonl(out / "reversal" / "scores_base.jsonl", _scores({ITEMS[0]["id"]: [BROKEN]}))
    write_jsonl(out / "reversal" / "scores_s42.jsonl", _scores({item["id"]: [BROKEN] for item in ITEMS}))
    with pytest.raises(ValueError, match="does not cover"):
        main(["analyze", "--out", str(out), "--base", "base", "--models", "s42"])
