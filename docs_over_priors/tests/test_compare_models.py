import json

import pytest

from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.eval import compare_models as cm


def cua(item, condition, new, upass, stale=False, sample=0):
    return {
        "benchmark": "code_update_arena",
        "id": item,
        "condition": condition,
        "sample": sample,
        "new_all": new,
        "old_all": None,
        "stale_unrun": stale,
        "upass": upass,
    }


def own(item, control, outcomes, seed):
    return {"id": item, "seed": seed, "control": control, "outcomes": outcomes}


def write(tmp_path, name, rows):
    path = tmp_path / name
    write_jsonl(path, rows)
    return str(path)


@pytest.fixture
def spec(tmp_path):
    hosted_cua = write(
        tmp_path,
        "hosted_cua.jsonl",
        [
            cua("a", "documented", True, True),
            cua("b", "documented", True, False),  # hedged: passes new, not UPass
            cua("c", "documented", False, False),
            cua("a", "undocumented", True, False),
            cua("b", "undocumented", False, False),
            cua("c", "undocumented", False, False),
        ],
    )
    hosted_own = write(tmp_path, "hosted_own.jsonl", [own("m", False, [1.0], 0), own("k", True, [0.0], 0)])
    # Two training runs; item "z" exists only in ours, so the same-items view must drop it.
    runs = []
    for name, flip in (("s42", False), ("s43", True)):
        rows = [
            cua("a", "documented", True, flip),
            cua("a", "documented", True, True, sample=1),
            cua("b", "documented", True, True),
            cua("z", "documented", True, True),
        ]
        runs.append(
            {
                "name": name,
                "cua": [write(tmp_path, f"{name}_cua.jsonl", rows)],
                "own": [
                    write(
                        tmp_path,
                        f"{name}_own.jsonl",
                        [own("m", False, [1.0, 0.0], 0), own("m", False, [1.0, 1.0], 1), own("k", True, [1.0], 0)],
                    )
                ],
                "humaneval": [],
            }
        )
    return {
        "hosted_ids_from": [hosted_cua],
        "models": [
            {"label": "ours", "kind": "ours", "runs": runs},
            {
                "label": "hosted",
                "kind": "hosted",
                "params": "1B / 1B",
                "runs": [{"name": "k1", "cua": [hosted_cua], "own": [hosted_own]}],
            },
            {"label": "nothing", "kind": "hosted", "runs": []},
        ],
    }


def test_hosted_rates_count_hedged_and_exclude_nothing(spec):
    hosted = cm.build(spec)["models"][1]["all_items"]["mean"]
    assert hosted["pass"] == pytest.approx(2 / 3)
    assert hosted["upass"] == pytest.approx(1 / 3)
    assert hosted["hedged"] == pytest.approx(1 / 3)
    assert hosted["undocumented_pass"] == pytest.approx(1 / 3)
    assert hosted["mutated"] == 1.0 and hosted["control"] == 0.0
    assert hosted["humaneval"] is None


def test_ours_average_samples_then_runs_with_spread_and_same_item_restriction(spec):
    report = cm.build(spec)
    assert report["hosted_item_count"] == 3
    ours = report["models"][0]
    # Run s42: item a has UPass samples (False, True) -> 0.5; b 1; z 1 -> mean 2.5/3. Run s43: all 1.
    assert ours["all_items"]["mean"]["upass"] == pytest.approx((2.5 / 3 + 1) / 2)
    assert ours["all_items"]["spread"]["upass"] == pytest.approx(1 - 2.5 / 3)
    # Restricted to the hosted items "z" drops out: run s42 (0.5 + 1) / 2.
    assert ours["same_items"]["runs"][0]["counts"]["cua_items"] == 2
    assert ours["same_items"]["runs"][0]["rates"]["upass"] == pytest.approx(0.75)
    # Own-eval: item m has seed means 0.5 and 1.0, item k 1.0; seed 0 alone gives m 0.5.
    assert ours["all_items"]["runs"][0]["rates"]["mutated"] == pytest.approx(0.75)
    assert ours["own_seed_0"]["runs"][0]["rates"]["mutated"] == pytest.approx(0.5)


def test_missing_results_are_never_estimated(spec):
    nothing = cm.build(spec)["models"][2]
    assert set(nothing["all_items"]["mean"].values()) == {None}
    lines = [row for row in cm.render_markdown(cm.build(spec)).splitlines() if row.startswith("| nothing")]
    assert lines and all(cell.strip() == cm.MISSING for cell in lines[0].split("|")[2:-2])


def test_cli_writes_json_and_markdown(spec, tmp_path):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    out_json, out_md = tmp_path / "r.json", tmp_path / "r.md"
    cm.main(["--spec", str(spec_path), "--out-json", str(out_json), "--out-md", str(out_md)])
    assert json.loads(out_json.read_text(encoding="utf-8"))["hosted_item_count"] == 3
    assert "66.7 (2/3)" in out_md.read_text(encoding="utf-8")
