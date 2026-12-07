import hashlib
from pathlib import Path

import pytest

from docs_over_priors.brev import replay
from docs_over_priors.brev.scorebox import build, score, validate
from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import humaneval
from docs_over_priors.eval.paired import CUA_BENCHMARK, collect_metrics
from docs_over_priors.tests.test_brev_replay import ARENA_PROBLEM, PROBLEM


def test_build_uses_modal_base_and_pins():
    package = Path(replay.__file__).resolve().parents[1]
    base, installs = build.read_modal_recipe(package)
    assert base.startswith("public.ecr.aws/whitecircle/halo:")
    assert [req.split("==")[0] for group in installs for req in group] == [
        "numpy", "pandas", "tree-sitter", "tree-sitter-python",
    ]
    dockerfile = build.dockerfile(base, installs)
    assert f"FROM {base}\n" in dockerfile
    assert all(req in dockerfile for group in installs for req in group)
    assert "COPY --chmod=0555 data /opt/dop/data" in dockerfile
    assert "USER 65534:65534" in dockerfile


def test_modal_recipe_refuses_an_unhandled_install(tmp_path):
    package = Path(replay.__file__).resolve().parents[1]
    (tmp_path / "modal").mkdir()
    for name in ("run_eval", "score_batch"):
        source = (package / "modal" / f"{name}.py").read_text(encoding="utf-8")
        source = source.replace(".add_local_dir(", '.pip_install("extra==1").add_local_dir(')
        (tmp_path / "modal" / f"{name}.py").write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match="Modal"):
        build.read_modal_recipe(tmp_path)


def test_historical_cua_conversion_and_verdict_comparison():
    item = ARENA_PROBLEM["prog_syn_id"]
    rows = [
        {"benchmark": CUA_BENCHMARK, "id": item, "condition": condition, "sample": k,
         "text": f"{condition}-{k}", "status": "scored", "new_all": True, "upass": k == 1,
         "old_all": k != 1, "stale_unrun": False, "reference_upass": True}
        for condition in ("documented", "undocumented")
        for k in range(3)
    ]
    samples = validate.brev_samples("cua-dev", list(reversed(rows)))
    assert samples[0]["completions"] == ["documented-0", "documented-1", "documented-2"]
    assert all(row["finish_reasons"] == ["unknown"] * 3 for row in samples)
    with pytest.raises(ValueError, match="samples"):
        validate.brev_samples("cua-dev", rows[:-1])
    differences = validate.compare_verdicts("cua-dev", rows, [{**rows[0], "upass": True}, *rows[1:]])
    assert differences == [{"id": item, "condition": "documented", "sample": 0,
                            "changes": {"upass": [False, True]}}]


@pytest.mark.parametrize("gate,problem", [("humaneval", PROBLEM), ("cua-dev", ARENA_PROBLEM)])
def test_scores_feed_existing_paired_aggregation(tmp_path, monkeypatch, gate, problem):
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [problem])
    monkeypatch.setitem(replay.SOURCE_SHA256, gate, hashlib.sha256(source.read_bytes()).hexdigest())
    if gate == "cua-dev":
        item = problem["prog_syn_id"]
        samples = [
            {"id": f"{condition}/{item}", "completions": ["zero", "one", "two"], "finish_reasons": ["stop"] * 3}
            for condition in ("undocumented", "documented")
        ]
        monkeypatch.setattr(cua, "probe_modules", dict)
        monkeypatch.setattr(cua, "check_references", lambda *_: {item: cua.ReferenceCheck(True, True)})
        monkeypatch.setattr(cua, "score_candidate", lambda _, text: cua.CandidateScore("scored", True, text == "one"))
        metric, key, expected = "cua_documented_upass", (item,), [0., 1., 0.]
    else:
        item = problem["task_id"]
        samples = [{"id": item, "completions": ["answer"], "finish_reasons": ["stop"]}]
        monkeypatch.setattr(humaneval, "check_references", lambda *_: {item: humaneval.Verdict("passed")})
        monkeypatch.setattr(humaneval, "score_candidate", lambda *_: humaneval.Verdict("passed"))
        metric, key, expected = "humaneval", (None, item), [1.]
    rows = score.score_gate(gate, source, samples)
    assert collect_metrics(rows)[metric][key] == expected
    assert all({"code", "text", "detail", "error"}.isdisjoint(row) for row in rows)
    with pytest.raises(ValueError):
        score.score_gate(gate, source, [])


def test_cua_fails_closed_on_changed_reference_cohort(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [ARENA_PROBLEM])
    monkeypatch.setitem(replay.SOURCE_SHA256, "cua-dev", hashlib.sha256(source.read_bytes()).hexdigest())
    item = ARENA_PROBLEM["prog_syn_id"]
    samples = [
        {"id": f"{condition}/{item}", "completions": ["fixture"] * 3, "finish_reasons": ["stop"] * 3}
        for condition in ("documented", "undocumented")
    ]
    monkeypatch.setattr(cua, "probe_modules", dict)
    monkeypatch.setattr(cua, "check_references", lambda *_: {item: cua.ReferenceCheck(False, False)})
    with pytest.raises(ValueError, match="coverage"):
        score.score_gate("cua-dev", source, samples)


def test_cua_scores_only_the_frozen_cohort_when_an_extra_reference_passes(tmp_path, monkeypatch):
    item = ARENA_PROBLEM["prog_syn_id"]
    extra = next(f"test/{index}" for index in range(64) if cua.is_dev(f"test/{index}") and f"test/{index}" != item)
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [ARENA_PROBLEM, {**ARENA_PROBLEM, "prog_syn_id": extra, "problem": "Halve the number."}])
    monkeypatch.setitem(replay.SOURCE_SHA256, "cua-dev", hashlib.sha256(source.read_bytes()).hexdigest())
    samples = [
        {"id": f"{condition}/{item}", "completions": ["zero", "one", "two"], "finish_reasons": ["stop"] * 3}
        for condition in ("documented", "undocumented")
    ]
    answered = []

    def judge(row, text):
        answered.append((row["prog_syn_id"], text))
        return cua.CandidateScore("scored", True, text == "one")

    monkeypatch.setattr(cua, "probe_modules", dict)
    monkeypatch.setattr(cua, "check_references", lambda rows, _: {r["prog_syn_id"]: cua.ReferenceCheck(True, True) for r in rows})
    monkeypatch.setattr(cua, "score_candidate", judge)
    rows = score.score_gate("cua-dev", source, samples)
    assert {row["id"] for row in rows} == {item} and len(rows) == 6
    assert collect_metrics(rows)["cua_documented_upass"][(item,)] == [0., 1., 0.]
    assert {text for row_id, text in answered if row_id == extra} == {""}
    assert len([1 for row_id, _ in answered if row_id == item]) == 6
