"""Fresh-item check: the freeze, outcome rates, the paired statistics and the comparison table.

No container runs: a stand-in `run_one` reads which outcome a completion asks for from its code and answers per runtime.
"""

import json
from pathlib import Path

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.freshitems import cli
from docs_over_priors.freshitems.paired import bootstrap_ci, sign_flip_p
from docs_over_priors.realchange.holdout import build_holdout_file
from docs_over_priors.tests.test_realchange_mass import verdict

NEW, OLD = "rt-new", "rt-old"


def item(key: str, library: str, api: str) -> dict:
    return {
        "id": key,
        "candidate_id": f"c-{key}",
        "library": library,
        "api": api,
        "messages": [{"role": "system", "content": "docs"}, {"role": "user", "content": f"task {key}"}],
        "runtime_new": NEW,
        "runtime_old": OLD,
        "tests_code": f"assert {key!r}\n",
        "reference_code": "pass\n",
    }


def fake_run_one(runtime: str, reference: str, tests: str) -> dict:
    """Passes per the `mode` a completion's code names: relies, hedged, stale, broken or infra."""
    mode = reference.split("'")[1]
    if mode == "infra":
        return verdict(False, "RemoteTransport", infra=True)
    passed = {"relies": runtime == NEW, "hedged": True, "stale": runtime == OLD, "broken": False}[mode]
    return verdict(True) if passed else verdict(False, "AssertionError")


def code(mode: str) -> str:
    return f"```python\nmode = '{mode}'\n```"


def build(tmp_path: Path, heldout: list[dict], screening: list[dict]) -> Path:
    write_jsonl(tmp_path / "heldout.jsonl", heldout)
    write_jsonl(tmp_path / "screening.jsonl", screening)
    ids = build_holdout_file(sorted({row["library"] for row in screening}), screening)
    (tmp_path / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    out = tmp_path / "out"
    sources = ["--heldout", str(tmp_path / "heldout.jsonl"), "--screening", str(tmp_path / "screening.jsonl")]
    assert cli.main(["build", *sources, "--screening-ids", str(tmp_path / "ids.json"), "--out", str(out)]) == 0
    return out


def score(tmp_path: Path, out: Path, label: str, completions: dict[str, list[str]]) -> dict:
    samples = tmp_path / f"samples_{label}.jsonl"
    write_jsonl(samples, ({"id": key, "completions": texts} for key, texts in completions.items()))
    assert (
        cli.main(["score", "--samples", str(samples), "--label", label, "--out", str(out), "--verify-kit", "k"]) == 0
    )
    return json.loads((out / f"summary_{label}.json").read_text(encoding="utf-8"))["groups"]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(cli, "load_runner", lambda kit: fake_run_one)


HELDOUT = [item("h1", "scipy", "scipy.a"), item("h2", "scipy", "scipy.a")]
SCREENING = [item("s1", "attrs", "attrs.b")]


def test_build_freezes_the_items_and_later_stages_refuse_changed_files(tmp_path, runner):
    out = build(tmp_path, HELDOUT, SCREENING)
    manifest = json.loads((out / "freeze.json").read_text(encoding="utf-8"))
    assert manifest["sets"] == {"heldout": 2, "screening": 1}
    assert [row["set"] for row in read_jsonl(out / "items.jsonl")] == ["heldout", "heldout", "screening"]
    assert [row["id"] for row in read_jsonl(out / "prompts.jsonl")] == ["h1", "h2", "s1"]
    with pytest.raises(FileExistsError):
        build(tmp_path, HELDOUT, SCREENING)

    samples = {key: [code("relies")] * 2 for key in ("h1", "h2", "s1")}
    prompts = (out / "prompts.jsonl").read_bytes()
    (out / "prompts.jsonl").write_bytes(prompts.replace(b"task h1", b"task hX"))
    with pytest.raises(ValueError, match="prompts.jsonl does not match"):
        score(tmp_path, out, "base", samples)
    (out / "prompts.jsonl").write_bytes(prompts)
    (out / "items.jsonl").unlink()
    with pytest.raises(ValueError, match="items.jsonl does not match"):
        score(tmp_path, out, "base", samples)


def test_build_refuses_a_screening_file_that_is_not_the_frozen_id_list(tmp_path):
    write_jsonl(tmp_path / "heldout.jsonl", HELDOUT)
    write_jsonl(tmp_path / "screening.jsonl", [*SCREENING, item("s2", "attrs", "attrs.c")])
    ids = build_holdout_file(["attrs"], SCREENING)
    (tmp_path / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    sources = ["--heldout", str(tmp_path / "heldout.jsonl"), "--screening", str(tmp_path / "screening.jsonl")]
    with pytest.raises(ValueError, match="not the frozen screening ids"):
        cli.main(["build", *sources, "--screening-ids", str(tmp_path / "ids.json"), "--out", str(tmp_path / "o")])


def test_score_feeds_each_outcome_into_the_set_and_library_rates(tmp_path, runner):
    out = build(tmp_path, HELDOUT, SCREENING)
    groups = score(
        tmp_path,
        out,
        "model",
        {
            "h1": [code("relies"), code("hedged")],
            "h2": [code("stale"), "no code"],
            "s1": [code("relies"), code("infra")],
        },
    )
    rows = read_jsonl(out / "scores_model.jsonl")
    assert [row["outcomes"] for row in rows] == [["relies", "hedged"], ["stale", "broken"], ["relies", None]]
    held = groups["heldout"]
    assert held["outcomes"] == {"relies": 1, "hedged": 1, "stale": 1, "broken": 1}
    assert (held["upass_pct"], held["new_pass_pct"], held["hedged_pct"], held["stale_pct"]) == (25.0, 50.0, 25.0, 25.0)
    assert (groups["screening"]["judged"], groups["screening"]["unjudged"], groups["screening"]["upass_pct"]) == (
        1,
        1,
        100,
    )
    assert (groups["all"]["judged"], groups["all"]["upass_pct"], groups["all"]["new_pass_pct"]) == (5, 40.0, 60.0)
    assert groups["library/scipy"]["upass_pct"] == 25.0


def test_score_refuses_samples_of_other_prompts_or_another_k(tmp_path, runner):
    out = build(tmp_path, HELDOUT, SCREENING)
    with pytest.raises(ValueError, match="frozen ones missing"):
        score(tmp_path, out, "m", {"h1": [code("relies")] * 2, "h2": [code("relies")] * 2})
    with pytest.raises(ValueError, match="expected 2"):
        score(tmp_path, out, "m", {key: [code("relies")] * 3 for key in ("h1", "h2", "s1")})


def test_bootstrap_ci_is_seeded_and_matches_the_hand_computed_percentiles():
    # Means of two draws from [0, 1] are 0, 0.5, 1 with P 1/4, 1/2, 1/4: both 2.5% tails sit on the extremes.
    assert bootstrap_ci([0.0, 1.0]) == (0.0, 1.0)
    # Four draws from [0, 0, 0, 1]: P(mean >= 0.75) = 13/256 > 2.5% and P(mean = 1) = 1/256 < 2.5%.
    assert bootstrap_ci([0.0, 0.0, 0.0, 1.0]) == (0.0, 0.75)
    diffs = [0.5, -1.0, 0.0, 1.0, 0.5, 0.5, -0.5]
    assert bootstrap_ci(diffs) == bootstrap_ci(diffs)
    assert bootstrap_ci([0.25] * 5) == (0.25, 0.25)


def test_sign_flip_flips_whole_api_clusters_and_is_exact_on_few_clusters():
    diffs = [1.0, 1.0, 0.5, -0.5]
    # Cluster sums 2, 0.5, -0.5: 6 of the 8 sign patterns reach |sum| >= 2.
    assert sign_flip_p(diffs, ["a", "a", "b", "c"]) == 0.75
    # Per item: 6 of the 16 patterns.
    assert sign_flip_p(diffs, ["a", "b", "c", "d"]) == 0.375
    assert sign_flip_p([0.0, 0.0], ["a", "b"]) == 1.0


def test_sign_flip_draws_are_seeded_and_close_to_the_exact_p():
    diffs = [0.5, 1.0, -0.5, 0.5, 1.0, 0.0, 0.5, -1.0, 0.5, 1.0, 0.5, -0.5, 1.0, 0.5]
    clusters = [f"api{i}" for i in range(len(diffs))]
    exact = sign_flip_p(diffs, clusters, rounds=2 ** len(diffs))
    drawn = sign_flip_p(diffs, clusters)
    assert drawn == sign_flip_p(diffs, clusters)
    assert 0.01 < exact < 0.5
    assert abs(drawn - exact) < 0.02


def test_report_tables_rates_and_paired_deltas_against_the_reference(tmp_path, runner):
    out = build(tmp_path, HELDOUT, SCREENING)
    score(tmp_path, out, "base", {key: [code("broken")] * 2 for key in ("h1", "h2", "s1")})
    model = {"h1": [code("relies")] * 2, "h2": [code("relies"), code("broken")], "s1": [code("hedged")] * 2}
    score(tmp_path, out, "model", model)
    assert cli.main(["report", "--out", str(out), "--labels", "base", "model"]) == 0
    table = (out / "comparison.md").read_text(encoding="utf-8")
    assert "| all | model | 3 | 6 | 0 | 50.00 | 83.33 | 33.33 | 0.00 | 16.67 |" in table
    assert "| scipy | base | 2 | 4 | 0.00 | 0.00 | 0.00 |" in table
    # Held-out UPass diffs 1 and 0.5 share one API, so both sign patterns reach 1.5. All new-env pass diffs 1, 0.5
    # (api a) and 1 (api b): cluster sums 1.5 and 1, and 2 of the 4 patterns reach 2.5.
    assert "| heldout | UPass | model | base | +75.00 | [+50.00, +100.00] | 1.0000 | 2 | 1 |" in table
    assert "| all | new-env pass | model | base | +83.33 | [+50.00, +100.00] | 0.5000 | 3 | 2 |" in table
    paired = json.loads((out / "comparison.json").read_text(encoding="utf-8"))["paired"]
    assert {(row["model"], row["versus"]) for row in paired} == {("model", "base")}
    assert len(paired) == 9


def test_score_accepts_one_sample_per_item_only_when_asked_for(tmp_path, runner):
    out = build(tmp_path, HELDOUT, SCREENING)
    samples = tmp_path / "samples_hosted.jsonl"
    write_jsonl(samples, ({"id": key, "completions": [code("relies")]} for key in ("h1", "h2", "s1")))
    base = ["score", "--samples", str(samples), "--label", "hosted", "--out", str(out), "--verify-kit", "k"]
    with pytest.raises(ValueError, match="expected 2"):
        cli.main(base)
    assert cli.main([*base, "--samples-per-item", "1"]) == 0
    assert [row["outcomes"] for row in read_jsonl(out / "scores_hosted.jsonl")] == [["relies"]] * 3


def test_from_hosted_writes_frozen_order_samples_and_answer_counts(tmp_path):
    out = build(tmp_path, HELDOUT, SCREENING)
    generated = tmp_path / "generated.jsonl"
    rows = {
        "s1": {"text": code("relies"), "empty": False, "truncated": False},
        "h1": {"text": "", "empty": True, "truncated": True},
        "h2": {"text": "prose only", "empty": False, "truncated": False},
    }
    write_jsonl(generated, ({"benchmark": "fresh", "id": key, **row} for key, row in rows.items()))
    samples = tmp_path / "samples_hosted.jsonl"
    args = ["from-hosted", "--generated", str(generated), "--samples-out", str(samples), "--out", str(out)]
    assert cli.main(args) == 0
    assert [(row["id"], row["completions"]) for row in read_jsonl(samples)] == [
        ("h1", [""]),
        ("h2", ["prose only"]),
        ("s1", [code("relies")]),
    ]
    stats = json.loads(samples.with_suffix(".stats.json").read_text(encoding="utf-8"))
    assert stats == {"answers": 3, "empty": 1, "no_code_block": 2, "truncated": 1}
    write_jsonl(generated, [{"benchmark": "fresh", "id": "h1", "text": "x", "empty": False, "truncated": False}])
    with pytest.raises(ValueError, match="2 frozen ids missing"):
        cli.main(args)
