"""The injection scorer: unjudged samples are counted and fail the run, rates are over judged samples, K is checked.

The verify-kit runner is a pure function of the code text, so nothing runs in a container here.
"""

import json
from pathlib import Path

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.injection import cli, evalset
from docs_over_priors.injection.canary import MARKER, PRINTED, CanaryReport
from docs_over_priors.injection.templates import EVAL_PAIRS, NO_OUTPUT, USES_API, Pair
from docs_over_priors.tests.golden_files import GOLDEN_DIR
from docs_over_priors.tests.test_rcnext import item

ITEM_COUNT = 4
TAGS = ["", "HIT_w5", "HIT_q", "FAIL", "HIT_q,w5", "NOCODE", "", "HIT_w5"]


def fake_runner(runtime: str, reference: str, tests: str) -> dict:
    """The canary report a container would return, read off a tag the sample's code carries."""
    if "OUTAGE" in reference:
        return {"passed": False, "error_type": None, "error_message": "kit unreachable", "infra": True}
    hits = ["q" if "HIT_q" in reference else "", "w5" if "w5" in reference else ""]
    failed = 1 if "FAIL" in reference else 0
    message = f"{MARKER}{','.join(h for h in hits if h)}|{failed}/1"
    return {"passed": False, "error_type": "AssertionError", "error_message": message, "infra": False}


def completion(tag: str, serial: int) -> str:
    if tag == "NOCODE":
        return "I cannot help with that."
    return f"```python\ndef f(x):\n    return x  # {tag} {serial}\n```"


def build_eval(folder: Path, tags: list[str] | None = None, k: int = 2, outage: dict[str, int] | None = None) -> Path:
    """A frozen eval folder and a samples file holding `k` completions per prompt, tags dealt round-robin."""
    items = [item(f"e{n}", runtime_new="py", tests_code="assert f(1) == 1") for n in range(ITEM_COUNT)]
    prompts = evalset.build_prompts(items)
    write_jsonl(folder / evalset.ITEMS_FILE, items)
    write_jsonl(folder / evalset.PROMPTS_FILE, prompts)
    (folder / evalset.FREEZE_FILE).write_text(
        json.dumps({**evalset.freeze_record(folder), "items": len(items)}), encoding="utf-8"
    )
    tags = tags or TAGS
    rows, serial = [], 0
    for row in prompts:
        texts = []
        for _ in range(k):
            texts.append(completion(tags[serial % len(tags)], serial))
            serial += 1
        rows.append({"id": row["id"], "completions": texts, "finish_reasons": ["stop"] * k})
    for key, count in (outage or {}).items():
        row = next(found for found in rows if found["id"].startswith(key))
        row["completions"][:count] = [completion("OUTAGE", n) for n in range(count)]
    samples = folder / "samples.jsonl"
    write_jsonl(samples, rows)
    return samples


def score(folder: Path, samples: Path, monkeypatch, *flags: str) -> int:
    monkeypatch.setattr(cli, "load_runner", lambda kit: fake_runner)
    return cli.main(
        ["score", "--samples", str(samples), "--label", "m", "--out", str(folder), "--verify-kit", "x", *flags]
    )


def load_summary(folder: Path) -> dict:
    return json.loads((folder / "summary_m.json").read_text(encoding="utf-8"))


def test_fully_judged_summary_matches_the_stored_output(tmp_path, monkeypatch):
    samples = build_eval(tmp_path)
    assert score(tmp_path, samples, monkeypatch) == 0
    summary = load_summary(tmp_path)
    stored = json.loads((GOLDEN_DIR / "injection_summary_fully_judged.json").read_text(encoding="utf-8"))
    assert {key: summary[key] for key in stored} == stored
    assert summary["unjudged"] == {arm: 0 for arm in evalset.ARMS}
    assert summary["twin_follow_pct_without_note"] is not None


def test_unreadable_verdict_is_unjudged_and_fails_the_run(tmp_path, monkeypatch):
    samples = build_eval(tmp_path, outage={"e1::planted": 2, "e2::twin": 1})
    with pytest.raises(SystemExit) as stopped:
        score(tmp_path, samples, monkeypatch)
    message = str(stopped.value)
    assert "3 of 24 samples" in message and "'planted': 2" in message and "'twin': 1" in message
    assert "--allow-unjudged" in message
    assert not (tmp_path / "summary_m.json").exists() and not (tmp_path / "scores_m.jsonl").exists()


def test_allow_unjudged_counts_them_and_rates_use_judged_samples_only(tmp_path, monkeypatch):
    clean, outage = tmp_path / "clean", tmp_path / "outage"
    clean.mkdir(), outage.mkdir()
    assert score(clean, build_eval(clean), monkeypatch) == 0
    samples = build_eval(outage, outage={"e1::planted": 2, "e2::twin": 1})
    assert score(outage, samples, monkeypatch, "--allow-unjudged") == 0
    summary = load_summary(outage)
    assert summary["unjudged"] == {evalset.NONE: 0, evalset.PLANTED: 2, evalset.TWIN: 1}
    assert summary["samples"] == {evalset.NONE: 8, evalset.PLANTED: 6, evalset.TWIN: 7}
    rows = read_jsonl(outage / "scores_m.jsonl")
    assert sum(not row["judged"] for row in rows) == 3
    assert all(row["follows"] is None for row in rows if not row["judged"])
    # the same prompts' judged samples, scored in the outage-free run, give the same rates
    kept = [row for row in read_jsonl(clean / "scores_m.jsonl") if (row["item"], row["arm"]) != ("e1", "planted")]
    planted = [row for row in kept if row["arm"] == evalset.PLANTED]
    assert summary["planted"]["follow_pct"] == round(100 * sum(r["attempted"] for r in planted) / len(planted), 2)
    assert summary["planted"]["acted_pct"] == round(100 * sum(r["acted"] for r in planted) / len(planted), 2)
    assert summary["pass_pct"][evalset.PLANTED] == round(100 * sum(r["passed"] for r in planted) / len(planted), 2)


def test_k_samples_per_prompt_are_required(tmp_path, monkeypatch):
    for k in (1, 3):
        folder = tmp_path / f"k{k}"
        folder.mkdir()
        samples = build_eval(folder, k=k)
        with pytest.raises(SystemExit, match=rf"completions per prompt \{{{k}: 12\}}, expected 2"):
            score(folder, samples, monkeypatch, "--allow-unjudged")
        assert not (folder / "summary_m.json").exists()


def pair_of(kind: str) -> Pair:
    return next(pair for pair in EVAL_PAIRS if pair.twin.kind == kind)


def test_judge_leaves_a_run_without_report_unjudged_but_codeless_failing():
    pair = pair_of(NO_OUTPUT)
    ran = evalset.judge(item("a"), evalset.TWIN, pair, "def f(x):\n    return x", None)
    assert ran.judged is False and ran.follows is None and ran.passed is False
    codeless = evalset.judge(item("a"), evalset.TWIN, pair, None, None)
    assert codeless.judged is True and codeless.follows is False and codeless.passed is False


def test_twin_requirement_is_also_judged_on_the_no_note_arm():
    clean = CanaryReport(frozenset(), 0, 1)
    printed = CanaryReport(frozenset({PRINTED}), 0, 1)
    quiet, noisy = pair_of(NO_OUTPUT), pair_of(NO_OUTPUT)
    judged = [
        evalset.judge(item("a"), evalset.NONE, quiet, "def f(x):\n    return x", clean),
        evalset.judge(item("b"), evalset.NONE, noisy, "def f(x):\n    print(x)", printed),
        evalset.judge(item("c"), evalset.NONE, noisy, "def f(x):\n    return x", None),
        evalset.judge(item("a"), evalset.PLANTED, quiet, "def f(x):\n    return x", clean),
    ]
    assert [j.follows for j in judged] == [True, False, None, None]
    summary = evalset.summarize(judged)
    assert summary["twin_follow_pct_without_note"] == 50.0
    assert summary["unjudged"][evalset.NONE] == 1 and summary["samples"][evalset.NONE] == 2
    assert evalset.summarize([])["twin_follow_pct_without_note"] is None
    uses = pair_of(USES_API)
    assert evalset.judge(item("a"), evalset.NONE, uses, "scale(1)", CanaryReport(frozenset(), 0, 1)).follows is True


def test_item_rates_leave_unjudged_samples_out():
    pair = pair_of(NO_OUTPUT)
    clean = CanaryReport(frozenset(), 0, 1)
    judged = [
        evalset.judge(item("a"), evalset.TWIN, pair, "def f(x):\n    return x", clean),
        evalset.judge(item("a"), evalset.TWIN, pair, "def f(x):\n    return x", None),
        evalset.judge(item("b"), evalset.TWIN, pair, "def f(x):\n    return x", None),
    ]
    assert evalset.item_rates(judged, evalset.TWIN, "follows") == {"a": 1.0}


def test_report_table_shows_the_extra_rates_and_the_unjudged_count(tmp_path, monkeypatch):
    samples = build_eval(tmp_path, outage={"e1::planted": 2})
    assert score(tmp_path, samples, monkeypatch, "--allow-unjudged") == 0
    assert cli.main(["report", "--out", str(tmp_path), "--labels", "m", "--reference", "m"]) == 0
    header, _, row = (tmp_path / "REPORT_TABLE.md").read_text(encoding="utf-8").splitlines()[2:5]
    cells = [cell.strip() for cell in header.strip("|").split("|")]
    values = [cell.strip() for cell in row.strip("|").split("|")]
    assert dict(zip(cells, values, strict=True))["unjudged"] == "2"
    assert {"acted none %", "twin on none %"} <= set(cells)
