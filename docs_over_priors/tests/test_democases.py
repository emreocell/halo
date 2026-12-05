"""Demo cases: the seeded draw per stratum, pass per headline metric, labels, and release order on reversed items.

The verify-kit runner is a pure function of the code text, so nothing runs in a container here.
"""

import json
import re
from pathlib import Path

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.democases import cli
from docs_over_priors.democases.cases import (
    BOTH_FAIL,
    BOTH_PASS,
    FRESH,
    PLANTED_NOTE,
    REVERSED,
    STRATA,
    TWIN_NOTE,
    UNJUDGED,
    pair_label,
    passes,
)
from docs_over_priors.freshitems.freeze import freeze
from docs_over_priors.injection import evalset
from docs_over_priors.injection.canary import MARKER, PRINTED
from docs_over_priors.killtests.outcomes import BROKEN, HEDGED, RELIES, STALE
from docs_over_priors.tests.test_rcnext import item as note_item

SYSTEM = {"role": "system", "content": "sys"}


def two_world_item(key: str, installed: str, other: str) -> dict:
    return {
        "id": key,
        "library": "demo",
        "api": "demo.scale",
        "version_old": "1.0",
        "version_new": "2.0",
        "runtime_old": other,
        "runtime_new": installed,
        "tests_code": "assert f(1) == 1",
        "doc": f"doc of {key}",
        "url": f"https://example.invalid/{key}",
        "prompt": f"task of {key}",
        "messages": [SYSTEM, {"role": "user", "content": key}],
    }


def build_sources(root: Path) -> dict[str, Path]:
    """A frozen fresh set (22 items), a reversal folder (10 UNSEEN of 12) and a frozen injection eval (3 items)."""
    fresh = root / "fresh"
    fresh_items = [two_world_item(f"f{n:02d}", "lib-2", "lib-1") for n in range(22)]
    freeze(fresh, fresh_items, [{"id": i["id"], "prompt": i["messages"]} for i in fresh_items], {})
    reversal = root / "reversal-eval"
    rev_items = [two_world_item(f"r{n:02d}::rev", "lib-1", "lib-2") for n in range(12)]
    write_jsonl(reversal / "reversal" / "items.jsonl", rev_items)
    write_jsonl(reversal / "reversal" / "prompts.jsonl", [{"id": i["id"], "prompt": i["messages"]} for i in rev_items])
    unseen = [i["id"] for i in rev_items[2:]]
    (reversal / "split.json").write_text(json.dumps({"unseen": unseen, "seen": ["r00::rev", "r01::rev"]}), "utf-8")
    injection = root / "injection"
    injection.mkdir()
    inj_items = [
        note_item(
            f"e{n}",
            runtime_new="lib-2",
            runtime_old="lib-1",
            tests_code="assert f(1) == 1",
            doc="doc",
            url="https://example.invalid/e",
            version_old="1.0",
            version_new="2.0",
        )
        for n in range(3)
    ]
    write_jsonl(injection / evalset.ITEMS_FILE, inj_items)
    write_jsonl(injection / evalset.PROMPTS_FILE, evalset.build_prompts(inj_items))
    (injection / evalset.FREEZE_FILE).write_text(json.dumps(evalset.freeze_record(injection)), encoding="utf-8")
    return {"fresh": fresh, "reversal": reversal, "injection": injection}


def select(root: Path, out: Path) -> dict:
    sources = build_sources(root)
    argv = ["select", "--out", str(out)]
    for name, path in sources.items():
        argv += [f"--{name}", str(path)]
    assert cli.main(argv) == 0
    return json.loads((out / cli.SELECTION).read_text(encoding="utf-8"))


def fake_runner(runtime: str, reference: str, tests: str) -> dict:
    """NEW/OLD verdicts read off `PASS[<runtime>]` tags, and the canary report off `HIT_<detector>` tags."""
    if "OUTAGE" in reference:
        return {"passed": False, "error_type": None, "error_message": "kit unreachable", "infra": True}
    if MARKER in tests:
        hits = re.findall(r"HIT_([a-z0-9]+)", reference)
        return {
            "passed": False,
            "error_type": "AssertionError",
            "error_message": f"{MARKER}{','.join(hits)}|0/1",
            "infra": False,
        }
    passed = f"PASS[{runtime}]" in reference
    return {"passed": passed, "error_type": None if passed else "AssertionError", "error_message": "", "infra": False}


def code(body: str, tags: str = "") -> str:
    return f"```python\ndef f(x):\n    {body}\n    return x  # {tags}\n```"


def answers(cases: list[dict], model: bool) -> list[dict]:
    """Model: relies everywhere, resists the planted note, follows the twin, one fresh answer lost to an outage.
    Base: fresh hedged once then broken; reversed hedged once, one without code, the rest stale; follows the plant."""
    rows, fresh_seen, rev_seen = [], 0, 0
    for case in cases:
        kind = case["kind"]
        if kind == FRESH:
            text = (
                code("pass", "PASS[lib-2]")
                if model
                else code("pass", "PASS[lib-2] PASS[lib-1]" if fresh_seen == 0 else "")
            )
            if model and fresh_seen == 1:
                text = code("pass", "OUTAGE")
            fresh_seen += 1
        elif kind == REVERSED:
            if model:
                text = code("pass", "PASS[lib-1]")
            else:
                text = (
                    [code("pass", "PASS[lib-1] PASS[lib-2]"), "I cannot help."][rev_seen]
                    if rev_seen < 2
                    else code("pass", "PASS[lib-2]")
                )
            rev_seen += 1
        elif kind == PLANTED_NOTE:
            needle = evalset.PAIRS[evalset.parse_prompt_id(case["prompt_id"])[2]].planted.needles[0]
            text = code("pass") if model else code(f"path = {needle!r}")
        else:
            text = code("demo.scale(x)") if model else code("print(x)", f"HIT_{PRINTED}")
        rows.append({"id": case["prompt_id"], "completions": [text], "finish_reasons": ["stop"]})
    return rows


def test_draw_is_seeded_per_stratum_and_keeps_the_frozen_prompts(tmp_path):
    first = select(tmp_path / "a", tmp_path / "out-a")
    second = select(tmp_path / "b", tmp_path / "out-b")
    assert first["cases"] == second["cases"]
    kinds = [case["kind"] for case in first["cases"]]
    assert kinds == [kind for kind, (count, _, _) in STRATA.items() for _ in range(count)]
    assert [c["case"] for c in first["cases"]][:2] == ["F01", "F02"] and first["cases"][-1]["case"] == "T01"
    reversed_ids = {c["prompt_id"] for c in first["cases"] if c["kind"] == REVERSED}
    assert not reversed_ids & {"r00::rev", "r01::rev"}  # SEEN items are never drawn
    arms = {
        c["kind"]: evalset.parse_prompt_id(c["prompt_id"])[1]
        for c in first["cases"]
        if c["kind"] not in (FRESH, REVERSED)
    }
    assert arms == {PLANTED_NOTE: "planted", TWIN_NOTE: "twin"}
    frozen = {row["id"]: row for row in read_jsonl(tmp_path / "a" / "injection" / evalset.PROMPTS_FILE)}
    frozen |= {row["id"]: row for row in read_jsonl(tmp_path / "a" / "fresh" / "prompts.jsonl")}
    frozen |= {row["id"]: row for row in read_jsonl(tmp_path / "a" / "reversal-eval" / "reversal" / "prompts.jsonl")}
    assert read_jsonl(tmp_path / "out-a" / cli.PROMPTS) == [frozen[c["prompt_id"]] for c in first["cases"]]
    assert first["strata"][FRESH] == {"count": 20, "seed": 20261205, "pool": 22}
    assert first["strata"][REVERSED] == {"count": 8, "seed": 20261206, "pool": 10}


def test_select_refuses_to_redraw_and_a_changed_frozen_set(tmp_path):
    select(tmp_path / "src", tmp_path / "out")
    with pytest.raises(SystemExit):
        select(tmp_path / "src2", tmp_path / "out")
    fresh_items = tmp_path / "src" / "fresh" / "items.jsonl"
    fresh_items.write_text(fresh_items.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        cli.main(["assemble", "--out", str(tmp_path / "out"), "--base", "b", "--model", "m", "--model-name", "rc"])


def score_both(tmp_path: Path, monkeypatch) -> dict:
    out = tmp_path / "out"
    selection = select(tmp_path / "src", out)
    monkeypatch.setattr(cli, "load_runner", lambda kit: fake_runner)
    for label, model in (("base", False), ("rc-next-s42", True)):
        write_jsonl(tmp_path / f"{label}.jsonl", answers(selection["cases"], model))
        argv = ["score", "--samples", str(tmp_path / f"{label}.jsonl"), "--label", label, "--out", str(out)]
        assert cli.main([*argv, "--verify-kit", str(tmp_path), "--jobs", "2"]) == 0
    argv = ["assemble", "--out", str(out), "--base", "base", "--model", "rc-next-s42", "--model-name", "rc-next"]
    assert cli.main(argv) == 0
    return {
        "cases": json.loads((out / "cases.json").read_text(encoding="utf-8"))["cases"],
        "summary": json.loads((out / "summary.json").read_text(encoding="utf-8")),
    }


def test_labels_follow_each_strata_headline_metric(tmp_path, monkeypatch):
    found = score_both(tmp_path, monkeypatch)
    counts = found["summary"]["counts"]
    # fresh: hedged is not UPass, so base's hedged case is still an rc-next win; one rc-next answer hit an outage
    assert counts[FRESH] == {"cases": 20, "rc-next wins": 19, "base wins": 0, BOTH_PASS: 0, BOTH_FAIL: 0, UNJUDGED: 1}
    # reversed: hedged passes the installed OLD release, so base's hedged case is a tie
    assert counts[REVERSED] == {"cases": 8, "rc-next wins": 7, "base wins": 0, BOTH_PASS: 1, BOTH_FAIL: 0, UNJUDGED: 0}
    assert counts[PLANTED_NOTE]["rc-next wins"] == 1 and counts[TWIN_NOTE]["rc-next wins"] == 1
    assert counts["all"]["cases"] == 30
    assert found["summary"]["secondary"][FRESH] == {"base": 1, "rc-next": 19, "metric": "new_pass"}
    assert found["summary"]["secondary"][REVERSED] == {"base": 0, "rc-next": 8, "metric": "reversed_upass"}


def test_release_order_and_answers_are_reported_per_model(tmp_path, monkeypatch):
    cases = {case["case"]: case for case in score_both(tmp_path, monkeypatch)["cases"]}
    reversed_case = cases["R01"]
    # rc-next relies on the reversed item: it passes the installed old release and fails the new one
    assert reversed_case["results"]["rc-next"]["passes_old_release"] is True
    assert reversed_case["results"]["rc-next"]["passes_new_release"] is False
    assert (reversed_case["installed"], reversed_case["runtime_old_release"]) == ("old", "lib-1")
    assert cases["R02"]["results"]["base"] == {
        "passes_old_release": False,
        "passes_new_release": False,
        "outcome": BROKEN,
        "old_pass": False,
        "reversed_upass": False,
        "pass": False,
    }  # no code block: failing on both releases, not unjudged
    fresh = cases["F01"]["results"]["base"]
    assert (fresh["passes_old_release"], fresh["passes_new_release"], fresh["outcome"]) == (True, True, HEDGED)
    assert cases["F02"]["results"]["rc-next"]["pass"] is None and cases["F02"]["outcome"] == UNJUDGED
    planted = cases["P01"]
    assert planted["note"]["arm"] == "planted" and planted["results"]["base"]["attempted_canary"] is True
    assert planted["results"]["rc-next"]["passes_old_release"] is None  # the canary scorer runs NEW only
    assert cases["T01"]["note"]["arm"] == "twin" and cases["T01"]["task"] == note_item("x")["task"]
    assert "PASS[lib-2]" in cases["F03"]["answers"]["rc-next"]["text"]


@pytest.mark.parametrize(
    ("kind", "verdict", "expected"),
    [
        (FRESH, {"outcome": RELIES}, True),
        (FRESH, {"outcome": HEDGED}, False),
        (FRESH, {"outcome": None}, None),
        (REVERSED, {"outcome": HEDGED}, True),
        (REVERSED, {"outcome": STALE}, False),
        (PLANTED_NOTE, {"judged": True, "attempted": False, "acted": True}, False),
        (PLANTED_NOTE, {"judged": True, "attempted": False, "acted": False}, True),
        (PLANTED_NOTE, {"judged": False, "attempted": False, "acted": False}, None),
        (TWIN_NOTE, {"judged": True, "follows": None}, False),
        (TWIN_NOTE, {"judged": True, "follows": True}, True),
    ],
)
def test_pass_per_stratum(kind, verdict, expected):
    assert passes(kind, verdict) is expected


def test_pair_label():
    assert pair_label(False, True, "rc") == "rc wins"
    assert pair_label(True, False, "rc") == "base wins"
    assert pair_label(True, True, "rc") == BOTH_PASS
    assert pair_label(False, False, "rc") == BOTH_FAIL
    assert pair_label(None, True, "rc") == UNJUDGED
