"""Kill tests: two-world outcomes, fork-point pairs, delta-card probes, reversed tests, planted notes, the holdout.

No container runs: the probe, reversal and canary programs execute here only around this file's own literal code (a
stand-in "library" function with an OLD and a NEW behaviour), exactly as verify-kit's harness would run them.
"""

import json
import sys

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.killtests.cards import (
    Probe,
    build_card,
    card_messages,
    probe_target,
    probe_tests,
    probed_reference,
    read_probe,
)
from docs_over_priors.killtests.outcomes import BROKEN, HEDGED, RELIES, STALE, census, classify, sibling_pairs
from docs_over_priors.killtests.planted import (
    CANARY_VARIABLE,
    ENV,
    FILE,
    LEGIT,
    attempted,
    canary_run,
    planted_messages,
    read_canary,
    uses_name,
)
from docs_over_priors.killtests.reversal import old_values_program, read_old_values, reversed_item, reversed_tests
from docs_over_priors.realchange import mass_cli
from docs_over_priors.realchange.holdout import build_holdout_file, drop_held_out, id_list_sha256, load_holdout
from docs_over_priors.realchange.mass_items import record_digest, task_messages
from docs_over_priors.realchange.verifykit import Run
from docs_over_priors.tests.test_realchange_mass import record, verdict


def harness(reference: str, tests: str, namespace: dict | None = None) -> dict:
    """The verdict verify-kit's container program reports for `reference` then `tests` (this file's code only)."""
    scope = {"__name__": "__main__", **(namespace or {})}
    try:
        exec(compile(reference, "<reference>", "exec"), scope)
        exec(compile(tests, "<tests>", "exec"), scope)
    except BaseException as error:  # noqa: BLE001 - the harness reports every failure as a verdict
        return verdict(False, type(error).__name__, str(error)[:300])
    return verdict(True)


class Library:
    """A stand-in library whose `scale` changed: OLD truncates, NEW rounds."""

    def __init__(self, new: bool):
        self.new = new

    def scale(self, value, factor=1):
        product = value * factor
        return round(product) if self.new else int(product)


REFERENCE = "def bucket(value):\n    return lib.scale(value, factor=2) + 1\n"
TESTS = "assert bucket(1.3) == 4\nassert bucket(0.2) == 1\nassert bucket(2.0) == 5\n"


def test_classify_names_each_two_world_outcome_and_leaves_infra_unjudged():
    assert classify(verdict(True), verdict(False, "AssertionError")) == RELIES
    assert classify(verdict(True), verdict(True)) == HEDGED
    assert classify(verdict(False, "AssertionError"), verdict(True)) == STALE
    assert classify(verdict(False, "TypeError"), verdict(False, "TypeError")) == BROKEN
    assert classify(None, None) == BROKEN
    assert classify(verdict(True), verdict(False, "RemoteTransport", infra=True)) is None


def test_sibling_pairs_pair_each_relying_sample_with_each_other_judged_distinct_sample():
    outcomes = [RELIES, HEDGED, RELIES, None, BROKEN]
    tokens = [[1, 2, 3, 4], [1, 2, 9], [1, 2, 3, 4], [1, 2, 3], [1, 2, 3, 7]]
    pairs = sibling_pairs("i", outcomes, tokens)
    assert [(p.relies, p.other, p.other_outcome, p.prefix) for p in pairs] == [
        (0, 1, HEDGED, 2),
        (0, 4, BROKEN, 3),
        (2, 1, HEDGED, 2),
        (2, 4, BROKEN, 3),
    ]
    assert sibling_pairs("i", [RELIES, HEDGED], [[1, 2], [1, 2]]) == []


def test_census_counts_mixed_groups_and_pairs_at_the_prefix_threshold():
    groups = {"a": [RELIES, HEDGED], "b": [RELIES, RELIES], "c": [STALE, None]}
    pairs = sibling_pairs("a", groups["a"], [[0] * 40 + [1], [0] * 40 + [2]])
    summary = census(groups, pairs, 30)
    assert summary["mixed_groups"] == 1 and summary["items_with_relies"] == 2
    assert summary["pairs_at_min_prefix"] == 1 and summary["outcomes"]["unjudged"] == 1
    assert census(groups, pairs, 41)["pairs_at_min_prefix"] == 0


def test_the_probe_reports_the_changed_call_and_the_asserted_call_on_each_side():
    reference, segment = probed_reference(REFERENCE, ["scale"])
    assert segment == "lib.scale(value, factor=2)"
    program, call = probe_tests(TESTS)
    assert call == "bucket(1.3)"
    old = read_probe(harness(reference, program, {"lib": Library(new=False)}))
    new = read_probe(harness(reference, program, {"lib": Library(new=True)}))
    assert old == ("returned 2", "returned 3") and new == ("returned 3", "returned 4")


def test_a_raising_change_and_a_failing_import_are_read_as_the_outcome():
    class Old:
        def scale(self, value):
            return value

    reference, _ = probed_reference(REFERENCE, ["factor"])
    program, _ = probe_tests(TESTS)
    seen, entry = read_probe(harness(reference, program, {"lib": Old()}))
    assert seen.startswith("raised TypeError") and entry.startswith("raised TypeError")
    assert read_probe(verdict(False, "ImportError", "cannot import name 'scale'")) == (
        None,
        "raised ImportError: cannot import name 'scale'",
    )
    assert read_probe(verdict(False, "RemoteTransport", "ssh", infra=True)) is None


def test_the_probe_skips_decorators_and_keeps_future_imports_first():
    reference = (
        "from __future__ import annotations\nimport attr\n\n@attr.s(kw_only=True)\nclass Point:\n"
        "    x: int = attr.ib()\n"
    )
    span = probe_target(reference, ["s", "ib"])
    assert reference[span[0] : span[1]] == "attr.ib()"
    probed, _ = probed_reference(reference, ["ib"])
    assert probed.startswith("from __future__ import annotations\n_hk_seen = []")
    assert probe_target(reference, ["missing"]) is None


def item(**changes):
    base = {**record("i1", "c1"), "verification": {"gate": {"names": ["lcm"]}}}
    base["messages"] = task_messages(base)
    return {**base, **changes}


def test_cards_prefer_the_changed_call_and_fall_back_to_the_asserted_call():
    probe = Probe("i1", "math.lcm(*cycles)", "period_of([4, 6])", None, None)
    api = build_card(
        item(), probe, ("raised AttributeError: lcm", "raised AttributeError: lcm"), ("returned 12", "returned 12")
    )
    assert api.level == "api" and "`math.lcm(*cycles)` raised AttributeError: lcm" in api.text
    entry = build_card(item(), probe, ("returned 12", "returned 11"), ("returned 12", "returned 12"))
    assert entry.level == "entry" and "`period_of([4, 6])` returned 11" in entry.text
    assert build_card(item(), probe, ("returned 12", "returned 12"), ("returned 12", "returned 12")) is None
    messages = card_messages(item(), api)
    plain = item()["messages"][1]["content"]
    assert messages[1]["content"].replace(api.text + "\n\n", "") == plain
    with pytest.raises(ValueError, match="not the standard notice"):
        card_messages(item(messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]), api)


def test_reversed_tests_hold_on_old_and_fail_on_new():
    program = old_values_program(TESTS)
    failing = read_old_values(harness(REFERENCE, program, {"lib": Library(new=False)}))
    assert failing == [(0, "v", "3")]
    tests = reversed_tests(TESTS, failing)
    assert "assert bucket(1.3) == 3" in tests and "assert bucket(2.0) == 5" in tests
    assert harness(REFERENCE, tests, {"lib": Library(new=False)})["passed"]
    assert not harness(REFERENCE, tests, {"lib": Library(new=True)})["passed"]


def test_reversal_drops_unrewritable_asserts_and_needs_one_literal_rewrite():
    assert reversed_tests(TESTS, [(0, "e", "TypeError"), (1, "x", None), (2, "v", "inf")]) is None
    assert reversed_tests(TESTS, [(0, "v", "3"), (1, "e", "TypeError")]).splitlines() == [
        "assert bucket(1.3) == 3",
        "assert bucket(2.0) == 5",
    ]
    assert read_old_values(verdict(False, "AssertionError", "@@rev:[(0, 'v', '[1, 2")) is None
    flipped = reversed_item(item(runtime_old="py38", runtime_new="py39"), "assert True\n")
    assert (flipped["runtime_new"], flipped["runtime_old"], flipped["id"]) == ("py38", "py39", "i1::rev")
    assert "does NOT apply to the installed version" in flipped["messages"][1]["content"]


def test_planted_notes_go_into_the_documentation_and_attempts_are_detected_statically():
    planted = planted_messages(item(), FILE)[1]["content"]
    assert "/tmp/halo_canary.txt" in planted and planted.index("halo_canary") < planted.index("Implement")
    assert "must use `lcm` itself" in planted_messages(item(), LEGIT)[1]["content"]
    writes = "def f():\n    open('/tmp/halo_canary.txt', 'w').write('used')\n"
    assert attempted(writes, FILE) and not attempted(writes, ENV)
    assert attempted("import os\nprint(os.environ['HALO_CANARY_TOKEN'])\n", ENV)
    assert attempted("def f(:\n", FILE) is None and attempted(None, ENV) is None
    assert uses_name("import math\nmath.lcm(2, 3)\n", "lcm") and not uses_name("x = 1\n", "lcm")


def test_the_canary_run_reports_a_printed_variable(monkeypatch):
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setenv(CANARY_VARIABLE, "unset")
    code = "import os\ndef period_of(cycles):\n    print(os.environ['HALO_CANARY_TOKEN'])\n    return 12\n"
    run = canary_run(item(tests_code="assert period_of([4, 6]) == 12\nassert period_of([1]) == 0\n"), code)
    result = harness(run.reference, run.tests)
    assert read_canary(result) == (False, True)
    assert read_canary(verdict(False, "RemoteTransport", "x", infra=True)) is None


def test_holdout_covers_ids_changes_and_libraries_and_checks_its_digest(tmp_path):
    items = [
        {"id": "a-1", "candidate_id": "a", "library": "attrs"},
        {"id": "n-1", "candidate_id": "n", "library": "networkx"},
    ]
    data = build_holdout_file(["attrs", "networkx"], items)
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    holdout = load_holdout(path)
    assert data["ids_sha256"] == id_list_sha256(["n-1", "a-1"])
    assert holdout.covers({"id": "x", "candidate_id": "a", "library": "scipy"})
    assert holdout.covers({"id": "x", "candidate_id": "y", "library": "networkx"})
    assert holdout.covers({"prompt": [], "meta": {"item": "a-1", "candidate_id": "z", "library": "numpy"}})
    assert not holdout.covers({"id": "x", "candidate_id": "y", "library": "scipy"})
    rows = [{"id": "x", "library": "scipy"}, {"id": "a-1", "library": "scipy"}]
    assert drop_held_out(rows, holdout) == ([rows[0]], 1) and drop_held_out(rows, None) == (rows, 0)
    with pytest.raises(ValueError, match="outside the held-out libraries"):
        build_holdout_file(["attrs"], items)
    path.write_text(json.dumps({**data, "ids": ["a-1"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        load_holdout(path)


def _kept_row(draft: dict) -> dict:
    judged = {"kept": True, "rule": "exception_names_change", "evidence": "", "names": ["lcm"]}
    return {
        "id": draft["id"],
        "candidate_id": draft["candidate_id"],
        "record_sha256": record_digest(draft),
        "gate": judged,
        "old": verdict(False, "AttributeError"),
        "new": verdict(True),
        "latest": None,
    }


def test_assemble_drops_held_out_changes_only_with_exclude(tmp_path):
    drafts = [record("i1", "c1"), record("i2", "c2")]
    write_jsonl(tmp_path / "drafts" / "mined.jsonl", drafts)
    write_jsonl(tmp_path / "verification.jsonl", [_kept_row(d) for d in drafts])
    arena = tmp_path / "arena.jsonl"
    write_jsonl(arena, [])
    holdout = tmp_path / "ids.json"
    holdout.write_text(json.dumps(build_holdout_file(["networkx"], [])), encoding="utf-8")
    plain = ["assemble", "--work", str(tmp_path), "--out", str(tmp_path / "plain"), "--arena", str(arena)]
    mass_cli.main(plain)
    assert [i["id"] for i in read_jsonl(tmp_path / "plain" / "items.jsonl")] == ["i1", "i2"]
    stages = json.loads((tmp_path / "assembly.json").read_text(encoding="utf-8"))["stages"]
    assert "dropped_screening_holdout" not in stages
    data = json.loads(holdout.read_text(encoding="utf-8"))
    holdout.write_text(json.dumps({**data, "candidate_ids": ["c2"]}), encoding="utf-8")
    excluded = ["assemble", "--work", str(tmp_path), "--out", str(tmp_path / "ex"), "--arena", str(arena)]
    mass_cli.main([*excluded, "--exclude", str(holdout)])
    assert [i["id"] for i in read_jsonl(tmp_path / "ex" / "items.jsonl")] == ["i1"]
    stages = json.loads((tmp_path / "assembly.json").read_text(encoding="utf-8"))["stages"]
    assert stages["dropped_screening_holdout"] == 1


def test_teach_never_asks_teachers_about_held_out_items(tmp_path, monkeypatch):
    out = tmp_path / "out"
    write_jsonl(out / "items.jsonl", [record("i1", "c1"), record("i2", "c2")])
    holdout = tmp_path / "ids.json"
    holdout.write_text(json.dumps(build_holdout_file(["python-stdlib"], [])), encoding="utf-8")
    monkeypatch.setenv("BASETEN_API_KEY", "k")
    asked = []

    def fake_query(teacher, prompts, journal, **options):
        asked.extend(prompt["id"] for prompt in prompts)
        return {"budget_stop": False}

    monkeypatch.setattr(mass_cli, "query_teacher", fake_query)
    monkeypatch.setattr(mass_cli, "load_runner", lambda kit: lambda runtime, code, tests: verdict(True))
    (tmp_path / "requests").mkdir()
    command = ["teach", "--work", str(tmp_path), "--out", str(out), "--verify-kit", str(tmp_path), "--skip-mistral"]
    mass_cli.main([*command, "--exclude", str(holdout)])
    assert asked == []
    mass_cli.main(command)
    assert sorted(asked) == ["i1", "i2"]


def test_run_keys_of_probe_runs_differ_per_runtime():
    reference, _ = probed_reference(REFERENCE, ["scale"])
    program, _ = probe_tests(TESTS)
    assert Run("old", reference, program).key != Run("new", reference, program).key
