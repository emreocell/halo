"""The two-seed view of `queue report --seeds`: rates per seed, replica pairing by training file, mean and spread."""

import json

import pytest

from docs_over_priors.anywhere import cli
from docs_over_priors.anywhere.candidates import ManifestError, load_manifest
from docs_over_priors.anywhere.seed_replicas import arena_rates, find_replicas, seed_view
from docs_over_priors.tests import test_candidate_queue as queue_tests
from docs_over_priors.tests.test_candidate_queue import entry

workspace, plan = queue_tests.workspace, queue_tests.plan


def arena(item: str, sample: int, new: bool, upass: bool, *, condition="documented", stale_unrun=False) -> dict:
    return {"benchmark": "code_update_arena", "id": item, "condition": condition, "sample": sample,
            "new_all": new, "upass": upass, "stale_unrun": stale_unrun}  # fmt: skip


def test_rates_average_per_item_and_hedged_is_a_new_pass_without_upass():
    rows = [
        arena("i1", 0, True, True),
        arena("i1", 1, True, False),  # hedged: the stale API passes too
        arena("i1", 2, False, False),
        arena("i2", 0, True, False, stale_unrun=True),  # undecided: counts for pass only
        arena("i2", 1, True, False),
        arena("i1", 0, True, False, condition="undocumented"),
        arena("i2", 0, False, False, condition="undocumented"),
        {"benchmark": "humaneval", "id": "h", "passed": True},
    ]
    rates = arena_rates(rows)
    assert rates["items"] == 2
    assert rates["pass"] == pytest.approx((2 / 3 + 1) / 2)
    assert rates["upass"] == pytest.approx((1 / 3 + 0) / 2)
    assert rates["hedged"] == pytest.approx((1 / 3 + 1) / 2)
    assert rates["undocumented_pass"] == pytest.approx(0.5)
    assert arena_rates([{"benchmark": "humaneval", "id": "h"}]) is None


def seeded(plan, name, role="candidate", *, seed=None, file="c2", **model):
    """Add a queue result for `name`, trained on `file` with `seed`."""
    plan["add"](name, role, **model)
    raw = plan["raw"]
    raw["candidates"][-1] = entry(plan["files"][file], name, role, seed=seed)
    plan["manifest"].write_text(json.dumps(raw), encoding="utf-8")


def test_a_replica_is_a_control_on_the_same_training_file_with_another_seed(plan):
    seeded(plan, "rc", dev=20, test=18)
    seeded(plan, "rc-s43", "control", seed=43, dev=10, test=8)
    seeded(plan, "rc-same-seed", "control", dev=10, test=8)
    seeded(plan, "other-s43", "control", seed=43, file="r", dev=10, test=8)
    seeded(plan, "plan", file="a", dev=10, test=8)
    groups = find_replicas(load_manifest(plan["manifest"]))
    assert [(group.candidate.name, [c.name for c in group.controls]) for group in groups] == [("rc", ["rc-s43"])]


def test_one_control_cannot_replicate_two_entries(plan):
    seeded(plan, "rc", dev=20, test=18)
    seeded(plan, "rc-twin", seed=7, dev=20, test=18)
    seeded(plan, "rc-s43", "control", seed=43, dev=10, test=8)
    with pytest.raises(ManifestError, match="replicates both"):
        find_replicas(load_manifest(plan["manifest"]))


def test_the_view_gives_each_seed_then_mean_and_spread_and_names_pending_seeds(plan):
    seeded(plan, "rc", dev=30, test=30)
    seeded(plan, "rc-s43", "control", seed=43, dev=18, test=12)
    seeded(plan, "big", file="r", dev=10, test=10)
    plan["raw"]["candidates"].append(entry(plan["files"]["r"], "big-s43", "control", seed=43))
    plan["manifest"].write_text(json.dumps(plan["raw"]), encoding="utf-8")
    view = seed_view(load_manifest(plan["manifest"]), plan["results"])
    first, second = view["groups"]
    samples = 3 * 20  # three documented samples on each of the 20 items; rc passes 30 DEV + all 24 TEST
    assert [seed["rates"]["upass"] for seed in first["seeds"]] == pytest.approx([54 / samples, 30 / samples])
    assert first["upass"]["mean"] == pytest.approx(42 / samples)
    assert first["upass"]["spread"] == pytest.approx(24 / samples)
    assert first["hedged"] == {"mean": 0.0, "spread": 0.0}
    assert second["pending"] == ["big-s43"] and "upass" not in second
    assert view["base"]["upass"] == pytest.approx(20 / samples)


def test_report_shows_the_view_only_with_seeds(plan):
    seeded(plan, "rc", dev=30, test=30)
    seeded(plan, "rc-s43", "control", seed=43, dev=18, test=12)
    argv = ["queue", "report", "--manifest", str(plan["manifest"]), "--results-dir", str(plan["results"])]
    argv += ["--resamples", "200"]
    lines: list[str] = []
    assert cli.main(argv, say=lines.append) == 0
    assert "Two-seed view" not in "\n".join(lines) and not (plan["results"] / "seed_view.json").exists()
    lines.clear()
    assert cli.main([*argv, "--seeds"], say=lines.append) == 0
    text = "\n".join(lines)
    assert "Two-seed view" in text and "mean of 2 seeds" in text and "RC-S43" in text
    saved = json.loads((plan["results"] / "seed_view.json").read_text())
    assert saved["groups"][0]["candidate"] == "rc"
