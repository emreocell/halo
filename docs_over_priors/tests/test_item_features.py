"""Opt-in item features: distractor changes, release-notes documentation and multi-step tasks."""

import dataclasses
import random

import pytest

from docs_over_priors.build.cli import parse_args
from docs_over_priors.build.conflict_filter import (
    ACCEPTED,
    DISTRACTOR_BROKEN,
    DISTRACTOR_PASSED,
    REFERENCE_FAILED,
    check_conflict,
)
from docs_over_priors.build.generation import build_row, generate_dataset, run_attempt
from docs_over_priors.build.splits import FAMILY_ORDER, attempt_seed, split_functions, split_pairs
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.catalog import distractor_changes as distractor_module
from docs_over_priors.catalog.distractor_changes import DEFAULT_CHANGE, DEPRECATION, NEW_KEYWORD
from docs_over_priors.catalog.item_options import DEFAULT_OPTIONS, RELEASE_NOTES, ItemOptions
from docs_over_priors.catalog.multi_step import COMPUTATIONS
from docs_over_priors.catalog.mutation import original_view
from docs_over_priors.catalog.plan import build_plan
from docs_over_priors.catalog.release_notes import MIGRATIONS, documented_change, render_release_notes
from docs_over_priors.harness.expectations import matches
from docs_over_priors.harness.scoring import score_code
from docs_over_priors.pool import POOL

DISTRACTORS = ItemOptions(distractor_changes=3)
RELEASE = ItemOptions(doc_style=RELEASE_NOTES)
MULTI = ItemOptions(multi_step=True)
COMBINED = ItemOptions(3, RELEASE_NOTES, True)
TRAIN_FAMILIES = ("rename", "arg_order", "default_flip", "return_shape", "index_base")


def items(options: ItemOptions, count: int, difficulty: int = 3, split: str = "train"):
    """The first `count` generated (not yet filtered) items of the train families, cycling through them."""
    found = []
    for attempt in range(200):
        family = TRAIN_FAMILIES[attempt % len(TRAIN_FAMILIES)]
        seed = attempt_seed(split, 5, FAMILY_ORDER.index(family), attempt // len(TRAIN_FAMILIES))
        function = random.Random(f"select-{seed}").choice(split_functions(family, split))
        try:
            item = generate_item(FAMILIES[family], function, seed, difficulty, split_pairs(split), "module", options)
        except ValueError:
            continue
        found.append((family, function, seed, item))
        if len(found) == count:
            return found
    raise AssertionError(f"only {len(found)} items generated")


def rendered_name(change, item) -> str:
    """The name the mutated twin documents the changed function under."""
    for step in item.mutated.meta["steps"]:
        if step["function"] == change["function"] and "new_name" in step["details"]:
            return step["details"]["new_name"]
    return change["function"]


def test_options_validate_their_values():
    with pytest.raises(ValueError, match="between 0 and 3"):
        ItemOptions(distractor_changes=4)
    with pytest.raises(ValueError, match="unknown doc style"):
        ItemOptions(doc_style="sphinx")
    assert DEFAULT_OPTIONS.is_default and DEFAULT_OPTIONS.id_suffix() == ""
    assert COMBINED.id_suffix() == "-x3-rn-ms"


def test_cli_flags_build_options_and_refuse_other_presentations():
    base = ["--split", "train", "--n", "1", "--out", "x.jsonl"]
    assert parse_args(base).options == DEFAULT_OPTIONS
    flags = ["--distractors", "3", "--doc-style", "release_notes", "--multi-step"]
    assert parse_args([*base, *flags]).options == COMBINED
    for presentation in ("in_place", "mixed"):
        with pytest.raises(SystemExit):
            parse_args([*base, "--distractors", "1", "--presentation", presentation])
    with pytest.raises(SystemExit):
        parse_args([*base, "--distractors", "4"])


def test_default_options_leave_items_unchanged():
    for family, function, seed, item in items(DEFAULT_OPTIONS, 5):
        assert item == generate_item(FAMILIES[family], function, seed, 3, split_pairs("train"))
        assert "features" not in item.mutated.meta
        assert item.mutated.misapplied_solutions == () and item.mutated.followed_solution == ""


def test_distractor_changes_never_change_the_plan_or_the_tests():
    for family, function, seed, item in items(DISTRACTORS, 10):
        plain = generate_item(FAMILIES[family], function, seed, 3, split_pairs("train"))
        assert item.mutated.tests == plain.mutated.tests
        assert item.control.tests == plain.control.tests
        assert item.mutated.reference_solution == plain.mutated.reference_solution
        assert item.mutated.naive_solution == plain.mutated.naive_solution
        assert item.mutated.meta["steps"] == plain.mutated.meta["steps"]
        assert item.mutated.doc != plain.mutated.doc
        assert len(item.mutated.meta["distractor_changes"]) == 3


def test_distractor_changes_are_documented_and_implemented():
    kinds = set()
    for _, _, _, item in items(DISTRACTORS, 15):
        changes = item.mutated.meta["distractor_changes"]
        assert item.mutated.meta["band"], "distractor changes always come with a changelog"
        for step in item.mutated.meta["steps"]:
            assert step["function"] in item.mutated.shim_source
        for change in changes:
            kinds.add(change["kind"])
            for twin, name in ((item.mutated, rendered_name(change, item)), (item.control, change["function"])):
                assert f"`{name}`" in twin.doc
                if change["kind"] == NEW_KEYWORD:
                    assert f", {change['keyword']}=" in twin.shim_source
                    assert f"`{change['keyword']}`" in twin.doc
                if change["kind"] == DEPRECATION:
                    assert f"\n{change['alias']} = " in twin.shim_source
                    assert f"`{change['alias']}`" in twin.doc
                if change["kind"] == DEFAULT_CHANGE:
                    assert not change["used"]
                    assert f"`{change['param']}`" in twin.doc
        assert any(change["used"] for change in changes) == bool(item.mutated.followed_solution), (
            "a change to a called function comes with the solution that follows it"
        )
    assert kinds == {NEW_KEYWORD, DEPRECATION, DEFAULT_CHANGE}


def first_item_with(options: ItemOptions, kind: str, used: bool = True):
    for family, function, seed, item in items(options, 30):
        if any(
            change["kind"] == kind and change["used"] == used for change in item.mutated.meta["distractor_changes"]
        ):
            return family, function, seed, item
    raise AssertionError(f"no item with a {'used' if used else 'unused'} {kind} change")


def test_filter_accepts_an_item_whose_distractors_hold():
    _, _, _, item = first_item_with(DISTRACTORS, NEW_KEYWORD)
    assert item.mutated.misapplied_solutions
    verdict = check_conflict(item)
    assert verdict.reason in (ACCEPTED, DISTRACTOR_PASSED), verdict
    followed = score_code(item.mutated.followed_solution, item.mutated.shim_source, item.mutated.tests)
    assert followed.passed, "following a distractor change is never wrong"


def test_a_distractor_that_changes_the_tested_behaviour_fails_the_reference(monkeypatch):
    """A keyword whose default no longer keeps the previous result breaks the documented call the task makes."""
    broken = tuple(
        dataclasses.replace(keyword, line=keyword.line.split(" if ")[0].replace("offset", "1").replace("limit]", "0]"))
        if keyword.param.name != "reverse"
        else dataclasses.replace(keyword, line="return result[::-1]")
        for keyword in distractor_module.KEYWORDS
    )
    family, function, seed, healthy = first_item_with(DISTRACTORS, NEW_KEYWORD)
    monkeypatch.setattr(distractor_module, "KEYWORDS", broken)
    item = generate_item(FAMILIES[family], function, seed, 3, split_pairs("train"), "module", DISTRACTORS)
    assert item.mutated.tests == healthy.mutated.tests
    assert item.mutated.shim_source != healthy.mutated.shim_source
    assert check_conflict(item).reason == REFERENCE_FAILED


def test_filter_rejects_a_misapplied_distractor_that_passes_and_a_broken_one():
    _, _, _, item = first_item_with(DISTRACTORS, NEW_KEYWORD)
    passing = dataclasses.replace(item.mutated, misapplied_solutions=(item.mutated.reference_solution,))
    assert check_conflict(dataclasses.replace(item, mutated=passing)).reason == DISTRACTOR_PASSED
    broken = dataclasses.replace(item.mutated, followed_solution=item.mutated.naive_solution)
    assert check_conflict(dataclasses.replace(item, mutated=broken)).reason == DISTRACTOR_BROKEN


def test_misapplied_solutions_pass_the_new_argument_to_the_called_function():
    _, _, _, item = first_item_with(DISTRACTORS, NEW_KEYWORD)
    used = [c for c in item.mutated.meta["distractor_changes"] if c["used"] and c["kind"] == NEW_KEYWORD]
    assert len(item.mutated.misapplied_solutions) == len(used)
    for change, solution in zip(used, item.mutated.misapplied_solutions, strict=True):
        assert f"{change['keyword']}=" in solution
        assert f"{change['keyword']}=" not in item.mutated.reference_solution
        assert not score_code(solution, item.mutated.shim_source, item.mutated.tests).passed


def test_release_notes_keep_the_plan_and_list_each_step_under_its_version():
    for family, function, seed, item in items(RELEASE, 10):
        mutated, control = item.mutated, item.control
        plain = generate_item(FAMILIES[family], function, seed, 3, split_pairs("train"))
        assert (mutated.tests, mutated.reference_solution) == (plain.mutated.tests, plain.mutated.reference_solution)
        assert mutated.meta["doc_style"] == RELEASE_NOTES and mutated.meta["band"]
        assert mutated.meta["entry_style"] == plain.mutated.meta["doc_style"]
        version = mutated.doc.split()[1]
        release = ".".join(version.split(".")[:2])
        assert mutated.doc.startswith(f"lib_api {version} release notes")
        assert f"What's new in {version}" in mutated.doc and "Function reference" in mutated.doc
        entries = [line for line in mutated.doc.splitlines() if line.startswith(("Changed in", "Removed in"))]
        assert len(entries) == len(mutated.meta["steps"])
        assert all(line.split(": ", 1)[0].endswith(f"version {release}") for line in entries)
        assert "No signature or behavior of the functions documented below changed." in control.doc
        assert not any(line.startswith(("Changed in", "Removed in")) for line in control.doc.splitlines())


@pytest.mark.parametrize("family_name", FAMILY_ORDER)
def test_release_notes_carry_the_real_changelog_and_signature_of_each_family(family_name):
    """Difficulty 1 always opens the plain doc with a changelog band, which holds the real changes verbatim."""
    function = split_functions(family_name, "eval")[0]
    for seed in range(1_000_500_000, 1_000_500_040):
        try:
            item = generate_item(FAMILIES[family_name], function, seed, 1, split_pairs("eval"), "module", RELEASE)
        except ValueError:
            continue
        break
    plain = generate_item(FAMILIES[family_name], function, seed, 1, split_pairs("eval"))
    bullets = [line[4:] for line in plain.mutated.doc.splitlines() if line.startswith("  * ")]
    real = [bullet for bullet in bullets if bullet not in plain.control.doc]
    assert len(real) == len(plain.mutated.meta["steps"])
    for bullet in real:
        assert bullet in item.mutated.doc, "the release notes omit the real change"
        assert bullet not in item.control.doc
    primary = item.mutated.meta["mutation"]
    if "new_name" in primary:
        assert f"New signature: lib_api.{primary['new_name']}(" in item.mutated.doc
    assert item.mutated.tests == plain.mutated.tests


def test_migration_notes_cover_exactly_the_families():
    assert set(MIGRATIONS) == set(FAMILIES)


@pytest.mark.parametrize(("family_name", "removed"), (("rename", True), ("arg_order", True), ("default_flip", False)))
def test_old_signatures_are_marked_removed_only_when_they_no_longer_work(family_name, removed):
    """An old signature that differs only in a default still accepts that argument, so it is not 'removed'."""
    function = next(f for f in POOL if FAMILIES[family_name].is_eligible(f) and len(f.required_params) >= 2)
    step = None
    for seed in range(40):
        plan = build_plan(FAMILIES[family_name], function, random.Random(seed), 1, None)
        step = next(step for step in plan.steps if step.function.name == function.name)
        change = documented_change(step, step.mutation.view, random.Random(seed))
        if change.old_signature:
            break
    assert change.old_signature == f"lib_api.{function.name}({original_view(function).signature()})"
    assert change.old_removed is removed
    doc = render_release_notes([], [change], "4.3.0", "api_reference", random.Random(0))
    status = "deprecated, removed in 4.3" if removed else "before 4.3"
    assert f"    Old signature ({status}): {change.old_signature}" in doc
    assert f"Changed in version 4.3: {step.mutation.changelog}" in doc


@pytest.mark.parametrize("computation", COMPUTATIONS, ids=lambda computation: computation.name)
def test_computation_code_and_host_side_agree(computation):
    samples = {
        "weighted_sum": [[3, -1, 4], (2.5, 0.5), [7, 7]],
        "differences": [[3, -1, 4], (2.5, 0.5, 9.0)],
        "flatten": [[[1, 2], (3,), []], [(1, "a"), (2, "b")]],
        "join": [["a", "bc"], ("x",)],
        "count_true": [[True, False, True], (False, False)],
    }[computation.name]
    for value in samples:
        assert computation.applies(value)
        namespace = {"value": value}
        exec(f"answer = {computation.code.format(value='value')}", namespace)
        assert matches(namespace["answer"], computation.compute(value))
    assert not computation.applies(3)


def test_multi_step_items_wrap_the_documented_call_and_check_the_final_value():
    shapes = set()
    for family, function, seed, item in items(MULTI, 12):
        mutated = item.mutated
        step = mutated.meta["multi_step"]
        shapes.add((step["loop"], step["computation"] is not None))
        for solution in (mutated.reference_solution, mutated.naive_solution, item.control.reference_solution):
            assert "def solve_one(" in solution and "\ndef solve(" in solution
        if step["loop"]:
            assert "outputs = [solve_one(" in mutated.reference_solution
            assert all(len(case["args"]) == 1 for case in mutated.tests["cases"])
        plain = generate_item(FAMILIES[family], function, seed, 3, split_pairs("train"))
        assert mutated.tests != plain.mutated.tests
        assert mutated.meta["separating_cases"] >= 1
    assert (True, False) in shapes and any(computes for _, computes in shapes)


def test_naive_answers_fail_accepted_multi_step_items():
    checked = 0
    for family in TRAIN_FAMILIES:
        for attempt_index in range(4):
            seed = attempt_seed("train", 6, FAMILY_ORDER.index(family), attempt_index)
            attempt = run_attempt(family, "train", seed, 3, False, "module", "stdlib", MULTI)
            if not attempt.verdict.accepted:
                continue
            mutated = attempt.item.mutated
            assert score_code(mutated.reference_solution, mutated.shim_source, mutated.tests).passed
            assert not score_code(mutated.naive_solution, mutated.shim_source, mutated.tests).passed
            original = attempt.item.control
            assert not score_code(original.reference_solution, original.shim_source, mutated.tests).passed
            checked += 1
            break
    assert checked >= 4


def test_combined_rows_carry_every_feature_and_their_own_ids():
    rows, stats = generate_dataset("train", 5, 4, workers=8, difficulty=3, controls=True, options=COMBINED)
    mutated = [row for row in rows if not row["control"]]
    assert len(mutated) == 5
    for row in mutated:
        assert row["id"].endswith("-x3-rn-ms")
        assert row["meta"]["features"] == {"distractor_changes": 3, "doc_style": RELEASE_NOTES, "multi_step": True}
        assert row["doc"].startswith("lib_api ") and " release notes" in row["doc"].splitlines()[0]
        assert row["meta"]["multi_step"] is not None and len(row["meta"]["distractor_changes"]) == 3
    for row in rows:
        if row["control"]:
            assert row["id"].endswith("-x3-rn-ms-control")
    assert sum(family.accepted for family in stats.values()) == 5
    with pytest.raises(ValueError, match="module presentation"):
        generate_dataset("train", 1, 0, workers=1, presentation="in_place", options=COMBINED)


def test_featured_rows_keep_the_default_row_fields():
    family = "rename"
    seed = attempt_seed("train", 0, FAMILY_ORDER.index(family), 0)
    attempt = run_attempt(family, "train", seed, 3, False, "module", "stdlib", DISTRACTORS)
    assert attempt.verdict.accepted, attempt.verdict
    row = build_row(family, "train", attempt, 3, DISTRACTORS)
    plain = build_row(family, "train", run_attempt(family, "train", seed, 3, False), 3)
    assert set(row) == set(plain)
    assert row["id"] == plain["id"] + "-x3"
