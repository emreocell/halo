import random

import pytest

from docs_over_priors.build.conflict_filter import CONSTANT_EXPECTED, TRIVIAL_PASSED, check_conflict, check_degenerate
from docs_over_priors.build.degenerate import find_constant_answer, find_trivial_passer
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.catalog.plan import DOMAIN, LIBRARY, Pick, assemble, build_plan, library_options
from docs_over_priors.catalog.stages import STAGE_BY_FUNCTION
from docs_over_priors.harness.expectations import Case, Suite, suite_from_data, suite_to_data
from docs_over_priors.harness.scoring import score_code
from docs_over_priors.pool import POOL_BY_NAME


def suite_of(expected: list, args: list | None = None) -> dict:
    args = args if args is not None else [(index, index + 1) for index in range(len(expected))]
    cases = tuple(Case(tuple(arguments), value) for arguments, value in zip(args, expected, strict=True))
    return suite_to_data(Suite(cases))


def rotate_then_flipped_prod() -> tuple:
    """The plan of the report: rename/rotate, then default_flip/prod as the library step."""
    picks = [
        Pick(FAMILIES["rename"], POOL_BY_NAME["rotate"], STAGE_BY_FUNCTION["rotate"], DOMAIN),
        Pick(FAMILIES["default_flip"], POOL_BY_NAME["prod"], STAGE_BY_FUNCTION["prod"], LIBRARY),
    ]
    mutations = [pick.family.mutate(pick.function, random.Random(index)) for index, pick in enumerate(picks)]
    return assemble(picks, mutations)


def test_a_flipped_prod_start_is_never_planned_as_the_library_step():
    options = {(family.name, function.name) for family, function in library_options(None, set())}
    assert ("default_flip", "prod") not in options
    for seed in range(300):
        plan = build_plan(FAMILIES["rename"], POOL_BY_NAME["rotate"], random.Random(seed), 2, None)
        library = plan.library_step
        assert (library.family.name, library.function.name) != ("default_flip", "prod"), seed


def test_the_reported_plan_is_degenerate_and_the_filter_rejects_it(monkeypatch):
    plan = rotate_then_flipped_prod()
    monkeypatch.setattr("docs_over_priors.catalog.generate.build_plan", lambda *args, **kwargs: plan)
    item = generate_item(FAMILIES["rename"], POOL_BY_NAME["rotate"], 1)
    assert {case["expected"] for case in item.mutated.tests["cases"]} == {0}
    assert score_code("def solve(*args):\n    return 0\n", item.mutated.shim_source, item.mutated.tests).passed
    verdict = check_conflict(item)
    assert not verdict.accepted
    assert verdict.reason == CONSTANT_EXPECTED


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("return 0", 0),
        ("return 1", 1),
        ("return None", None),
        ("return []", []),
        ("return ()", ()),
        ("return {}", {}),
        ("return ''", ""),
        ("return True", True),
        ("return False", False),
    ],
)
def test_battery_names_a_constant_candidate_by_its_exact_type(label, value):
    suite = suite_of([value] * 6)
    from_data = check_degenerate(suite)
    assert from_data is not None and from_data.reason == CONSTANT_EXPECTED
    assert find_trivial_passer(suite_from_data(suite)) == label


@pytest.mark.parametrize(
    ("label", "args"),
    [
        ("return the first argument", [(index, 9) for index in range(6)]),
        ("return the last argument", [(9, index) for index in range(6)]),
    ],
)
def test_battery_catches_an_argument_echo(label, args):
    column = 0 if "first" in label else 1
    tests = suite_of([arguments[column] for arguments in args], args)
    assert find_constant_answer(suite_from_data(tests)) == ""
    verdict = check_degenerate(tests)
    assert verdict is not None
    assert (verdict.reason, verdict.detail) == (TRIVIAL_PASSED, label)


def test_battery_leaves_a_discriminating_suite_alone():
    args = [(index, 2 * index + 1) for index in range(6)]
    assert check_degenerate(suite_of([[a, b] for a, b in args][::-1], args)) is None
