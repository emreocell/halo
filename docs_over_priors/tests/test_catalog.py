import inspect
import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor

import pytest

from docs_over_priors.build.conflict_filter import ACCEPTED, REFERENCE_FAILED, check_conflict, check_control
from docs_over_priors.catalog import FAMILIES, LEVELS, generate_item
from docs_over_priors.catalog.hidden_tests import CASES_PER_ITEM
from docs_over_priors.catalog.plan import DOMAIN, LIBRARY, PARALLEL, PIPELINE, Pick, assemble, build_plan
from docs_over_priors.catalog.stages import STAGE_BY_FUNCTION
from docs_over_priors.harness.expectations import suite_from_data
from docs_over_priors.pool import POOL, POOL_BY_NAME
from docs_over_priors.tests.golden_files import sha256_json

PAIRS = [(family, function.name) for family in FAMILIES for function in POOL if FAMILIES[family].is_eligible(function)]
SEEDS = (101, 102, 103, 104)


def pair_id(pair: tuple[str, str]) -> str:
    return f"{pair[0]}-{pair[1]}"


def first_item(pair: tuple[str, str], difficulty: int = 2):
    """The first seed whose case generators supply enough valid cases; rare draws do not."""
    family, function = pair
    for seed in SEEDS:
        try:
            return generate_item(FAMILIES[family], POOL_BY_NAME[function], seed, difficulty)
        except ValueError:
            continue
    raise AssertionError(f"no seed of {SEEDS} generates {pair}")


def generated_items(family, function, difficulty: int, count: int) -> list:
    """The first `count` seeds that generate; a rare draw lacks enough valid cases and is skipped."""
    found = []
    for seed in range(count * 3):
        try:
            found.append(generate_item(family, function, seed, difficulty))
        except ValueError:
            continue
        if len(found) == count:
            return found
    raise AssertionError(f"only {len(found)} of {count} items generated")


def task_of(parts) -> str:
    """The request paragraph of the user message: everything after the documentation."""
    return parts.prompt[1]["content"].split(parts.doc, 1)[1]


def load_shim(shim_source: str) -> dict:
    namespace: dict = {}
    exec(compile(shim_source, "<shim>", "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def items() -> dict:
    return {pair: first_item(pair) for pair in PAIRS}


@pytest.fixture(scope="module")
def verdicts(items) -> dict:
    with ThreadPoolExecutor(max_workers=8) as executor:
        return dict(zip(items, executor.map(check_conflict, items.values()), strict=True))


def test_every_family_has_eligible_functions():
    assert {family for family, _ in PAIRS} == set(FAMILIES)


@pytest.mark.parametrize("pair", PAIRS, ids=pair_id)
def test_reference_passes_in_the_sandbox(pair, verdicts):
    assert verdicts[pair].reason != REFERENCE_FAILED, verdicts[pair]


def test_naive_and_original_behaviour_solutions_almost_always_fail(verdicts):
    accepted = sum(verdict.reason == ACCEPTED for verdict in verdicts.values())
    assert accepted >= 0.9 * len(verdicts), {pair: v.reason for pair, v in verdicts.items() if v.reason != ACCEPTED}


def test_control_twins_are_solvable(items):
    sample = list(items.values())[::5]
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(check_control, sample))
    assert all(result.accepted or result.reason == "control_unavailable" for result in results), results
    assert sum(result.accepted for result in results) >= 0.9 * len(results)


@pytest.mark.parametrize("pair", PAIRS, ids=pair_id)
def test_generation_is_deterministic(pair):
    family, function = FAMILIES[pair[0]], POOL_BY_NAME[pair[1]]
    seed = next(seed for seed in SEEDS if _generates(family, function, seed))
    assert generate_item(family, function, seed) == generate_item(family, function, seed)


KNOWN_ITEMS = {
    ("rename", "batched", 3): ("516ffb8a3852", "7bfbfe1eec16", "8019ca817cd8", "6cc45205401f"),
    ("arg_order", "nlargest", 4): ("6caf34bc23e6", "a38a2116c1b3", "1c31ece55932", "ab8795596eb6"),
    ("default_flip", "linear_regression", 6): ("38ce1f948ed2", "e4920813c2bd", "107bf864ea77", "f52faaa0ffd5"),
    ("deprecate_replace", "comb", 2): ("ce392c1ed3e8", "9ce7dd4a8883", "f7aa1ba1c458", "e78270706019"),
}


@pytest.mark.parametrize("known", KNOWN_ITEMS, ids=lambda known: "-".join(map(str, known)))
def test_known_items_keep_their_exact_fields(known):
    family, function, seed = known
    item = generate_item(FAMILIES[family], POOL_BY_NAME[function], seed)
    mutated = item.mutated
    actual = (
        sha256_json([mutated.doc, mutated.prompt])[:12],
        sha256_json([mutated.shim_source, mutated.tests])[:12],
        sha256_json(mutated.meta)[:12],
        sha256_json([item.control.doc, item.control.shim_source, item.control.tests])[:12],
    )
    assert actual == KNOWN_ITEMS[known], "doc and prompt, shim and tests, meta, control twin"


def test_a_known_chained_item_has_exactly_these_steps_and_solutions():
    item = generate_item(FAMILIES["rename"], POOL_BY_NAME["batched"], 3)
    mutated, control = item.mutated, item.control
    assert mutated.meta["mutation"] == {"old_name": "batched", "new_name": "split_groups"}
    assert [(step["family"], step["function"], step["mode"]) for step in mutated.meta["steps"]] == [
        ("rename", "batched", DOMAIN),
        ("semantic_tweak", "pairwise", LIBRARY),
    ]
    assert mutated.meta["doc_chars"] == 2289
    body = "def solve(iterable, n, iterable_2):\n    main = lib_api.{}(iterable, n)\n"
    tail = "    check = lib_api.pairwise(iterable_2)\n    return (main, check)\n"
    header = "import lib_api\n\n\n"
    assert mutated.reference_solution == header + body.format("split_groups") + tail
    assert mutated.naive_solution == header + body.format("batched") + tail
    assert control.reference_solution == mutated.naive_solution
    assert mutated.tests["cases"][0] == {
        "args": [[38, 49, 58, -13, 54, 34, 59, 2], 4, [3, 0, 28]],
        "expected": {
            "tuple": [
                [{"tuple": [38, 49, 58, -13]}, {"tuple": [54, 34, 59, 2]}],
                [{"tuple": [3, 0]}, {"tuple": [0, 28]}, {"tuple": [28, 3]}],
            ]
        },
    }


def _generates(family, function, seed) -> bool:
    try:
        generate_item(family, function, seed)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("pair", PAIRS, ids=pair_id)
def test_doc_does_not_leak_the_solution(pair, items):
    mutated = items[pair].mutated
    for line in mutated.reference_solution.splitlines()[4:]:
        assert line.strip() not in mutated.doc
    assert "solve" not in mutated.doc


@pytest.mark.parametrize("pair", PAIRS, ids=pair_id)
def test_prompt_carries_doc_task_and_answer_format(pair, items):
    parts = items[pair].mutated
    system, user = parts.prompt
    assert system["role"] == "system"
    assert user["role"] == "user"
    assert parts.doc in user["content"]
    assert "import lib_api" in user["content"]
    assert "```python" in user["content"]
    assert parts.meta["doc_chars"] == len(parts.doc)


@pytest.mark.parametrize("pair", PAIRS, ids=pair_id)
def test_tests_are_json_data_with_distinct_cases(pair, items):
    tests = items[pair].mutated.tests
    assert json.loads(json.dumps(tests)) == tests
    suite = suite_from_data(tests)
    assert len(suite.cases) == CASES_PER_ITEM
    assert len({repr(case.args) for case in suite.cases}) == CASES_PER_ITEM


@pytest.mark.parametrize("pair", PAIRS, ids=pair_id)
def test_every_item_ends_in_a_behaviour_changing_library_step(pair, items):
    meta = items[pair].mutated.meta
    library = meta["steps"][-1]
    assert library["mode"] == LIBRARY
    assert FAMILIES[library["family"]].changes_behaviour
    assert all(step["mode"] != LIBRARY for step in meta["steps"][:-1])
    assert meta["separating_cases"] >= 1


def test_domain_steps_after_the_first_consume_the_previous_result():
    for seed in range(40):
        plan = build_plan(FAMILIES["arg_order"], POOL_BY_NAME["insort"], random.Random(seed), 3, None)
        for index, step in enumerate(plan.domain_steps):
            assert (step.carried is not None) == (index > 0), (seed, index)
            if step.carried is not None:
                assert step.binding[step.carried] == plan.steps[index - 1].target
        assert (plan.library_step.carried is not None) == (plan.layout == PIPELINE)


def test_both_layouts_occur_and_a_parallel_item_returns_a_pair(items):
    layouts = {item.mutated.meta["layout"] for item in items.values()}
    assert layouts == {PIPELINE, PARALLEL}
    for item in items.values():
        if item.mutated.meta["layout"] == PARALLEL:
            assert item.mutated.reference_solution.rstrip().endswith("return (main, check)")
            assert all(type(case.expected) is tuple for case in suite_from_data(item.mutated.tests).cases)


@pytest.mark.parametrize("pair", PAIRS[::7], ids=pair_id)
def test_control_twin_keeps_task_and_inputs_but_documents_the_original_api(pair, items):
    mutated, control = items[pair].mutated, items[pair].control
    assert task_of(mutated) == task_of(control)
    if control.tests is not None:
        mutated_args = [case.args for case in suite_from_data(mutated.tests).cases]
        assert mutated_args == [case.args for case in suite_from_data(control.tests).cases]
    shim = load_shim(control.shim_source)
    for step in mutated.meta["steps"]:
        assert step["function"] in shim
        assert f"lib_api.{step['function']}(" in control.doc or f"{step['function']}(" in control.doc


def test_rename_exposes_only_the_new_name():
    function = POOL_BY_NAME["batched"]
    item = generate_item(FAMILIES["rename"], function, 3)
    new_name = item.mutated.meta["mutation"]["new_name"]
    assert new_name in function.aliases
    shim = load_shim(item.mutated.shim_source)
    assert new_name in shim
    assert function.name not in shim
    assert f"lib_api.{function.name}(" in item.mutated.naive_solution
    assert f"lib_api.{new_name}(" in item.mutated.reference_solution


def test_arg_order_shim_follows_the_documented_order():
    item = generate_item(FAMILIES["arg_order"], POOL_BY_NAME["nlargest"], 4)
    assert item.mutated.meta["mutation"] == {"old_order": "n, iterable", "new_order": "iterable, n"}
    assert "nlargest(iterable, n)" in item.mutated.doc
    assert list(inspect.signature(load_shim(item.mutated.shim_source)["nlargest"]).parameters)[:2] == ["iterable", "n"]


def test_default_flip_shim_default_matches_the_doc():
    item = generate_item(FAMILIES["default_flip"], POOL_BY_NAME["linear_regression"], 6)
    assert item.mutated.meta["mutation"] == {"param": "proportional", "old_default": "False", "new_default": "True"}
    assert "proportional=True" in item.mutated.doc
    default = inspect.signature(load_shim(item.mutated.shim_source)["linear_regression"]).parameters["proportional"]
    assert default.default is True
    assert "proportional=False" in item.mutated.reference_solution


def test_deprecate_replace_makes_later_parameters_keyword_only():
    item = generate_item(FAMILIES["deprecate_replace"], POOL_BY_NAME["comb"], 2)
    new_name = item.mutated.meta["mutation"]["new_name"]
    parameters = list(inspect.signature(load_shim(item.mutated.shim_source)[new_name]).parameters.values())
    assert parameters[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert all(param.kind is inspect.Parameter.KEYWORD_ONLY for param in parameters[1:])


def test_most_common_documents_its_tie_rule_wherever_it_appears():
    for seed in range(30):
        item = generate_item(FAMILIES["default_flip"], POOL_BY_NAME["most_common"], seed)
        assert "equal counts keep the order in which they first appear" in item.mutated.doc


def test_distractors_are_documented_and_present_in_the_shim():
    counts = set()
    for seed in range(20):
        item = generate_item(FAMILIES["rename"], POOL_BY_NAME["pairwise"], seed, 2)
        shim = load_shim(item.mutated.shim_source)
        for name in item.mutated.meta["distractors"]:
            assert name in shim
            assert name in item.mutated.doc
        counts.add(len(item.mutated.meta["distractors"]))
    assert counts == {3, 4}


def test_higher_levels_mean_longer_docs_and_no_changelog_band():
    lengths = {}
    for level in LEVELS:
        items = generated_items(FAMILIES["default_flip"], POOL_BY_NAME["wrap"], level, count=12)
        lengths[level] = statistics.median(item.mutated.meta["doc_chars"] for item in items)
        bands = {item.mutated.meta["band"] for item in items}
        assert bands == ({True} if level == 1 else {False} if level >= 3 else {True, False})
    assert lengths[1] < lengths[2] <= lengths[4]
    assert lengths[1] >= 1800


def test_family_novelty_counts_every_step_not_only_the_primary_family(monkeypatch):
    picks = [
        Pick(FAMILIES["rename"], POOL_BY_NAME["rotate"], STAGE_BY_FUNCTION["rotate"], DOMAIN),
        Pick(FAMILIES["semantic_tweak"], POOL_BY_NAME["pairwise"], STAGE_BY_FUNCTION["pairwise"], LIBRARY),
    ]
    plan = assemble(picks, [pick.family.mutate(pick.function, random.Random(0)) for pick in picks])
    monkeypatch.setattr("docs_over_priors.catalog.generate.build_plan", lambda *args, **kwargs: plan)
    meta = generate_item(FAMILIES["rename"], POOL_BY_NAME["rotate"], 1).mutated.meta
    assert [step["family"] for step in meta["steps"]] == ["rename", "semantic_tweak"]
    assert meta["primary_family_seen"] is True
    assert meta["family_seen"] is False


def test_family_novelty_matches_the_steps_of_every_generated_item(items):
    for item in items.values():
        meta = item.mutated.meta
        assert meta["family_seen"] == all(FAMILIES[step["family"]].seen_in_training for step in meta["steps"])
