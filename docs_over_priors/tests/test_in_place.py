import bisect
import collections
import copy
import dataclasses
import heapq
import importlib
import inspect
import math
import random
import re
import statistics
import textwrap

import pytest

from docs_over_priors.build.conflict_filter import check_conflict, check_control
from docs_over_priors.build.generation import MIXED, attempt_presentation, family_quotas, generate_dataset
from docs_over_priors.build.splits import (
    FAMILY_ORDER,
    SPLIT_FAMILIES,
    attempt_seed,
    split_families,
    split_functions,
    split_pairs,
)
from docs_over_priors.catalog import FAMILIES, generate, generate_item, plan, solutions
from docs_over_priors.catalog.in_place import IN_PLACE, IN_PLACE_TARGETS, MODULE, STDLIB_IN_PLACE_TARGETS, real_view
from docs_over_priors.catalog.mutation import ApiView
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.catalog.semantic_tweak import TWEAKS
from docs_over_priors.catalog.shim import FACADE_PATCHES, UNPATCHED_SHIM, ShimEntry, render_in_place_shim
from docs_over_priors.catalog.update_notice import RATIONALES
from docs_over_priors.eval.run_eval import SLICES, summarize
from docs_over_priors.harness.expectations import Case, Suite, suite_from_data, suite_to_data
from docs_over_priors.harness.sandbox import RAN, run_in_sandbox
from docs_over_priors.harness.scoring import score_code
from docs_over_priors.harness.screening import find_violations
from docs_over_priors.pool import POOL_BY_NAME

TEXT = "amber basin cedar delta ember fjord grove harbor island jungle kernel lagoon meadow nectar orchid pebble"
GATE_CASES = (
    ("rename", "sub", 7000, "train"),
    ("arg_order", "shorten", 7000, "train"),
    ("index_base", "bisect_right", 7000, "train"),
    ("return_shape", "wrap", 7000, "train"),
    ("semantic_tweak", "shorten", 1_000_007_000, "eval"),
    ("new_required_arg", "wrap", 1_000_007_000, "eval"),
    ("deprecate_replace", "split", 1_000_007_000, "eval"),
)


def in_place_shim(family: str, name: str, seed: int = 0):
    """The in-place shim of one mutation of `name`, and that mutation."""
    function = POOL_BY_NAME[name]
    mutation = FAMILIES[family].mutate(function, random.Random(seed))
    entry = ShimEntry(function, real_view(function, mutation.view), mutation.shim_body)
    return render_in_place_shim([entry]), mutation


def observe(shim: str, candidate: str, *calls: tuple, status: str = RAN) -> list:
    """What the candidate's `solve` returned (or the error it raised) per call, run behind `shim`."""
    result = run_in_sandbox(candidate, shim, [list(call) for call in calls])
    assert result.status == status, result.detail
    return [outcome.value if outcome.ok else f"error: {outcome.error}" for outcome in result.outcomes]


@pytest.mark.parametrize("name", sorted(STDLIB_IN_PLACE_TARGETS))
def test_every_target_behaves_exactly_like_its_real_callable(name):
    function, target = POOL_BY_NAME[name], IN_PLACE_TARGETS[name]
    real = getattr(importlib.import_module(target.module), target.attribute)
    original, rng = function.load(), random.Random(name)
    for _ in range(60):
        args = function.case(rng)
        expected, actual = original(*copy.deepcopy(args)), real(*copy.deepcopy(args))
        assert type(actual) is type(expected) and actual == expected, args


@pytest.mark.parametrize("name", sorted(STDLIB_IN_PLACE_TARGETS))
def test_every_target_signature_agrees_with_the_pool_parameters(name):
    function, target = POOL_BY_NAME[name], IN_PLACE_TARGETS[name]
    real = inspect.signature(getattr(importlib.import_module(target.module), target.attribute)).parameters
    positional = [param for param in real.values() if param.kind != inspect.Parameter.KEYWORD_ONLY]
    for index, param in enumerate(function.params):
        if param.name in target.keyword_only:
            found = real.get(param.name)
            assert found is None or found.kind == inspect.Parameter.KEYWORD_ONLY
            assert found is not None or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in real.values())
            continue
        assert positional[index].name == param.name
        if param.has_default:
            assert positional[index].default == param.default


def test_scenarios_and_rationales_cover_exactly_their_rosters():
    assert tuple(STDLIB_IN_PLACE_TARGETS) == (
        "bisect_left",
        "bisect_right",
        "comb",
        "copysign",
        "findall",
        "fmod",
        "indent",
        "median_low",
        "mode",
        "nlargest",
        "nsmallest",
        "perm",
        "prod",
        "remainder",
        "shorten",
        "split",
        "sub",
        "wrap",
    )
    assert set(RATIONALES) == set(FAMILIES)
    modules = {target.module for target in IN_PLACE_TARGETS.values()}
    names = [scenario.entry_point for target in IN_PLACE_TARGETS.values() for scenario in target.scenarios]
    assert len(names) == len(set(names))
    assert all(name.isidentifier() and name not in modules and name != "solve" for name in names)


def test_every_target_has_several_scenarios_and_the_tweak_roster_is_wide():
    assert all(len(target.scenarios) >= 2 for target in IN_PLACE_TARGETS.values())
    assert len(set(TWEAKS) & set(IN_PLACE_TARGETS)) >= 4


def test_rename_moves_the_real_function_and_removes_the_old_name():
    shim, mutation = in_place_shim("rename", "comb")
    candidate = (
        "import math\n\n\ndef solve(n, k):\n    try:\n        old = math.comb(n, k)\n    except AttributeError:\n"
        f"        old = 'gone'\n    return [math.{mutation.view.name}(n, k), old]\n"
    )
    assert observe(shim, candidate, (10, 3), (7, 2)) == [[120, "gone"], [21, "gone"]]
    assert observe(shim, "from math import comb\n\n\ndef solve():\n    return 0\n", status="load_error") == []


def test_arg_order_swaps_the_real_positional_parameters():
    shim, _ = in_place_shim("arg_order", "nlargest")
    items = [5, 1, 9, 3, 7]
    candidate = "import heapq\n\n\ndef solve(items, n):\n    return heapq.nlargest(items, n)\n"
    assert observe(shim, candidate, (items, 2)) == [heapq.nlargest(2, items)]
    habit = "import heapq\n\n\ndef solve(items, n):\n    return heapq.nlargest(n, items)\n"
    assert observe(shim, habit, (items, 2))[0].startswith("error: TypeError")


def test_default_flip_changes_what_omitting_the_argument_means():
    shim, mutation = in_place_shim("default_flip", "wrap")
    assert mutation.details == {"param": "width", "old_default": "70", "new_default": "30"}
    candidate = (
        "import textwrap\n\n\ndef solve(text):\n    return [textwrap.wrap(text), textwrap.wrap(text, width=70)]\n"
    )
    assert observe(shim, candidate, (TEXT,)) == [[textwrap.wrap(TEXT, 30), textwrap.wrap(TEXT)]]


@pytest.mark.parametrize("seed", range(3))
def test_return_shape_repackages_the_real_result(seed):
    shim, mutation = in_place_shim("return_shape", "nlargest", seed)
    items = [4, 8, 1, 9, 2]
    expected = mutation.behaviour(POOL_BY_NAME["nlargest"].load())(3, items)
    candidate = "import heapq\n\n\ndef solve(n, items):\n    return heapq.nlargest(n, items)\n"
    assert observe(shim, candidate, (3, items)) == [expected]
    assert expected != heapq.nlargest(3, items)


def test_index_base_numbers_real_positions_from_one():
    shim, _ = in_place_shim("index_base", "bisect_left")
    data = [2, 4, 4, 8, 10]
    candidate = (
        "import bisect\n\n\ndef solve(a, x):\n    return [bisect.bisect_left(a, x), bisect.bisect_left(a, x, 3)]\n"
    )
    assert observe(shim, candidate, (data, 4)) == [
        [bisect.bisect_left(data, 4) + 1, bisect.bisect_left(data, 4, 2) + 1]
    ]


def test_new_required_arg_makes_the_real_call_without_it_fail():
    shim, mutation = in_place_shim("new_required_arg", "findall")
    key = mutation.details["argument"]
    neutral = "None" if key == "limit" else "False"
    candidate = (
        "import re\n\n\ndef solve(pattern, string):\n    try:\n        bare = re.findall(pattern, string)\n"
        f"    except TypeError:\n        bare = 'refused'\n    return [bare, re.findall(pattern, string, {key}={neutral})]\n"
    )
    assert observe(shim, candidate, (r"\d+", "a1b22c333")) == [["refused", re.findall(r"\d+", "a1b22c333")]]


def test_deprecate_replace_exposes_only_the_keyword_only_replacement():
    shim, mutation = in_place_shim("deprecate_replace", "sub")
    assert mutation.view.name not in vars(re)
    candidate = (
        "import re\n\n\ndef solve(pattern, repl, string):\n    try:\n        old = re.sub(pattern, repl, string)\n"
        f"    except AttributeError:\n        old = 'gone'\n"
        f"    return [re.{mutation.view.name}(pattern, replacement=repl, subject=string), old]\n"
    )
    assert observe(shim, candidate, (r"\s+", "-", "a b  c")) == [["a-b-c", "gone"]]


def test_semantic_tweak_changes_the_real_edge_case_rule():
    shim, mutation = in_place_shim("semantic_tweak", "shorten")
    expected = mutation.behaviour(POOL_BY_NAME["shorten"].load())(TEXT, 30)
    candidate = "import textwrap\n\n\ndef solve(text, width):\n    return textwrap.shorten(text, width)\n"
    assert observe(shim, candidate, (TEXT, 30)) == [expected]
    assert expected != textwrap.shorten(TEXT, 30)


def test_entries_of_one_module_are_patched_side_by_side():
    comb, perm = POOL_BY_NAME["comb"], POOL_BY_NAME["perm"]
    renamed = FAMILIES["rename"].mutate(comb, random.Random(0))
    flipped = FAMILIES["default_flip"].mutate(perm, random.Random(0))
    shim = render_in_place_shim(
        [ShimEntry(comb, renamed.view, renamed.shim_body), ShimEntry(perm, flipped.view, flipped.shim_body)]
    )
    candidate = f"import math\n\n\ndef solve(n):\n    return [math.{renamed.view.name}(n, 2), math.perm(n)]\n"
    assert observe(shim, candidate, (6,)) == [[math.comb(6, 2), math.perm(6, 2)]]


def test_keyword_only_parameters_stay_keyword_only_after_the_patch():
    shim, _ = in_place_shim("default_flip", "prod")
    candidate = (
        "import math\n\n\ndef solve(values):\n    try:\n        positional = math.prod(values, 1)\n"
        "    except TypeError:\n        positional = 'refused'\n    return [math.prod(values), positional]\n"
    )
    assert observe(shim, candidate, ([2, 3, 4],)) == [[0, "refused"]]


def test_a_rename_never_shadows_an_existing_module_attribute():
    comb = POOL_BY_NAME["comb"]
    with pytest.raises(ValueError, match="already exists"):
        render_in_place_shim([ShimEntry(comb, ApiView("perm", comb.params))])


def test_the_control_shim_leaves_the_real_module_alone():
    candidate = "import math\n\n\ndef solve(n, k):\n    return math.comb(n, k)\n"
    assert observe(UNPATCHED_SHIM, candidate, (9, 4)) == [math.comb(9, 4)]


def test_standard_library_callers_of_a_patched_function_keep_their_released_behaviour():
    nlargest, sub = POOL_BY_NAME["nlargest"], POOL_BY_NAME["sub"]
    swapped = FAMILIES["arg_order"].mutate(nlargest, random.Random(0))
    renamed = FAMILIES["rename"].mutate(sub, random.Random(0))
    shim = render_in_place_shim(
        [ShimEntry(nlargest, swapped.view, swapped.shim_body), ShimEntry(sub, renamed.view, renamed.shim_body)]
    )
    candidate = (
        "import collections\nimport statistics\nimport textwrap\n\n\ndef solve(items, text):\n"
        "    return [collections.Counter(items).most_common(2), statistics.mode(items), textwrap.dedent(text)]\n"
    )
    items, text = [3, 1, 3, 2, 1, 3], "    a\n    b\n"
    expected = [collections.Counter(items).most_common(2), statistics.mode(items), textwrap.dedent(text)]
    assert observe(shim, candidate, (items, text)) == [expected]


def patched_bisect_shim():
    left, right = POOL_BY_NAME["bisect_left"], POOL_BY_NAME["bisect_right"]
    shifted = [FAMILIES["index_base"].mutate(function, random.Random(0)) for function in (left, right)]
    return render_in_place_shim(
        [
            ShimEntry(function, mutation.view, mutation.shim_body)
            for function, mutation in zip((left, right), shifted, strict=True)
        ]
    )


@pytest.mark.parametrize(
    "route", ["bisect.bisect", "statistics.bisect_left", "statistics.bisect_right"], ids=lambda route: route
)
def test_no_facade_alias_hands_back_a_released_function_that_the_shim_replaced(route):
    module = route.partition(".")[0]
    candidate = f"import {module}\n\n\ndef solve(items, x):\n    return {route}(items, x)\n"
    (outcome,) = observe(patched_bisect_shim(), candidate, ([1, 2, 2, 4], 2))
    assert isinstance(outcome, str) and outcome.startswith("error: AttributeError")


def test_a_patched_function_has_no_route_to_the_released_original():
    shim = patched_bisect_shim()
    # Unscreened on purpose: these are the runtime facts the AST screen's rejection of dunders relies on.
    probe = (
        "import bisect\n\n\ndef solve():\n    patched = bisect.bisect_left\n"
        "    return [hasattr(patched, '__wrapped__'), patched.__closure__, "
        "sorted(name for name in patched.__globals__ if name.startswith('_original'))]\n"
    )
    (outcome,) = observe(shim, probe, ())
    assert outcome[:2] == [False, None]
    # The original lives in the shim's globals; only the screen keeps candidates from reading `__globals__`.
    for attribute in ("__globals__", "__closure__", "__wrapped__", "__dict__"):
        source = f"import bisect\n\n\ndef solve():\n    return bisect.bisect_left.{attribute}\n"
        assert find_violations(source), attribute


def test_the_shim_declares_facade_patches_and_leaves_the_real_module_alone():
    shim, mutation = in_place_shim("rename", "comb")
    namespace: dict = {}
    exec(compile(shim, "shim", "exec"), namespace)
    replaced, hidden = namespace[FACADE_PATCHES]["math"]
    assert list(replaced) == [mutation.view.name] and hidden == ("comb",)
    assert math.comb(5, 2) == 10 and not hasattr(math, mutation.view.name)


def test_named_entry_points_round_trip_and_default_suites_stay_unchanged():
    suite = Suite((Case((1,), 2),))
    assert "entry_point" not in suite_to_data(suite)
    named = dataclasses.replace(suite, entry_point="count_team_pairings")
    assert suite_from_data(suite_to_data(named)) == named
    with pytest.raises(ValueError):
        suite_from_data({**suite_to_data(named), "entry_point": "not a name"})
    tests = suite_to_data(named)
    plain = "def solve(n):\n    return n + 1\n"
    assert score_code(plain, "", tests).status == "no_solve"
    assert score_code("def count_team_pairings(n):\n    return n + 1\n", "", tests).passed


class ForbiddenTargets(dict):
    """Stands in for `IN_PLACE_TARGETS` where module generation must not look at it."""

    def __getitem__(self, key):
        raise AssertionError(f"module generation read the in-place target of {key}")


def forbid_in_place_code(monkeypatch):
    """Make every in-place-only step of generation raise, so a module item cannot have run one."""

    def tripwire(*_, **__):
        raise AssertionError("module generation reached in-place code")

    for module, names in (
        (
            generate,
            (
                "_in_place_item",
                "_in_place_entry",
                "in_place_pairs",
                "is_in_place_function",
                "real_view",
                "render_in_place_shim",
                "build_in_place_prompt",
                "pick_scenario",
                "render_notice",
            ),
        ),
        (plan, ("_in_place_library_clause",)),
    ):
        for name in names:
            monkeypatch.setattr(module, name, tripwire)
    monkeypatch.setattr(plan, "IN_PLACE_TARGETS", ForbiddenTargets())
    monkeypatch.setattr(solutions, "IN_PLACE_TARGETS", ForbiddenTargets())


def module_items():
    """Default-presentation items of every family of both splits, drawn from whatever the pool holds."""
    items = {}
    for split, families in SPLIT_FAMILIES.items():
        for family in families:
            for index in range(3):
                seed = attempt_seed(split, 0, FAMILY_ORDER.index(family), index)
                function = random.Random(f"select-{seed}").choice(split_functions(family, split))
                difficulty = 1 + index
                args = (FAMILIES[family], function, seed, difficulty, split_pairs(split))
                try:
                    items[(split, family, index)] = (args, generate_item(*args))
                except ValueError:
                    continue
    assert {family for _, family, _ in items} == set(FAMILY_ORDER)
    return items


def test_module_items_never_reach_the_in_place_code(monkeypatch):
    items = module_items()
    forbid_in_place_code(monkeypatch)
    for args, item in items.values():
        assert generate_item(*args) == item
        assert generate_item(*args, MODULE) == item
        for side in (item.mutated, item.control):
            assert "presentation" not in side.meta and "entry_point" not in side.meta
            assert side.meta["task_phrasing"] != IN_PLACE
            assert "entry_point" not in side.tests
            assert FACADE_PATCHES not in side.shim_source and side.shim_source != UNPATCHED_SHIM
            assert side.reference_solution.startswith("import lib_api\n\n\ndef solve(")
            assert "lib_api" in side.prompt[1]["content"] and "lib_api." in side.doc


@pytest.mark.parametrize(("family", "name", "seed", "split"), GATE_CASES)
def test_in_place_items_pass_every_conflict_gate(family, name, seed, split):
    item = generate_item(FAMILIES[family], POOL_BY_NAME[name], seed, 3, split_pairs(split), IN_PLACE)
    mutated, control = item.mutated, item.control
    assert score_code(mutated.reference_solution, mutated.shim_source, mutated.tests).passed
    assert not score_code(mutated.naive_solution, mutated.shim_source, mutated.tests).passed
    assert check_conflict(item).accepted
    assert control.shim_source == UNPATCHED_SHIM
    assert check_control(item).accepted


@pytest.mark.parametrize("name", sorted(set(TWEAKS) & set(IN_PLACE_TARGETS)))
def test_every_in_place_semantic_tweak_changes_what_the_function_returns(name):
    function = POOL_BY_NAME[name]
    original = function.load()
    tweaked = TWEAKS[name].behaviour(original)
    required = len(function.required_params)
    rng = random.Random(name)
    cases = [function.case(rng)[:required] for _ in range(60)]
    assert any(tweaked(*copy.deepcopy(args)) != original(*copy.deepcopy(args)) for args in cases)


def first_accepted_tweak_item(name: str):
    """The first in-place semantic_tweak item of `name` that survives generation and the conflict gate."""
    for seed in range(1_000_007_100, 1_000_007_130):
        try:
            item = generate_item(
                FAMILIES["semantic_tweak"], POOL_BY_NAME[name], seed, 2, split_pairs("eval"), IN_PLACE
            )
        except ValueError:
            continue
        if check_conflict(item).accepted:
            return item
    return None


@pytest.mark.parametrize("name", sorted(set(TWEAKS) & set(IN_PLACE_TARGETS)))
def test_every_in_place_semantic_tweak_yields_accepted_items(name):
    item = first_accepted_tweak_item(name)
    assert item is not None
    mutated = item.mutated
    assert score_code(mutated.reference_solution, mutated.shim_source, mutated.tests).passed
    assert not score_code(mutated.naive_solution, mutated.shim_source, mutated.tests).passed
    assert check_control(item).accepted


@pytest.mark.parametrize(("family", "name", "seed", "split"), GATE_CASES)
def test_in_place_prompts_name_the_entry_point_but_no_function_to_call(family, name, seed, split):
    item = generate_item(FAMILIES[family], POOL_BY_NAME[name], seed, 3, split_pairs(split), IN_PLACE)
    meta, prompt = item.mutated.meta, item.mutated.prompt
    assert meta["presentation"] == meta["task_phrasing"] == IN_PLACE and prompt[0]["content"] == SYSTEM_MESSAGE
    user = prompt[1]["content"]
    for section in ("Update description:", "Rationale:", "New signature:", "Docstring of the updated function:"):
        assert section in user
    assert f"def {meta['entry_point']}(" in user and "lib_api" not in user
    problem = user.split("\nProblem:\n", 1)[1]
    for step in meta["steps"]:
        names = {step["function"], step["details"].get("new_name", step["function"])}
        module = IN_PLACE_TARGETS[step["function"]].module
        assert not any(f"`{n}`" in problem or f"{module}.{n}" in problem or f"{n}(" in problem for n in names)
        assert (step["family"], step["function"]) in split_pairs(split)
    assert suite_from_data(item.mutated.tests).entry_point == meta["entry_point"]


def test_in_place_datasets_keep_their_rows_inside_the_split():
    rows, stats = generate_dataset("eval", 3, 0, workers=8, difficulty=2, controls=True, presentation=IN_PLACE)
    mutated = [row for row in rows if not row["control"]]
    assert len(mutated) == 3 and all(row["id"].endswith(f"-{IN_PLACE}") for row in mutated)
    assert set(stats) == set(split_families("eval", IN_PLACE))
    for row in rows:
        assert row["meta"]["presentation"] == IN_PLACE
        assert all(
            (step["family"], step["function"]) in split_pairs("eval") and step["function"] in IN_PLACE_TARGETS
            for step in row["meta"]["steps"]
        )
    attempts = sum(sum(family_stats.library_attempts.values()) for family_stats in stats.values())
    assert attempts == sum(family_stats.attempts for family_stats in stats.values())


def test_mixed_datasets_follow_the_seeded_presentation_of_each_attempt():
    rows, _ = generate_dataset("train", 10, 0, workers=8, difficulty=2, presentation=MIXED)
    shown = [row["meta"].get("presentation", MODULE) for row in rows]
    assert shown == [attempt_presentation(MIXED, row["family"], "train", row["seed"]) for row in rows]
    assert {MODULE, IN_PLACE} <= set(shown)


def test_in_place_functions_keep_the_split_rules():
    for family in FAMILIES:
        train = {function.name for function in split_functions(family, "train", IN_PLACE)}
        evaluation = {function.name for function in split_functions(family, "eval", IN_PLACE)}
        assert not train & evaluation
        assert train <= {function.name for function in split_functions(family, "train")}
        assert evaluation <= {function.name for function in split_functions(family, "eval")}
        assert all(name in IN_PLACE_TARGETS for name in train | evaluation)
    assert set(family_quotas(30, "eval", IN_PLACE)) == set(split_families("eval", IN_PLACE))
    assert "index_base" not in split_families("eval", IN_PLACE)
    assert family_quotas(12) == family_quotas(12, "train", MIXED)


def test_mixed_presentation_is_seeded_and_falls_back_to_module():
    draws = [attempt_presentation(MIXED, "rename", "train", seed) for seed in range(400)]
    assert draws == [attempt_presentation(MIXED, "rename", "train", seed) for seed in range(400)]
    assert 150 < draws.count(IN_PLACE) < 250
    assert {attempt_presentation(MIXED, "index_base", "eval", seed) for seed in range(50)} == {MODULE}
    assert attempt_presentation(IN_PLACE, "rename", "train", 3) == IN_PLACE


def test_eval_reports_each_presentation_in_its_own_slice():
    def row(presentation, control, passed):
        return {
            "control": control,
            "family_seen": True,
            "primary_family_seen": True,
            "family": "rename",
            "presentation": presentation,
            "outcomes": [passed],
        }

    scored = {0: [row(MODULE, False, True), row(IN_PLACE, False, False), row(IN_PLACE, True, True)]}
    slices = summarize(scored)["slices"]
    assert slices["mutated_module"]["mean"] == 1.0
    assert slices["mutated_in_place"]["mean"] == 0.0
    assert slices["control_in_place"]["mean"] == 1.0
    assert slices["control_module"]["total"] == [0]
    assert {"mutated_module", "mutated_in_place", "control_module", "control_in_place"} <= set(SLICES)
