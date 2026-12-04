"""The numpy pool: each function is its NumPy callable, stays out of default builds and yields accepted items."""

import ast
import copy
import inspect
import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from docs_over_priors.build import cli
from docs_over_priors.build.conflict_filter import check_conflict
from docs_over_priors.build.splits import POOL_CHOICES, SPLITS, split_functions, split_pairs
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.catalog.in_place import (
    IN_PLACE,
    IN_PLACE_TARGETS,
    MODULE,
    NUMPY_IN_PLACE_TARGETS,
    PANDAS_IN_PLACE_TARGETS,
    STDLIB_IN_PLACE_TARGETS,
)
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.harness import wire
from docs_over_priors.harness.expectations import suite_from_data
from docs_over_priors.harness.numpy_surface import ALLOWED_NAMES, CONTAINER_MARKER
from docs_over_priors.pool import NUMPY_BY_NAME, NUMPY_LIBRARY, NUMPY_POOL, POOL, POOL_BY_NAME, pool_of

np = pytest.importorskip("numpy")


@pytest.fixture(autouse=True)
def locked_container(monkeypatch):
    """The payloads here are benign and run in tmp directories; the marker stands in for the container."""
    monkeypatch.setenv(CONTAINER_MARKER, "1")


DRAWS = 40
GENERATED = [
    (family, function.name, 11 + index)
    for family in ("rename", "arg_order", "default_flip")
    for index, function in enumerate(split_functions(family, "train", MODULE, "numpy")[:6])
]


def same(actual, expected) -> bool:
    if isinstance(expected, tuple | list):
        return type(actual) is type(expected) and len(actual) == len(expected) and all(map(same, actual, expected))
    if isinstance(expected, np.ndarray):
        return type(actual) is np.ndarray and actual.dtype == expected.dtype and np.array_equal(actual, expected)
    return type(actual) is type(expected) and actual == expected


@pytest.mark.parametrize("function", NUMPY_POOL, ids=lambda function: function.name)
def test_every_function_behaves_exactly_like_its_numpy_callable(function):
    original, real = function.load(), getattr(np, function.name)
    rng = random.Random(function.name)
    for _ in range(DRAWS):
        args = function.case(rng)
        assert same(original(*copy.deepcopy(args)), real(*copy.deepcopy(args))), args


@pytest.mark.parametrize("function", NUMPY_POOL, ids=lambda function: function.name)
def test_spelling_out_every_default_changes_nothing(function):
    original, rng = function.load(), random.Random(function.name)
    defaults = {param.name: param.default for param in function.default_params}
    for _ in range(DRAWS):
        args = function.case(rng)
        assert same(original(*copy.deepcopy(args), **defaults), original(*copy.deepcopy(args)))


@pytest.mark.parametrize("function", NUMPY_POOL, ids=lambda function: function.name)
def test_parameters_are_a_leading_run_of_the_real_signature(function):
    try:
        real = list(inspect.signature(getattr(np, function.name)).parameters.values())
    except ValueError:
        pytest.skip("numpy publishes no signature for this callable")
    for param, found in zip(function.params, real, strict=False):
        assert param.name == found.name
        if param.has_default:
            assert param.default == found.default


@pytest.mark.parametrize("function", NUMPY_POOL, ids=lambda function: function.name)
def test_the_flipped_default_is_a_different_valid_value(function):
    original, rng = function.load(), random.Random(function.name)
    for param in function.default_params:
        assert param.flipped_default != param.default
        for _ in range(8):
            original(*copy.deepcopy(function.case(rng)), **{param.name: param.flipped_default})


@pytest.mark.parametrize("function", NUMPY_POOL, ids=lambda function: function.name)
def test_results_cross_the_wire_and_cases_are_deterministic(function):
    original = function.load()
    first, second = random.Random(7), random.Random(7)
    for _ in range(DRAWS):
        args = function.case(first)
        assert args == function.case(second)
        value = wire.plainify(original(*copy.deepcopy(args)), (np.ndarray, np.generic))
        assert wire.decode(wire.encode(value)) == value


def test_names_and_aliases_are_unique_across_both_pools_and_free_in_numpy():
    functions = (*POOL, *NUMPY_POOL)
    names = [function.name for function in functions]
    aliases = [alias for function in functions for alias in function.aliases]
    assert len(set(names)) == len(names) and len(set(aliases)) == len(aliases)
    assert not set(names) & set(aliases)
    assert all(len(function.aliases) >= 2 for function in NUMPY_POOL)
    assert not [alias for function in NUMPY_POOL for alias in function.aliases if hasattr(np, alias)]
    assert {function.library for function in NUMPY_POOL} == {NUMPY_LIBRARY} == {"numpy"}
    assert all(pool_of(function) is NUMPY_POOL for function in NUMPY_POOL)
    assert all(pool_of(function) is POOL for function in POOL)
    assert set(NUMPY_BY_NAME) == {function.name for function in NUMPY_POOL} and not set(NUMPY_BY_NAME) & set(
        POOL_BY_NAME
    )


@pytest.mark.parametrize("function", NUMPY_POOL, ids=lambda function: function.name)
def test_source_calls_only_allow_listed_numpy_names(function):
    tree = ast.parse(function.source)
    imports = [alias for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert [(alias.name, alias.asname) for alias in imports] == [("numpy", "_np")]
    used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert used <= ALLOWED_NAMES


def test_targets_register_every_numpy_function_and_nothing_of_the_standard_library_moved():
    assert set(NUMPY_IN_PLACE_TARGETS) == {function.name for function in NUMPY_POOL}
    assert not set(NUMPY_IN_PLACE_TARGETS) & set(STDLIB_IN_PLACE_TARGETS)
    assert IN_PLACE_TARGETS == {**STDLIB_IN_PLACE_TARGETS, **NUMPY_IN_PLACE_TARGETS, **PANDAS_IN_PLACE_TARGETS}
    for name, target in NUMPY_IN_PLACE_TARGETS.items():
        assert (target.module, target.attribute) == ("numpy", name)
        assert name in ALLOWED_NAMES and len(target.scenarios) >= 2
    entry_points = [scenario.entry_point for target in IN_PLACE_TARGETS.values() for scenario in target.scenarios]
    assert len(set(entry_points)) == len(entry_points)
    assert not set(entry_points) & ALLOWED_NAMES


def test_the_default_pool_never_selects_numpy():
    for split in SPLITS:
        assert all(
            function.library != NUMPY_LIBRARY for family in FAMILIES for function in split_functions(family, split)
        )
        assert all(name not in NUMPY_IN_PLACE_TARGETS for _, name in split_pairs(split))
        for presentation in (MODULE, IN_PLACE):
            assert split_functions("rename", split, presentation) == split_functions(
                "rename", split, presentation, "stdlib"
            )


@pytest.mark.parametrize("split", SPLITS)
def test_numpy_pairs_follow_the_split_rules(split):
    assert "numpy" in POOL_CHOICES
    pairs = split_pairs(split, "numpy")
    assert pairs and all(name in NUMPY_BY_NAME and NUMPY_BY_NAME[name].library == "numpy" for _, name in pairs)
    assert split_pairs(split, "all") == split_pairs(split) | pairs
    assert not split_pairs("train", "numpy") & split_pairs("eval", "numpy")
    seen = {family for family, _ in split_pairs("train", "numpy")}
    assert seen <= {name for name, family in FAMILIES.items() if family.seen_in_training}


def test_numpy_selection_leaves_the_hold_out_of_the_standard_library_alone():
    for family in FAMILIES:
        for split in SPLITS:
            both = split_functions(family, split, MODULE, "all")
            assert tuple(function for function in both if function.library != NUMPY_LIBRARY) == split_functions(
                family, split
            )


def generated(job, presentation):
    family, name, seed = job
    item = generate_item(FAMILIES[family], NUMPY_BY_NAME[name], seed, 3, split_pairs("train", "numpy"), presentation)
    return item, check_conflict(item)


@pytest.mark.parametrize("presentation", [MODULE, IN_PLACE])
def test_generated_numpy_items_are_deterministic_conflict_sensitive_and_opt_in(presentation):
    with ThreadPoolExecutor(6) as executor:
        results = list(executor.map(lambda job: generated(job, presentation), GENERATED))
    accepted = [item for item, verdict in results if verdict.accepted]
    assert len(accepted) >= len(GENERATED) * 3 // 4, [verdict.reason for _, verdict in results]
    for item in accepted:
        assert suite_from_data(item.mutated.tests).imports == ("numpy",)
        assert suite_from_data(item.control.tests).imports == ("numpy",)
        assert item.mutated.meta["control"] is False and item.control.meta["control"] is True
    again = generated(GENERATED[0], presentation)[0]
    assert again == results[0][0]


def test_an_in_place_numpy_notice_speaks_of_numpy():
    item, _ = generated(("rename", "cumsum", 11), IN_PLACE)
    prompt = item.mutated.prompt[1]["content"]
    assert prompt.startswith("NumPy update notice")
    assert "standard" not in item.mutated.doc.lower()
    assert "standard" not in item.control.doc.lower()
    assert item.control.doc.startswith("NumPy update notice")


def test_the_build_command_writes_numpy_rows_and_reports_per_function(tmp_path, capsys):
    out = tmp_path / "rows.jsonl"
    argv = ["--split", "train", "--n", "6", "--difficulty", "3", "--workers", "4", "--controls"]
    assert cli.main([*argv, "--presentation", "in_place", "--pools", "numpy", "--out", str(out)]) == 0
    report = capsys.readouterr().out
    rows = read_jsonl(out)
    assert {row["library"] for row in rows} == {"numpy"} and any(row["control"] for row in rows)
    assert all(suite_from_data(row["tests"]).imports == ("numpy",) for row in rows if row["tests"])
    assert " pools=numpy " in report.splitlines()[0] and f"{'function':<18}" in report
    assert {row["function"] for row in rows if not row["control"]} <= {line.split()[1] for line in report.splitlines()}
