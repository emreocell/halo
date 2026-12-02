import ast
import random

import pytest

from docs_over_priors.catalog.families import FAMILIES
from docs_over_priors.pool import POOL, POOL_BY_NAME

STDLIB_AREAS = {
    "itertools",
    "functools",
    "collections",
    "bisect",
    "heapq",
    "statistics",
    "math",
    "textwrap",
    "string",
    "re",
    "datetime",
    "calendar",
}
NONDETERMINISTIC_NAMES = {"random", "time", "now", "today", "urandom", "open", "input", "environ"}
SEEDS = range(25)


def names_used(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        return {node.attr}
    return set()


def test_pool_has_at_least_thirty_functions():
    assert len(POOL) >= 30


def test_names_and_aliases_are_unique_and_do_not_collide():
    names = [function.name for function in POOL]
    aliases = [alias for function in POOL for alias in function.aliases]
    assert len(set(names)) == len(names)
    assert len(set(aliases)) == len(aliases)
    assert not set(names) & set(aliases)
    assert all(len(function.aliases) >= 2 for function in POOL)


def test_pool_covers_the_requested_areas():
    assert {function.library for function in POOL} == STDLIB_AREAS


@pytest.mark.parametrize("function", POOL, ids=lambda function: function.name)
def test_source_is_pure_stdlib(function):
    tree = ast.parse(function.source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
            assert all(alias.asname and alias.asname.startswith("_") for alias in node.names)
        assert not isinstance(node, ast.ImportFrom)
        assert not names_used(node) & NONDETERMINISTIC_NAMES
    assert imported <= STDLIB_AREAS
    top_level = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert function.name in top_level


@pytest.mark.parametrize("function", POOL, ids=lambda function: function.name)
def test_parameter_declarations_are_consistent(function):
    names = [param.name for param in function.params]
    assert len(set(names)) == len(names)
    seen_default = False
    for param in function.params:
        assert param.description
        if param.has_default:
            seen_default = True
            assert param.flipped_default != param.default
            assert param.default_behavior
        else:
            assert not seen_default, "required parameters must precede defaulted ones"
    assert function.required_params
    assert function.task_text()


@pytest.mark.parametrize("function", POOL, ids=lambda function: function.name)
def test_cases_are_deterministic_and_results_are_plain_literals(function):
    original = function.load()
    for seed in SEEDS:
        first, second = function.case(random.Random(seed)), function.case(random.Random(seed))
        assert first == second
        result = original(*first)
        assert ast.literal_eval(repr(result)) == result
        assert not isinstance(result, set | frozenset)


@pytest.mark.parametrize("function", POOL, ids=lambda function: function.name)
def test_original_does_not_mutate_its_arguments(function):
    original = function.load()
    args = function.case(random.Random(3))
    snapshot = repr(args)
    original(*args)
    assert repr(args) == snapshot


def test_ordering_rules_that_decide_results_are_documented():
    most_common = POOL_BY_NAME["most_common"]
    assert "equal counts keep the order in which they first appear" in most_common.returns
    original = most_common.load()
    assert original(["b", "a", "b", "a", "c"]) == [("b", 2), ("a", 2), ("c", 1)]
    for name in ("combinations", "permutations"):
        assert "lexicographic order" in POOL_BY_NAME[name].returns
    assert "varies slowest" in POOL_BY_NAME["product"].returns
    assert "greedily" in POOL_BY_NAME["wrap"].summary


def test_pool_index_matches_pool():
    assert set(POOL_BY_NAME) == {function.name for function in POOL}


def test_list_returning_mutations_keep_their_eligible_pool():
    expected = {
        "accumulate",
        "batched",
        "combinations",
        "findall",
        "islice",
        "most_common",
        "nlargest",
        "nsmallest",
        "pairwise",
        "permutations",
        "positions",
        "product",
        "quantiles",
        "rotate",
        "run_lengths",
        "split",
        "unique_ordered",
        "wrap",
        "zip_longest",
    }
    for family in ("return_shape", "new_required_arg"):
        assert {function.name for function in POOL if FAMILIES[family].is_eligible(function)} == expected
