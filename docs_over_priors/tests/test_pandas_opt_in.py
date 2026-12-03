"""pandas is opt-in: nothing imports it unless the item's suite asks, and the screen refuses its routes out.

These tests need no pandas installation; the ones that run candidate code are in `test_pandas_sandbox`.
"""

import argparse

import pytest

from docs_over_priors.build.splits import (
    BOTH_POOLS,
    EVERY_POOL,
    POOL_CHOICES,
    pool_argument,
    pool_label,
    pool_selection,
    resolve_pools,
    split_pairs,
)
from docs_over_priors.catalog.hidden_tests import suite_imports
from docs_over_priors.harness.expectations import Case, Suite, suite_from_data, suite_to_data
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.pandas_surface import (
    ALLOWED_NAMES,
    BLOCKED_ATTRIBUTES,
    DISPATCH_METHODS,
    DISPATCH_NAMES,
    REMOVED_METHODS,
    Absent,
    check_function,
)
from docs_over_priors.harness.sandbox import run_in_sandbox
from docs_over_priors.harness.scoring import score_code
from docs_over_priors.harness.screening import ALLOWED_IMPORTS, OPT_IN_IMPORTS, find_violations
from docs_over_priors.pool import NUMPY_POOL, PANDAS_POOL, POOL

PANDAS_IMPORTS = ALLOWED_IMPORTS | {"numpy", "pandas"}
CASES = (Case(([1, 2],), [1, 3]),)


def violations(source: str, allowed: frozenset[str] = PANDAS_IMPORTS) -> list[str]:
    return find_violations(source, allowed)


def test_pandas_is_refused_unless_the_item_opts_in():
    source = "import pandas as pd\n\n\ndef solve(a):\n    return pd.Series(a).cumsum()\n"
    assert find_violations(source)
    assert find_violations(source, ALLOWED_IMPORTS | {"numpy"})
    assert not violations(source)
    assert sorted(OPT_IN_IMPORTS) == ["numpy", "pandas"]


def test_benign_pandas_code_passes_the_screen():
    source = (
        "import numpy as np\nimport pandas as pd\nfrom pandas import DataFrame, concat\n\n\n"
        "def solve(table, by):\n"
        "    frame = DataFrame(table).sort_values(by, ascending=False).reset_index(drop=True)\n"
        "    grouped = frame.groupby(by).agg('sum')\n"
        "    return concat([frame, frame]), grouped, pd.Series([1, None]).fillna(0).tolist(), np.nan\n"
    )
    assert not violations(source)


@pytest.mark.parametrize("attribute", sorted(BLOCKED_ATTRIBUTES | {"read_csv", "read_pickle", "read_sql"}))
def test_blocked_attribute_is_refused_on_any_object(attribute):
    found = violations(f"import pandas as pd\n\n\ndef solve(a):\n    return pd.DataFrame(a).{attribute}\n")
    assert any(f"'{attribute}'" in violation for violation in found)


@pytest.mark.parametrize("name", ["query", "eval", "to_pickle", "read_csv", "apply", "pipe", "map"])
def test_a_blocked_name_is_refused_as_a_string_a_dispatching_method_would_resolve(name):
    assert violations(f"import pandas as pd\n\n\ndef solve(a):\n    return pd.DataFrame(a).agg('{name}')\n")


@pytest.mark.parametrize(
    "name", sorted(BLOCKED_ATTRIBUTES | {"eval", "read_csv", "io", "core", "Timestamp", "options", "*", "testing"})
)
def test_only_allow_listed_names_import_from_pandas(name):
    assert bool(violations(f"from pandas import {name}\n")) == (name not in ALLOWED_NAMES)


@pytest.mark.parametrize(
    "source",
    [
        "import pandas.io\n",
        "import pandas.core.frame as frame\n",
        "from pandas.io import pickle\n",
        "from pandas.core.computation.eval import eval\n",
        "from pandas.api.extensions import register_dataframe_accessor\n",
        "from pandas.plotting import scatter_matrix\n",
    ],
)
def test_submodules_of_pandas_are_refused(source):
    assert violations(source)


def test_pandas_items_get_the_numpy_profile_too():
    assert violations("import pandas as pd\n\n\nclass Probe:\n    pass\n")
    assert violations("def solve(a):\n    return a.values.ctypes\n")
    assert violations("def solve(a):\n    return {'__array_interface__': 1}\n")


def test_the_pandas_rules_leave_the_other_screens_alone():
    source = "def solve(a):\n    return {'query': a.map, 'io': a.apply}\n"
    assert not find_violations(source)
    assert not find_violations(source, ALLOWED_IMPORTS | {"numpy"})
    assert find_violations(source, PANDAS_IMPORTS)


def test_removed_methods_are_blocked_and_safe_names_are_not():
    assert REMOVED_METHODS <= BLOCKED_ATTRIBUTES
    assert not DISPATCH_NAMES & BLOCKED_ATTRIBUTES
    assert not ALLOWED_NAMES & BLOCKED_ATTRIBUTES
    assert {"eval", "query", "to_pickle", "to_csv", "to_sql", "to_clipboard", "plot"} <= REMOVED_METHODS
    assert set(DISPATCH_METHODS) <= BLOCKED_ATTRIBUTES | {"agg", "aggregate", "transform"}


@pytest.mark.parametrize(
    "function",
    ["query", "eval", "__getattribute__", "__setattr__", "_mgr", "to_pickle", "save", "apply", "pipe", "plot", "io"],
)
def test_check_function_refuses_names_outside_the_dispatch_list(function):
    for wrapped in (function, [function], {"column": function}, {"column": ["sum", function]}, ("sum", function)):
        with pytest.raises(PermissionError, match="sandbox"):
            check_function(wrapped)


@pytest.mark.parametrize("function", ["sum", ["sum", "max"], {"a": "mean", "b": ["min", "count"]}, len, None, 3])
def test_check_function_lets_reductions_and_callables_through(function):
    check_function(function)


def test_an_absent_attribute_reads_as_missing():
    class Probe:
        query = Absent("query")

    assert not hasattr(Probe, "query") and not hasattr(Probe(), "query")
    with pytest.raises(AttributeError, match="'Probe' object has no attribute 'query'"):
        Probe().query  # noqa: B018


def test_a_pandas_suite_lists_numpy_and_pandas():
    assert suite_imports({"pandas"}) == ("numpy", "pandas")
    assert suite_imports({"numpy"}) == ("numpy",)
    assert suite_imports({"math", "re"}) == ()
    data = suite_to_data(Suite(CASES, imports=("numpy", "pandas")))
    assert data["imports"] == ["numpy", "pandas"]
    assert suite_from_data(data).imports == ("numpy", "pandas")


def test_the_sandbox_refuses_pandas_without_numpy(monkeypatch):
    monkeypatch.setenv(CONTAINER_MARKER, "1")
    with pytest.raises(ValueError, match="pandas without numpy"):
        run_in_sandbox("def solve():\n    return 1\n", "", [[]], imports=("pandas",))


PANDAS_SUITE = suite_to_data(Suite(CASES, imports=("numpy", "pandas")))
PANDAS_CODE = "import pandas as pd\n\n\ndef solve(a):\n    return pd.Series(a).cumsum().tolist()\n"


def test_pandas_items_are_refused_outside_a_locked_container(monkeypatch):
    monkeypatch.delenv(CONTAINER_MARKER, raising=False)
    with pytest.raises(RuntimeError, match=f"{CONTAINER_MARKER}=1"):
        run_in_sandbox(PANDAS_CODE, "", [[[1, 2]]], imports=("numpy", "pandas"))
    with pytest.raises(RuntimeError, match="locked sandbox container"):
        score_code(PANDAS_CODE, "", PANDAS_SUITE)


def test_all_keeps_its_meaning_and_pandas_joins_only_by_name():
    assert POOL_CHOICES == ("stdlib", "numpy", "pandas", "all")
    assert pool_selection(BOTH_POOLS) == (POOL, NUMPY_POOL)
    assert pool_selection("pandas") == (PANDAS_POOL,)
    assert pool_selection(EVERY_POOL) == (POOL, NUMPY_POOL, PANDAS_POOL)
    assert pool_selection("stdlib,pandas") == (POOL, PANDAS_POOL)
    assert resolve_pools("pandas, stdlib") == "stdlib,pandas"
    assert resolve_pools("numpy,stdlib") == BOTH_POOLS
    assert resolve_pools("stdlib,numpy,pandas") == EVERY_POOL
    for text in ("", "torch", "stdlib,stdlib", "all,pandas", "numpy;pandas"):
        with pytest.raises(ValueError, match="unknown pools"):
            resolve_pools(text)
        with pytest.raises(argparse.ArgumentTypeError, match="unknown pools"):
            pool_argument(text)
    with pytest.raises(ValueError, match="canonical"):
        pool_selection("pandas,stdlib")


@pytest.mark.parametrize("split", ["train", "eval"])
def test_every_pool_holds_the_pandas_pairs_apart_and_all_does_not(split):
    pandas_pairs = split_pairs(split, "pandas")
    assert pandas_pairs
    assert split_pairs(split, EVERY_POOL) == split_pairs(split, BOTH_POOLS) | pandas_pairs
    assert not split_pairs(split, BOTH_POOLS) & pandas_pairs
    assert not split_pairs("train", "pandas") & split_pairs("eval", "pandas")


def test_the_pool_label_reads_the_suite_imports():
    assert pool_label(["numpy", "pandas"]) == "pandas"
    assert pool_label(["numpy"]) == "numpy"
    assert pool_label([]) == "stdlib"
