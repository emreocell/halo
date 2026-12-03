"""pandas is opt-in: nothing imports it unless the item's suite asks, and the screen refuses its routes out.

Only the hardening tests need pandas installed, and they run no candidate code; the ones that do are in
`test_pandas_sandbox`.
"""

import argparse
import json
import subprocess
import sys
import textwrap
from pathlib import Path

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
from docs_over_priors.harness import sandbox
from docs_over_priors.harness.expectations import Case, Suite, suite_from_data, suite_to_data
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.pandas_surface import (
    ALLOWED_NAMES,
    BLOCKED_ATTRIBUTES,
    DISPATCH_METHODS,
    DISPATCH_NAMES,
    NUMPY_VERSION,
    REMOVED_METHODS,
    VERSION,
    Absent,
    check_call,
    check_function,
    public_attribute_lookup,
)
from docs_over_priors.harness.sandbox import run_in_sandbox
from docs_over_priors.harness.scoring import score_code
from docs_over_priors.harness.screening import ALLOWED_IMPORTS, OPT_IN_IMPORTS, find_violations
from docs_over_priors.pool import NUMPY_POOL, PANDAS_POOL, POOL

PANDAS_IMPORTS = ALLOWED_IMPORTS | {"numpy", "pandas"}
CASES = (Case(([1, 2],), [1, 3]),)
REPO_ROOT = Path(__file__).resolve().parents[2]
# Run in a fresh interpreter, since `harden` changes the real pandas classes: NumPy reads `__array_interface__` off a
# Series that holds an interface dict under that index label (here over a 1-byte buffer, not an address) until then.
HARDEN_PROBE = textwrap.dedent(
    """
    import json, sys
    import numpy as np
    import pandas as pd
    from docs_over_priors.harness import pandas_surface

    interface = {"shape": (1,), "typestr": "|u1", "data": b"\\x07", "version": 3}
    series = pd.Series([interface, 0], index=["__array_interface__", "x"])
    frame = pd.DataFrame({"__array_struct__": [1, 2], "x": [3, 4]})
    before = np.asarray(series).dtype.kind
    pandas_surface.harden(sys.modules)
    lookups = {
        cls.__qualname__: vars(cls)["__getattr__"].__code__ is pandas_surface.public_attribute_lookup(len).__code__
        for cls in pandas_surface.hardened_classes(sys.modules)
        if "__getattr__" in vars(cls)
    }
    holders = (series, frame, frame.groupby("x"), frame.rolling(1))
    private = [hasattr(holder, name) for holder in holders for name in ("__array_interface__", "__array_struct__")]
    public = [series.x, frame.x.tolist(), frame.groupby("x").x.sum().tolist(), frame.rolling(1).x.sum().tolist()]
    print(json.dumps([before, np.asarray(series).dtype.kind, lookups, private, public]))
    """
)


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


# (args, kwargs, pairs): a call pandas would resolve a private, removed or reserved name from.
REFUSED_CALLS = [
    ((), {"x": "query"}, False),
    ((None,), {"x": "__class__"}, False),
    ((), {"x": ("__class__", "sum")}, False),
    ((), {"x": ["sum", "__sizeof__"]}, False),
    ((), {"x": "__class__"}, True),
    ((), {"x": ("v", "__sizeof__")}, True),
    ((), {"x": ("_mgr", "sum")}, True),
    ((), {"func": "eval"}, True),
    ((), {"arg": "__class__"}, True),
    (("sum", None, "__class__"), {}, True),
    (("sum",), {"axis": "_mgr"}, True),
    (("sum",), {"weights": ["a", "_b"]}, True),
    (("shift",), {}, True),
    ((), {"x": ("v", "shift")}, True),
]
ALLOWED_CALLS = [
    (("sum",), {"axis": "index"}, True),
    (("sum", "columns"), {}, True),
    (("rank",), {"method": "dense"}, True),
    ((), {"total": ("v", "sum"), "axis": "index"}, True),
    ((None,), {"total": "sum"}, False),
    ((["sum", "max"],), {}, False),
    ((len, 0), {"key": "value"}, True),
]


@pytest.mark.parametrize(("args", "kwargs", "pairs"), REFUSED_CALLS)
def test_a_dispatching_call_is_checked_in_every_argument(args, kwargs, pairs):
    with pytest.raises(PermissionError, match="sandbox: pandas"):
        check_call(
            args, kwargs, "func", frozenset({"axis"}), aggregates=True, pairs=pairs, reserved=frozenset({"shift"})
        )


@pytest.mark.parametrize(("args", "kwargs", "pairs"), ALLOWED_CALLS)
def test_named_aggregations_labels_and_options_pass_the_dispatch_check(args, kwargs, pairs):
    check_call(args, kwargs, "func", frozenset({"axis"}), aggregates=True, pairs=pairs, reserved=frozenset({"shift"}))


def test_the_function_is_checked_at_its_own_position():
    check_call((1, "ffill", None, "D"), {}, "fill_method", position=1)
    for args in ((1, "__class__"), (1, "ffill", None, "_freq")):
        with pytest.raises(PermissionError, match="sandbox: pandas"):
            check_call(args, {}, "fill_method", position=1)


def test_keywords_are_named_aggregations_only_without_a_function():
    check_call(("sum",), {"x": "query"}, "func", aggregates=True)
    check_call((), {"x": "query"}, "func", aggregates=False)
    with pytest.raises(PermissionError, match="'query'"):
        check_call((), {"x": "query"}, "func", aggregates=True)


def test_a_label_lookup_answers_public_names_only():
    pd = pytest.importorskip("pandas")
    released = pd.Series.__getattr__
    series = pd.Series([{"data": 1}, 2], index=["__array_interface__", "ok"])
    assert released(series, "__array_interface__") == {"data": 1}
    lookup = public_attribute_lookup(released)
    with pytest.raises(AttributeError, match="'Series' object has no attribute '__array_interface__'"):
        lookup(series, "__array_interface__")
    assert lookup(series, "ok") == 2


def test_hardening_stops_numpy_reading_a_protocol_off_a_label():
    pytest.importorskip("pandas")
    probe = subprocess.run(
        [sys.executable, "-c", HARDEN_PROBE], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=120
    )
    before, after, lookups, private, public = json.loads(probe.stdout)
    assert (before, after) == ("u", "O")
    assert lookups == {"NDFrame": True, "GroupBy": True, "BaseWindow": True, "Resampler": True}
    assert private == [False] * 8
    assert public == [0, [3, 4], [3, 4], [3.0, 4.0]]


def test_only_the_pinned_pandas_and_numpy_releases_score_items(monkeypatch):
    monkeypatch.setenv(CONTAINER_MARKER, "1")
    pins = f"install pandas=={VERSION} numpy=={NUMPY_VERSION}"
    assert (VERSION, NUMPY_VERSION) == ("2.3.3", "2.5.5")
    for stale in ({"pandas": "2.2.0", "numpy": NUMPY_VERSION}, {"pandas": VERSION, "numpy": "2.4.6"}):
        monkeypatch.setattr(sandbox.importlib.metadata, "version", stale.get)
        sandbox.pandas_directory.cache_clear()
        try:
            with pytest.raises(RuntimeError, match=pins):
                run_in_sandbox("def solve():\n    return 1\n", "", [[]], imports=("numpy", "pandas"))
        finally:
            sandbox.pandas_directory.cache_clear()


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
