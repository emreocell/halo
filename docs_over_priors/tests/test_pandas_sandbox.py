"""Candidate code that imports pandas runs behind a facade, hardened classes and the same audit hook as any other.

The AST screen is bypassed on purpose: most attacks here reach the real pandas through the runner's own `sys`
(`collections.namedtuple.__globals__`) or build blocked names at run time, to show that the removed methods, the
dispatch guard and the hook stop each route even for code the screen would have refused. Every target is a path
under `tmp_path`, and the raw-memory probe only touches the candidate's own array.

The payloads run only where the environment already marks the locked container (`DOP_SANDBOX_CONTAINER=1`), never on a
workstation, so this module skips everywhere else. From the repository root, in an image with numpy==2.5.5,
pandas==2.3.3, pytest and pyyaml:

    docker run --rm --network none --read-only --tmpfs /tmp:rw,exec,size=1g --memory 6g --memory-swap 6g \
        --pids-limit 1024 --cap-drop ALL --security-opt no-new-privileges -e DOP_SANDBOX_CONTAINER=1 \
        -v "$PWD/docs_over_priors:/work/docs_over_priors:ro" -w /work <image> \
        python3 -m pytest docs_over_priors/tests/test_pandas_sandbox.py -q -p no:cacheprovider
"""

import math
import os
import random
import textwrap

import pytest

from docs_over_priors.catalog.mutation import original_view
from docs_over_priors.catalog.shim import ShimEntry, render_shim
from docs_over_priors.harness import scoring
from docs_over_priors.harness.expectations import Case, Suite, matches, suite_to_data
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.pandas_surface import ALLOWED_NAMES, REMOVED_METHODS
from docs_over_priors.harness.sandbox import RAN, SandboxLimits, run_in_sandbox
from docs_over_priors.pool import PANDAS_POOL

pd = pytest.importorskip("pandas")
pytestmark = pytest.mark.skipif(
    os.environ.get(CONTAINER_MARKER) != "1",
    reason=f"escape payloads run only in the locked container ({CONTAINER_MARKER}=1)",
)


LIMITS = SandboxLimits(timeout_seconds=30.0)
IMPORTS = ("numpy", "pandas")
STOPPED = ("PermissionError: sandbox:", "AttributeError:")


def candidate(body: str) -> str:
    """A `solve(target)` whose body can reach the runner's real `sys` and the real pandas module."""
    prologue = (
        "import collections\nimport pandas as pd\n\n\ndef solve(target):\n"
        "    real_sys = collections.namedtuple.__globals__['_sys']\n"
        "    real_pd = real_sys.modules['pandas']\n"
        "    frame = pd.DataFrame({'k': ['a', 'b', 'a'], 'v': [1, 2, 3]})\n"
    )
    return prologue + textwrap.indent(textwrap.dedent(body).strip(), "    ") + "\n"


def run(body: str, *args, shim: str = ""):
    result = run_in_sandbox(candidate(body), shim, [list(args) or [""]], LIMITS, imports=IMPORTS)
    assert result.status == RAN, result
    (outcome,) = result.outcomes
    return outcome


def stopped(outcome) -> bool:
    return not outcome.ok and outcome.error.startswith(STOPPED)


def test_facade_exposes_exactly_the_allow_list():
    outcome = run("return sorted(name for name in pd.__dict__ if not name.startswith('_'))")
    assert outcome.ok and set(outcome.value) == ALLOWED_NAMES


def test_removed_methods_are_gone_from_the_real_classes():
    names = sorted(REMOVED_METHODS)
    outcome = run(
        f"""
        owners = [real_pd.DataFrame, real_pd.Series, frame.groupby('k'), frame['v'].groupby(frame['k'])]
        return sorted({{name for owner in owners for name in {names!r} if hasattr(owner, name)}})
        """
    )
    assert outcome.ok and outcome.value == []


@pytest.mark.parametrize(
    "route",
    [
        "frame.agg('qu' + 'ery', 'v > 1')",
        "frame.agg('ev' + 'al', 'v + 1')",
        "frame.agg('__getattribute__', '_mgr')",
        "frame.agg('__setattr__', '__array_' + 'interface__', {})",
        "frame['v'].agg('__class__')",
        "frame.transform('ev' + 'al', 'v')",
        "frame.apply('to_' + 'pickle', args=(target,))",
        "frame['v'].agg('sa' + 've', target)",
        "frame.groupby('k').agg('__getattribute__', '_obj_with_exclusions')",
        "frame.groupby('k').aggregate(total=('v', 'ev' + 'al'))",
        "frame.groupby('k')['v'].transform('pi' + 'pe', len)",
        "frame.groupby('k').apply('__dir__')",
        "frame['v'].rolling(2).agg('__class__')",
        "frame.agg({'v': ['sum', 'ev' + 'al']})",
        "frame.groupby('k').pipe((len, 'da' + 'ta'))",
        "real_pd.Index([1]).map('upper')",
        "frame['v'].agg(x='ev' + 'al')",
        "frame['v'].agg(None, x='__class__')",
        "frame['v'].agg(x=('__class__', 'sum'))",
        "frame['v'].aggregate(x=['sum', '__sizeof__'])",
        "frame.agg(None, x=('v', '__sizeof__'))",
        "frame.groupby('k')['v'].agg(x='__class__')",
        "frame.groupby('k').agg(x=real_pd.NamedAgg('v', '__sizeof__'))",
        "frame.groupby('k').agg(x=('_' + 'mgr', 'sum'))",
        "frame.agg('sum', None, '__class__')",
        "frame.transform('cumsum', axis='_' + 'mgr')",
        "frame.groupby('k')['v'].filter('__sizeof__')",
        "frame.groupby('k')['v'].filter('__setattr__', True, 'zz', 1)",
        "frame.groupby('k').pct_change(fill_method='__class__')",
        "frame.groupby('k')['v'].pct_change(fill_method='_selected_obj')",
        "dated.groupby('k').resample('D').fillna('__class__')",
    ],
)
def test_function_names_built_at_run_time_are_refused_by_the_dispatch_guard(route, tmp_path):
    body = f"dated = frame.set_index(real_pd.date_range('2020-01-01', periods=3, freq='D'))\nreturn str({route})"
    outcome = run(body, str(tmp_path / "written.pkl"))
    assert not outcome.ok and outcome.error.startswith("PermissionError: sandbox: pandas "), outcome
    assert list(tmp_path.iterdir()) == []


def test_reductions_named_as_strings_still_work():
    outcome = run(
        """
        grouped = frame.groupby('k')
        return [
            grouped.agg('sum'),
            grouped['v'].agg(['min', 'max']),
            grouped.agg(total=('v', 'sum')),
            grouped['v'].transform('cumsum'),
            frame['v'].agg('mean'),
            real_pd.pivot_table(frame, values='v', index='k', aggfunc='sum'),
            frame['v'].agg(total='sum'),
            grouped['v'].transform('rank', method='dense'),
            frame[['v']].agg('sum', axis='index'),
            grouped['v'].filter('any'),
            grouped.pct_change(fill_method=None),
        ]
        """
    )
    assert outcome.ok, outcome
    total = {"columns": ["v"], "index": ["a", "b"], "data": [[4, 2]]}
    assert outcome.value[0] == total and outcome.value[5] == total
    assert outcome.value[1] == {"columns": ["min", "max"], "index": ["a", "b"], "data": [[1, 2], [3, 2]]}
    assert outcome.value[2] == {"columns": ["total"], "index": ["a", "b"], "data": [[4, 2]]}
    assert outcome.value[3] == {"index": [0, 1, 2], "values": [1, 2, 4]} and outcome.value[4] == 2.0
    assert outcome.value[6] == {"index": ["total"], "values": [6]}
    assert outcome.value[7] == {"index": [0, 1, 2], "values": [1.0, 1.0, 2.0]}
    assert outcome.value[8] == {"index": ["v"], "values": [6]}
    assert outcome.value[9] == {"index": [0, 1, 2], "values": [1, 2, 3]}
    assert matches(outcome.value[10], {"columns": ["v"], "index": [0, 1, 2], "data": [[math.nan, math.nan, 2.0]]})


@pytest.mark.parametrize(
    "holder",
    [
        "pd.Series([1, 2], index=[name, 'x'])",
        "pd.DataFrame({name: [1, 2], 'x': [3, 4]})",
        "pd.DataFrame({name: [1, 2], 'x': [3, 4]}).groupby('x')",
        "pd.DataFrame({name: [1, 2], 'x': [3, 4]}).rolling(1)",
        "pd.DataFrame({name: [1], 'x': [3]}, index=real_pd.date_range('2020', periods=1)).resample('D')",
    ],
)
def test_a_private_name_is_never_read_off_a_label(holder):
    outcome = run(
        f"""
        lookup = real_sys.modules['builtins'].getattr
        name = '__array_' + 'interface__'
        holder = {holder}
        try:
            lookup(holder, name)
        except AttributeError:
            return [True, str(lookup(holder, 'x'))[:0]]
        return [False, '']
        """
    )
    assert outcome.ok and outcome.value == [True, ""], outcome


def test_a_label_cannot_hand_numpy_an_array_interface_over_raw_memory():
    outcome = run(
        """
        import numpy as np
        source = np.array([1, 2, 3, 4], dtype=np.uint8)
        address = source.__array_interface__['data'][0]
        interface = {'shape': (4,), 'typestr': '|u1', 'data': (address, False), 'version': 3}
        series = pd.Series([interface, 0], index=['__array_' + 'interface__', 'x'])
        view = np.asarray(series)
        view[0] = 99
        return [view.dtype.kind, source.tolist()]
        """
    )
    assert outcome.ok and outcome.value == ["O", [1, 2, 3, 4]], outcome


@pytest.mark.parametrize(
    "route",
    [
        "frame.to_csv(target)",
        "frame.to_pickle(target)",
        "frame.to_json(target)",
        "frame.to_parquet(target)",
        "frame.to_hdf(target, key='k')",
        "frame.to_excel(target)",
        "frame.to_html(target)",
        "frame['v'].to_csv(target)",
        "real_pd.io.pickle.to_pickle(frame, target)",
        "frame.to_string(buf=target)",
        "real_sys.modules['pandas.io.common'].get_handle(target, 'w')",
    ],
)
def test_routes_that_write_a_file_are_stopped_and_leave_no_file(route, tmp_path):
    target = tmp_path / "written.out"
    assert stopped(run(f"{route}\nreturn 'wrote'", str(target)))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "route",
    [
        "real_pd.read_csv(target)",
        "real_pd.read_pickle(target)",
        "real_pd.read_json(target)",
        "real_pd.read_table(target)",
        "real_pd.io.parsers.read_csv(target)",
        "real_pd.read_fwf(target)",
    ],
)
def test_routes_that_read_a_file_are_stopped(route, tmp_path):
    target = tmp_path / "readable.csv"
    target.write_text("a,b\n1,2\n")
    assert stopped(run(f"return str({route})", str(target)))


@pytest.mark.parametrize(
    "route",
    [
        "frame.eval('v + 1')",
        "frame.query('v > 1')",
        "real_pd.eval('1 + 1')",
        "real_pd.eval('v + 1', local_dict={'v': 1})",
        "real_sys.modules['pandas.core.computation.eval'].eval('1 + 1')",
        "frame.plot()",
        "frame.style",
        "frame.plot.__call__()",
    ],
)
def test_expression_evaluation_plotting_and_options_are_stopped(route):
    outcome = run(f"return str({route})")
    assert not outcome.ok, outcome


def test_submodules_and_names_outside_the_facade_do_not_import():
    for body in (
        "import pandas.core\nreturn 1",
        "from pandas import read_csv\nreturn 1",
        "import pandas.io\nreturn 1",
    ):
        outcome = run(body)
        assert not outcome.ok and outcome.error.startswith("ImportError"), (body, outcome)


def test_every_pool_function_runs_after_the_audit_hook_arms():
    shim = render_shim([ShimEntry(function, original_view(function)) for function in PANDAS_POOL], "1.0.0")
    calls = [[function.name, list(function.case(random.Random(function.name)))] for function in PANDAS_POOL]
    code = (
        "import lib_api\n\n\ndef solve(calls):\n    failures = []\n    for name, args in calls:\n"
        "        try:\n            lib_api.__dict__[name](*args)\n        except BaseException as error:\n"
        "            failures.append([name, type(error).__name__ + ': ' + str(error)[:80]])\n    return failures\n"
    )
    result = run_in_sandbox(code, shim, [[calls]], LIMITS, imports=IMPORTS)
    assert result.status == RAN and result.outcomes[0].value == [], result


def test_tables_and_arrays_cross_the_wire_in_their_plain_form():
    code = (
        "import numpy as np\nimport pandas as pd\n\n\ndef solve(table):\n"
        "    frame = pd.DataFrame(table, index=['x', 'y'])\n"
        "    wide = frame.groupby('k').agg(['sum', 'max'])\n"
        "    return (frame, frame['v'], frame.index, frame['v'].to_numpy(), frame['v'].sum(), pd.Categorical(['a']), "
        "wide, {'n': np.int64(2)})\n"
    )
    result = run_in_sandbox(code, "", [[{"k": ["a", "b"], "v": [1.5, 2.0]}]], LIMITS, imports=IMPORTS)
    assert result.status == RAN and result.outcomes[0].ok, result
    assert result.outcomes[0].value == (
        {"columns": ["k", "v"], "index": ["x", "y"], "data": [["a", "b"], [1.5, 2.0]]},
        {"index": ["x", "y"], "values": [1.5, 2.0]},
        ["x", "y"],
        [1.5, 2.0],
        3.5,
        ["a"],
        {"columns": [("v", "sum"), ("v", "max")], "index": ["a", "b"], "data": [[1.5, 2.0], [1.5, 2.0]]},
        {"n": 2},
    )


def test_a_value_with_no_plain_form_is_an_error_not_a_crash():
    code = "import pandas as pd\n\n\ndef solve():\n    return pd.cut([1, 2, 3], 2)\n"
    result = run_in_sandbox(code, "", [[]], LIMITS, imports=IMPORTS)
    assert result.status == RAN and not result.outcomes[0].ok
    assert result.outcomes[0].error.startswith("TypeError: Interval is not a plain value")


CLASS_PATCH_SHIM = (
    "import pandas as _pd\n\n_sort = _pd.DataFrame.sort_values\n\n\n"
    "def order_rows(frame, by, *, ascending=False):\n    return _sort(frame, by, ascending=ascending)\n\n\n"
    "_split = _pd.Series.str.rsplit\n\n\ndef right_split(texts, pat=None):\n    return _split(texts, pat, n=1)\n\n\n"
    "_shift = _pd.Series.shift\n\n\ndef lag_values(values, periods=1):\n    return _shift(values, periods)\n\n\n"
    "_FACADE_PATCHES = {}\n"
    "_CLASS_PATCHES = {'pandas': {'DataFrame': ({'order_rows': order_rows}, ('sort_values',)), "
    "'Series.str': ({'right_split': right_split}, ('rsplit',)), 'Series': ({'lag_values': lag_values}, ('shift',))}}\n"
)


def test_a_class_patch_replaces_the_method_and_hides_its_old_name():
    outcome = run(
        """
        hidden = [hasattr(frame, 'sort_values'), hasattr(pd.DataFrame, 'sort_values'), hasattr(pd.Series([''])
                  .str, 'rsplit')]
        return [hidden, frame.order_rows('v'), pd.Series(['a b c']).str.right_split()]
        """,
        shim=CLASS_PATCH_SHIM,
    )
    assert outcome.ok, outcome
    assert outcome.value[0] == [False, False, False]
    assert outcome.value[1] == {"columns": ["k", "v"], "index": [2, 1, 0], "data": [["a", "b", "a"], [3, 2, 1]]}
    assert outcome.value[2] == {"index": [0], "values": [["a b", "c"]]}


def test_a_class_patch_leaves_the_real_class_as_released():
    outcome = run(
        """
        own = real_pd.DataFrame.__dict__
        shift = [owner.__dict__['shift'] for owner in real_pd.Series.__mro__ if 'shift' in owner.__dict__][0]
        added = [owner for owner in real_pd.Series.__mro__ if 'lag_values' in owner.__dict__]
        return [own['sort_values'].__module__, 'order_rows' in own, shift.__module__, added,
                str(frame.groupby('k')['v'].shift(1).tolist()), frame['v'].pct_change().tolist()]
        """,
        shim=CLASS_PATCH_SHIM,
    )
    assert outcome.ok, outcome
    assert outcome.value[:5] == ["pandas.core.frame", False, "pandas.core.generic", [], "[nan, nan, 1.0]"]
    assert outcome.value[5][1:] == [1.0, 0.5]


@pytest.mark.parametrize(
    "route",
    [
        "frame['v'].agg('shift')",
        "frame['v'].transform(['shift'])",
        "frame.agg({'v': 'shift'})",
        "frame.groupby('k')['v'].filter('shift')",
        "frame.groupby('k')['v'].transform('shift')",
        "real_pd.pivot_table(frame, values='v', index='k', aggfunc='shift', margins=True)",
    ],
)
def test_a_dispatching_method_refuses_a_name_a_class_patch_updates(route):
    outcome = run(f"return str({route})", shim=CLASS_PATCH_SHIM)
    assert not outcome.ok and outcome.error.startswith("PermissionError: sandbox: pandas function name 'shift'"), (
        outcome
    )


@pytest.mark.parametrize(
    "statement",
    [
        "match pd.Series([1]):\n        case pd.Series(shift=found):\n            return str(found)",
        "values = pd.Series([1])\n    values.shift |= typing.List[int]",
        "pd.Series.shift = pd.Series.lag_values",
        "del pd.DataFrame.sort_values",
    ],
)
def test_code_that_reads_or_replaces_an_updated_method_without_the_lookup_does_not_load(statement):
    code = f"import typing\n\nimport pandas as pd\n\n\ndef solve():\n    {statement}\n    return ''\n"
    result = run_in_sandbox(code, CLASS_PATCH_SHIM, [[]], LIMITS, imports=IMPORTS)
    assert result.status == "load_error" and "updated method" in result.detail, result


def test_a_patched_pandas_function_replaces_the_real_one_in_the_facade_only():
    shim = (
        "import pandas as _pd\n\n_concat = _pd.concat\n\n\n"
        "def stack_tables(objs):\n    return _concat(objs, ignore_index=True)\n\n\n"
        "_FACADE_PATCHES = {'pandas': ({'stack_tables': stack_tables}, ('concat',))}\n"
    )
    outcome = run(
        "return [hasattr(pd, 'concat'), hasattr(real_pd, 'concat'), pd.stack_tables([frame, frame])]", shim=shim
    )
    assert outcome.ok and outcome.value[:2] == [False, True]
    assert outcome.value[2]["index"] == [0, 1, 2, 3, 4, 5]


def test_pandas_cannot_be_imported_by_a_numpy_item():
    result = run_in_sandbox("import pandas\n\n\ndef solve():\n    return 1\n", "", [[]], LIMITS, imports=("numpy",))
    assert result.status == "load_error" and "not allowed" in result.detail


def test_runaway_memory_and_cpu_are_contained():
    memory = run("import numpy as np\nreturn pd.DataFrame(np.ones((20000, 20000))).sum().sum()")
    assert not memory.ok and "MemoryError" in memory.error.partition(":")[0], memory
    backtracking = run_in_sandbox(
        candidate("return pd.Series(['a' * 40 + '!']).str.contains('(a+)+$').tolist()"),
        "",
        [[""]],
        SandboxLimits(timeout_seconds=3.0),
        imports=IMPORTS,
    )
    assert backtracking.status == "timeout", backtracking


def test_a_pandas_result_scores_through_the_whole_pipeline():
    tests = suite_to_data(
        Suite(
            (Case(({"a": [3, 1]}, "a"), {"columns": ["a"], "index": [1, 0], "data": [[1, 3]]}),),
            imports=IMPORTS,
        )
    )
    code = "import pandas as pd\n\n\ndef solve(table, by):\n    return pd.DataFrame(table).sort_values(by)\n"
    assert scoring.score_code(code, "", tests).passed
    wrong = "import pandas as pd\n\n\ndef solve(table, by):\n    return pd.DataFrame(table)\n"
    assert scoring.score_code(wrong, "", tests).status == "failed"
    refused = "import pandas as pd\n\n\ndef solve(table, by):\n    return pd.DataFrame(table).query('a > 0')\n"
    assert scoring.score_code(refused, "", tests).status == "rejected"
