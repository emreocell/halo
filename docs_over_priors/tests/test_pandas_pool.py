"""The pandas pool: each function is its pandas callable, stays out of default builds and yields accepted items."""

import copy
import inspect
import math
import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from docs_over_priors.build import cli
from docs_over_priors.build.conflict_filter import check_conflict, check_control
from docs_over_priors.build.splits import BOTH_POOLS, SPLITS, split_functions, split_pairs
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.catalog.arg_order import ARG_ORDER
from docs_over_priors.catalog.in_place import (
    IN_PLACE,
    IN_PLACE_TARGETS,
    MODULE,
    NUMPY_IN_PLACE_TARGETS,
    PANDAS_IN_PLACE_TARGETS,
    STDLIB_IN_PLACE_TARGETS,
    documented_view,
    is_method,
)
from docs_over_priors.catalog.mutation import original_view
from docs_over_priors.catalog.shim import ShimEntry, render_in_place_shim
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.data_pipeline.leakage import LeakageError, check_train_items
from docs_over_priors.harness import wire
from docs_over_priors.harness.expectations import matches, suite_from_data
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.pandas_surface import ALLOWED_NAMES
from docs_over_priors.harness.sandbox import RAN, SandboxLimits, run_in_sandbox
from docs_over_priors.harness.scoring import score_code
from docs_over_priors.harness.screening import ALLOWED_IMPORTS, find_violations
from docs_over_priors.pool import NUMPY_POOL, PANDAS_BY_NAME, PANDAS_LIBRARY, PANDAS_POOL, POOL, pool_of

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")


@pytest.fixture(autouse=True)
def locked_container(monkeypatch):
    """The payloads here are benign and run in tmp directories; the marker stands in for the container."""
    monkeypatch.setenv(CONTAINER_MARKER, "1")


DRAWS = 30
TYPES = wire.result_types(np, pd)
# Parameters every item passes that pandas still gives a default (see `PANDAS_IN_PLACE_TARGETS`).
REQUIRED_DESPITE_A_DEFAULT = {
    "fillna": {"value"},
    "replace": {"to_replace", "value"},
    "mask": {"other"},
    "pivot_table": {"values", "index", "columns"},
    "melt": {"id_vars", "value_vars"},
}
# How the real callable behind a function without an in-place target is called.
MODULE_ONLY = {
    "difference": lambda values, *rest, **options: pd.Index(values).difference(*rest, **options),
    "union": lambda values, *rest, **options: pd.Index(values).union(*rest, **options),
    "get_indexer": lambda values, *rest, **options: pd.Index(values).get_indexer(*rest, **options),
    "get_loc": lambda values, *rest, **options: pd.Index(values).get_loc(*rest, **options),
    "duplicated": lambda values, *rest, **options: pd.Index(values).duplicated(*rest, **options),
    "rolling_mean": lambda values, window, min_periods=None, center=False: pd.Series(values)
    .rolling(window, min_periods=min_periods, center=center)
    .mean(),
    "groupby_agg": lambda frame, by, func, sort=True, dropna=True: pd.DataFrame(frame)
    .groupby(by, sort=sort, dropna=dropna)
    .agg(func),
}
BUILT = {"DataFrame": pd.DataFrame, "Series": pd.Series, "Series.str": lambda values: pd.Series(values).str}


def owner_of(name: str):
    target = PANDAS_IN_PLACE_TARGETS[name]
    owner = pd
    for part in filter(None, target.receiver.split(".")):
        owner = getattr(owner, part)
    return owner


def real_call(function, args: tuple, kwargs: dict):
    if function.name in MODULE_ONLY:
        return MODULE_ONLY[function.name](*args, **kwargs)
    target = PANDAS_IN_PLACE_TARGETS[function.name]
    built = dict(target.inputs)
    named = dict(zip((param.name for param in function.params), args, strict=False))
    args = tuple(
        (pd.DataFrame(value) if built[name] == "DataFrame" else [pd.DataFrame(table) for table in value])
        if name in built
        else value
        for name, value in named.items()
    )
    real = getattr(owner_of(function.name), target.attribute)
    if target.receiver:
        return real(BUILT[target.receiver](args[0]), *args[1:], **kwargs)
    return real(*args, **kwargs)


def plain(value):
    return wire.plainify(value, *TYPES)


def same(actual, expected) -> bool:
    if isinstance(expected, tuple | list):
        return type(actual) is type(expected) and len(actual) == len(expected) and all(map(same, actual, expected))
    if isinstance(expected, pd.DataFrame | pd.Series | pd.Index):
        return type(actual) is type(expected) and actual.equals(expected) and matches(plain(actual), plain(expected))
    if isinstance(expected, np.ndarray):
        return (
            type(actual) is np.ndarray and actual.dtype == expected.dtype and matches(plain(actual), plain(expected))
        )
    return type(actual) is type(expected) and actual == expected


@pytest.mark.parametrize("function", PANDAS_POOL, ids=lambda function: function.name)
def test_every_function_behaves_exactly_like_its_pandas_callable(function):
    original, rng = function.load(), random.Random(function.name)
    for _ in range(DRAWS):
        args = function.case(rng)
        assert same(original(*copy.deepcopy(args)), real_call(function, copy.deepcopy(args), {})), args
        for param in function.default_params:
            flipped = {param.name: param.flipped_default}
            assert same(original(*copy.deepcopy(args), **flipped), real_call(function, copy.deepcopy(args), flipped))


@pytest.mark.parametrize("function", PANDAS_POOL, ids=lambda function: function.name)
def test_spelling_out_every_default_changes_nothing_and_every_flip_is_another_valid_value(function):
    original, rng = function.load(), random.Random(function.name)
    defaults = {param.name: param.default for param in function.default_params}
    changed = {param.name: False for param in function.default_params}
    for _ in range(DRAWS):
        args = function.case(rng)
        released = plain(original(*copy.deepcopy(args)))
        assert matches(plain(original(*copy.deepcopy(args), **defaults)), released)
        for param in function.default_params:
            assert param.flipped_default != param.default
            flipped = plain(original(*copy.deepcopy(args), **{param.name: param.flipped_default}))
            changed[param.name] |= not matches(flipped, released)
    assert all(changed.values()), changed


@pytest.mark.parametrize("name", sorted(PANDAS_IN_PLACE_TARGETS))
def test_an_updated_signature_keeps_the_real_names_defaults_and_positions(name):
    function, target = PANDAS_BY_NAME[name], PANDAS_IN_PLACE_TARGETS[name]
    real = list(inspect.signature(getattr(owner_of(name), target.attribute)).parameters.values())
    real = real[1:] if target.receiver else real
    exposed = function.params[1:] if target.receiver else function.params
    by_name = {param.name: param for param in real}
    positional = [param.name for param in exposed if param.name not in target.keyword_only]
    for param in exposed:
        found = by_name[param.name]
        if param.has_default:
            assert (
                found.default is param.default
                or found.default == param.default
                or (repr(found.default) == "<no_default>")
            ), (param.name, found.default)
        elif found.default is not inspect.Parameter.empty:
            assert param.name in REQUIRED_DESPITE_A_DEFAULT[name]
        if found.kind is inspect.Parameter.KEYWORD_ONLY:
            assert param.name in target.keyword_only
    real_positional = [param.name for param in real if param.kind is not inspect.Parameter.KEYWORD_ONLY]
    assert real_positional[: len(positional)] == positional
    assert set(target.keyword_only) <= {param.name for param in exposed if param.has_default}


@pytest.mark.parametrize("function", PANDAS_POOL, ids=lambda function: function.name)
def test_results_cross_the_wire_and_cases_are_deterministic(function):
    original = function.load()
    first, second = random.Random(7), random.Random(7)
    for _ in range(DRAWS):
        args = function.case(first)
        assert args == function.case(second)
        assert wire.decode(wire.encode(list(args))) == list(args)
        value = plain(original(*copy.deepcopy(args)))
        assert matches(wire.decode(wire.encode(value)), value)


def test_tables_have_one_plain_form_with_labels_and_typed_values():
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", None], "a2": [0.5, float("nan")]}, index=["p", "q"])
    frame.columns = ["a", "b", "a"]
    converted = plain((frame, frame["b"], frame.index, frame["b"].to_numpy(), np.int64(4)))
    assert matches(
        converted,
        (
            {"columns": ["a", "b", "a"], "index": ["p", "q"], "data": [[1, 2], ["x", None], [0.5, float("nan")]]},
            {"index": ["p", "q"], "values": ["x", None]},
            ["p", "q"],
            ["x", None],
            4,
        ),
    )
    assert not matches(converted[0], {**converted[0], "data": [[1.0, 2.0], ["x", None], [0.5, float("nan")]]})
    grouped = pd.DataFrame({"k": ["a"], "v": [1]}).groupby("k").agg(["sum"])
    assert plain(grouped)["columns"] == [("v", "sum")]
    assert wire.plainify(frame, *wire.result_types(np, None)) is frame
    assert wire.result_types(None, None) == ((), ())


def test_names_and_aliases_are_unique_across_the_pools_and_free_on_their_owner():
    names = [function.name for function in PANDAS_POOL]
    aliases = [alias for function in PANDAS_POOL for alias in function.aliases]
    others = {function.name for function in (*POOL, *NUMPY_POOL)}
    other_aliases = {alias for function in (*POOL, *NUMPY_POOL) for alias in function.aliases}
    assert len(set(names)) == len(names) and len(set(aliases)) == len(aliases)
    assert not set(names) & others and not set(aliases) & (others | other_aliases | set(names))
    assert all(len(function.aliases) >= 2 for function in PANDAS_POOL)
    assert 20 <= len(PANDAS_POOL) <= 30
    assert {function.library for function in PANDAS_POOL} == {PANDAS_LIBRARY} == {"pandas"}
    assert all(pool_of(function) is PANDAS_POOL for function in PANDAS_POOL)
    for name in PANDAS_IN_PLACE_TARGETS:
        assert not [alias for alias in PANDAS_BY_NAME[name].aliases if hasattr(owner_of(name), alias)]


def test_targets_are_methods_or_facade_functions_and_never_an_index_method():
    assert set(PANDAS_IN_PLACE_TARGETS) <= set(PANDAS_BY_NAME)
    assert IN_PLACE_TARGETS == {**STDLIB_IN_PLACE_TARGETS, **NUMPY_IN_PLACE_TARGETS, **PANDAS_IN_PLACE_TARGETS}
    for name, target in PANDAS_IN_PLACE_TARGETS.items():
        assert target.module == "pandas" and target.attribute == name and len(target.scenarios) >= 2
        assert target.receiver in ("", "DataFrame", "Series", "Series.str")
        assert target.receiver or name in ALLOWED_NAMES
        assert callable(getattr(owner_of(name), name))
    entry_points = [scenario.entry_point for target in IN_PLACE_TARGETS.values() for scenario in target.scenarios]
    assert len(set(entry_points)) == len(entry_points)
    assert not set(entry_points) & (ALLOWED_NAMES | {"pandas", "numpy"})


def test_a_documented_method_leaves_out_its_object_and_describes_built_inputs():
    sort_values = PANDAS_BY_NAME["sort_values"]
    view = documented_view(sort_values, original_view(sort_values))
    assert [param.name for param in view.params] == ["by", "ascending", "na_position"]
    assert view.signature() == "by, *, ascending=True, na_position='last'"
    merge = PANDAS_BY_NAME["merge"]
    described = {param.name: param.description for param in documented_view(merge, original_view(merge)).params}
    assert described["left"] == described["right"] == "a DataFrame"


@pytest.mark.parametrize("name", ["between", "replace", "mask"])
def test_arg_order_keeps_the_object_a_method_is_called_on_first(name):
    function = PANDAS_BY_NAME[name]
    assert is_method(function) and ARG_ORDER.is_eligible(function)
    for seed in range(12):
        mutation = ARG_ORDER.mutate(function, random.Random(seed))
        assert mutation.view.params[0].name == "values"
        assert mutation.reference_call.args[0] == "<values>"
        assert "values" not in mutation.changelog
    assert not ARG_ORDER.is_eligible(PANDAS_BY_NAME["sort_values"])
    assert not ARG_ORDER.is_eligible(PANDAS_BY_NAME["union"])


def test_the_default_pools_never_select_pandas():
    for split in SPLITS:
        for pools in ("stdlib", BOTH_POOLS):
            assert all(
                function.library != PANDAS_LIBRARY
                for family in FAMILIES
                for presentation in (MODULE, IN_PLACE)
                for function in split_functions(family, split, presentation, pools)
            )
            assert all(name not in PANDAS_BY_NAME for _, name in split_pairs(split, pools))


def test_every_train_family_draws_pandas_functions():
    for family in ("rename", "arg_order", "default_flip", "return_shape", "index_base"):
        assert split_functions(family, "train", MODULE, "pandas") or split_functions(family, "eval", MODULE, "pandas")
    in_place = {family: split_functions(family, "train", IN_PLACE, "pandas") for family in FAMILIES}
    assert in_place["rename"] and in_place["default_flip"] and in_place["arg_order"]


def test_leakage_checks_see_the_pandas_pairs():
    (family, function), *_ = sorted(split_pairs("eval", "pandas") - split_pairs("train", "pandas"))
    row = {"id": "x", "split": "train", "seed": 5, "family": family, "function": function, "meta": {"steps": []}}
    with pytest.raises(LeakageError, match="outside the train pairs"):
        check_train_items([row])
    (family, function), *_ = sorted(split_pairs("train", "pandas"))
    check_train_items([{**row, "family": family, "function": function}])


GENERATED = [
    (family, function.name, 31 + index)
    for family in ("rename", "arg_order", "default_flip", "return_shape", "index_base")
    for index, function in enumerate(split_functions(family, "train", MODULE, "pandas")[:3])
]


def generated(job, presentation):
    family, name, seed = job
    item = generate_item(FAMILIES[family], PANDAS_BY_NAME[name], seed, 3, split_pairs("train", "pandas"), presentation)
    return item, check_conflict(item)


@pytest.mark.parametrize("presentation", [MODULE, IN_PLACE])
def test_generated_pandas_items_are_deterministic_conflict_sensitive_and_opt_in(presentation):
    jobs = [job for job in GENERATED if presentation == MODULE or job[1] in PANDAS_IN_PLACE_TARGETS]
    with ThreadPoolExecutor(6) as executor:
        results = list(executor.map(lambda job: generated(job, presentation), jobs))
    accepted = [item for item, verdict in results if verdict.accepted]
    assert len(jobs) >= 8 and len(accepted) >= len(jobs) * 3 // 4, [verdict.reason for _, verdict in results]
    for item in accepted:
        assert suite_from_data(item.mutated.tests).imports == ("numpy", "pandas")
        assert check_control(item).accepted
    # Expected values can hold NaN, which never equals itself, so the two builds are compared by their text.
    assert repr(generated(jobs[0], presentation)[0]) == repr(results[0][0])


def test_an_in_place_pandas_item_builds_its_objects_and_speaks_of_pandas():
    item, verdict = generated(("rename", "sort_values", 3), IN_PLACE)
    assert verdict.accepted, verdict
    prompt = item.mutated.prompt[1]["content"]
    assert prompt.startswith("pandas update notice") and "standard" not in item.mutated.doc.lower()
    assert "=== pandas.DataFrame.sort_values -> pandas.DataFrame." in item.mutated.doc
    assert "    frame = pandas.DataFrame(frame)\n" in item.mutated.reference_solution
    assert ".sort_values(" in item.mutated.naive_solution and "_CLASS_PATCHES" in item.mutated.shim_source
    assert item.control.doc.startswith("pandas update notice") and "_CLASS_PATCHES" not in item.control.shim_source


def test_a_renamed_method_is_gone_under_the_update_and_back_without_it():
    item, verdict = generated(("rename", "value_counts", 4), IN_PLACE)
    assert verdict.accepted and verdict.naive_status == "error", verdict
    result = score_code(item.mutated.naive_solution, item.mutated.shim_source, item.mutated.tests)
    assert "AttributeError" in result.detail and "value_counts" in result.detail
    assert score_code(item.control.reference_solution, item.control.shim_source, item.control.tests).passed


# Class patches shaped like the families' updates: an argument reorder replaces `mask` and `replace` under their own
# names, and renames hide `shift` and `value_counts`.
UPDATED_SERIES_SHIM = """
import pandas as _pd

_mask = _pd.Series.mask
_replace = _pd.Series.replace
_shift = _pd.Series.shift
_value_counts = _pd.Series.value_counts


def mask(values, other, cond):
    return _mask(values, cond, other)


def replace(values, value, to_replace):
    return _replace(values, to_replace, value)


def lag_values(values, periods=1):
    return _shift(values, periods)


def tally_values(values):
    return _value_counts(values)


_FACADE_PATCHES = {}
_CLASS_PATCHES = {"pandas": {"Series": (
    {"mask": mask, "replace": replace, "lag_values": lag_values, "tally_values": tally_values},
    ("shift", "value_counts"),
)}}
"""
# pandas methods that call an updated method internally (positionally, by keyword or by its released name).
INTERNAL_CALLERS = (
    "values.combine_first(other)",
    "values.case_when([(values.isna(), 0.0)])",
    "frame.replace({'a': 2}, 7)",
    "values.pct_change(fill_method=None)",
    "frame.shift(1, axis=1)",
    "values.autocorr()",
    "words.describe().astype(str)",
    "frame.describe(include='all').astype(str)",
)
INTERNAL_CALLERS_CODE = (
    "import pandas as pd\n\n\ndef solve(index):\n"
    "    values, other = pd.Series([1.0, None, 3.0, 4.0]), pd.Series([9.0, 8.0, 7.0, 6.0])\n"
    "    frame = pd.DataFrame({'a': [1, 2, 2], 'b': [0.5, 1.5, 2.5], 'c': ['x', 'y', 'x']})\n"
    "    words = pd.Series(['x', 'y', 'x'])\n"
    f"    internal = [{', '.join(f'lambda: {expression}' for expression in INTERNAL_CALLERS)}]\n"
    "    if index < len(internal):\n"
    "        return internal[index]()\n"
    "    return [\n"
    "        values.mask(0.0, values.isna()), pd.Series([1, 2]).replace(9, 1), values.lag_values(2),\n"
    "        words.tally_values(), hasattr(values, 'shift'), hasattr(words, 'value_counts'),\n"
    "    ]\n"
)


def test_pandas_internals_keep_the_released_methods_while_the_candidate_sees_the_update():
    values, other = pd.Series([1.0, None, 3.0, 4.0]), pd.Series([9.0, 8.0, 7.0, 6.0])
    frame = pd.DataFrame({"a": [1, 2, 2], "b": [0.5, 1.5, 2.5], "c": ["x", "y", "x"]})
    words = pd.Series(["x", "y", "x"])
    namespace = {"values": values, "other": other, "frame": frame, "words": words}
    released = [wire.decode(wire.encode(plain(eval(expression, namespace)))) for expression in INTERNAL_CALLERS]  # noqa: S307
    calls = [[index] for index in range(len(INTERNAL_CALLERS) + 1)]
    limits = SandboxLimits(timeout_seconds=60.0)
    result = run_in_sandbox(INTERNAL_CALLERS_CODE, UPDATED_SERIES_SHIM, calls, limits, imports=("numpy", "pandas"))
    assert result.status == RAN, result
    *internal, updated = result.outcomes
    for expression, outcome, expected in zip(INTERNAL_CALLERS, internal, released, strict=True):
        assert outcome.ok and matches(outcome.value, expected), (expression, outcome, expected)
    assert updated.ok and matches(
        updated.value,
        [
            {"index": [0, 1, 2, 3], "values": [1.0, 0.0, 3.0, 4.0]},
            {"index": [0, 1], "values": [9, 2]},
            {"index": [0, 1, 2, 3], "values": [math.nan, math.nan, 1.0, math.nan]},
            {"index": ["x", "y"], "values": [2, 1]},
            False,
            False,
        ],
    ), updated


# The object an updated method runs on and the arguments of the call, as the update reads them; each call tells the
# update from the released method.
BYPASS_CALLS = {
    "shift": ("pd.Series([1.0, 2.0, 3.0, 4.0])", ""),
    "rank": ("pd.Series([3, 1, 2])", ""),
    "mask": ("pd.Series([1, 2, 3])", "obj > 1, obj < 3"),
    "replace": ("pd.Series([1, 2, 3])", "1, 2"),
    "fillna": ("pd.DataFrame({'a': [None, None, 1.0]})", "0"),
    "value_counts": ("pd.Series(['x', 'y', 'x', None])", ""),
    "cummax": ("pd.Series([1.0, None, 3.0, 2.0])", ""),
}
BYPASS_UPDATES = [
    *(("rename", name) for name in BYPASS_CALLS),
    ("arg_order", "mask"),
    ("arg_order", "replace"),
    *(("default_flip", name) for name in ("shift", "rank", "fillna", "value_counts", "cummax")),
]
SUITE_IMPORTS = ("numpy", "pandas")
PANDAS_IMPORTS = ALLOWED_IMPORTS | set(SUITE_IMPORTS)
BYPASS_LIMITS = SandboxLimits(timeout_seconds=60.0)


def bypass_routes(name: str, args: str) -> list[str]:
    """Calls that reach the released `name` without reading it off `obj`: a sibling class sharing the base
    implementation, a `super` object over the instance or the class, the base class from `mro()` defining it, and a
    `super` object over the instance handed to an unbound method as its receiver."""
    receiver = PANDAS_IN_PLACE_TARGETS[name].receiver
    sibling = "DataFrame" if receiver == "Series" else "Series"
    base = next(index for index, kind in enumerate(getattr(pd, receiver).mro()) if index and name in vars(kind))
    rest = f", {args}" if args else ""
    routes = [
        f"pd.{sibling}.{name}(obj{rest})",
        f"super(pd.{receiver}, obj).{name}({args})",
        f"super(pd.{receiver}, pd.{receiver}).{name}(obj{rest})",
        f"pd.{receiver}.mro()[{base}].{name}(obj{rest})",
        f"pd.{sibling}.{name}(super(pd.{receiver}, obj){rest})",
        f"pd.{receiver}.mro()[{base}].{name}(super(pd.{receiver}, obj){rest})",
    ]
    if not args:
        routes += [f"pd.{sibling}.{name}(self=obj)", f"pd.{sibling}.{name}(self=super(pd.{receiver}, obj))"]
    if name == "value_counts":
        routes.append(f"pd.Index.value_counts(obj{rest})")
    return routes


def routes_code(built: str, calls: list[str]) -> str:
    """A `solve(index)` returning the value of `calls[index]` on the object `built`."""
    return (
        "import pandas as pd\n\n\ndef solve(index):\n"
        f"    obj = {built}\n"
        f"    calls = [{', '.join(f'lambda: {call}' for call in calls)}]\n"
        "    return calls[index]()\n"
    )


@pytest.mark.parametrize(("family", "name"), BYPASS_UPDATES, ids=lambda value: value)
def test_a_released_method_reached_through_another_class_runs_the_update(family, name):
    function = PANDAS_BY_NAME[name]
    mutation = FAMILIES[family].mutate(function, random.Random(0))
    shim = render_in_place_shim([ShimEntry(function, mutation.view, mutation.shim_body)])
    built, args = BYPASS_CALLS[name]
    routes = bypass_routes(name, args)
    code = routes_code(built, [f"obj.{mutation.view.name}({args})", *routes])
    assert not find_violations(code, PANDAS_IMPORTS), find_violations(code, PANDAS_IMPORTS)
    indices = [[index] for index in range(len(routes) + 1)]
    result = run_in_sandbox(code, shim, indices, BYPASS_LIMITS, imports=SUITE_IMPORTS)
    assert result.status == RAN, result
    updated, *routed = result.outcomes
    assert updated.ok, updated
    if mutation.view.name != name:
        hidden = f"AttributeError: {PANDAS_IN_PLACE_TARGETS[name].receiver!r} object has no attribute {name!r}"
        leaks = [(route, outcome) for route, outcome in zip(routes, routed, strict=True) if outcome.error != hidden]
    else:
        released = plain(eval(f"obj.{name}({args})", {"obj": eval(built, {"pd": pd}), "pd": pd}))  # noqa: S307
        assert not matches(updated.value, released), (updated, released)
        leaks = [
            (route, outcome)
            for route, outcome in zip(routes, routed, strict=True)
            if not (outcome.ok and matches(outcome.value, updated.value))
        ]
    assert leaks == [], (updated, leaks)


def test_a_routed_method_stays_released_for_an_object_its_update_does_not_cover():
    entries = []
    for name in ("rank", "fillna"):
        function = PANDAS_BY_NAME[name]
        entries.append(ShimEntry(function, FAMILIES["default_flip"].mutate(function, random.Random(0)).view))
    calls = [
        "pd.Series.mro()[3].rank(obj)",
        "super(pd.DataFrame, obj).rank()",
        "pd.Series.fillna(obj['a'], 0)",
        "super(pd.Series, obj['a']).fillna(0)",
        "pd.Series.mro()[3].fillna(obj, 0)",
    ]
    code = routes_code("pd.DataFrame({'a': [None, None, 1.0, 3.0]})", calls)
    indices = [[index] for index in range(len(calls))]
    result = run_in_sandbox(code, render_in_place_shim(entries), indices, BYPASS_LIMITS, imports=SUITE_IMPORTS)
    assert result.status == RAN, result
    ranks = {"columns": ["a"], "index": [0, 1, 2, 3], "data": [[math.nan, math.nan, 1.0, 2.0]]}
    filled = {"index": [0, 1, 2, 3], "values": [0.0, 0.0, 1.0, 3.0]}
    updated = {"columns": ["a"], "index": [0, 1, 2, 3], "data": [[0.0, math.nan, 1.0, 3.0]]}
    for call, outcome, expected in zip(calls, result.outcomes, [ranks, ranks, filled, filled, updated], strict=True):
        assert outcome.ok and matches(outcome.value, expected), (call, outcome, expected)


def test_the_build_command_writes_pandas_rows_and_reports_per_function(tmp_path, capsys):
    out = tmp_path / "rows.jsonl"
    argv = ["--split", "train", "--n", "5", "--difficulty", "3", "--workers", "4"]
    assert cli.main([*argv, "--presentation", "mixed", "--pools", "pandas", "--out", str(out)]) == 0
    report = capsys.readouterr().out
    rows = read_jsonl(out)
    assert len(rows) == 5 and {row["library"] for row in rows} == {"pandas"}
    assert all(suite_from_data(row["tests"]).imports == ("numpy", "pandas") for row in rows)
    assert " pools=pandas " in report.splitlines()[0] and f"{'function':<18}" in report
    check_train_items(rows)
    with pytest.raises(SystemExit):
        cli.parse_args([*argv, "--pools", "pandas,torch", "--out", str(out)])
    assert cli.parse_args([*argv, "--pools", "pandas,numpy,stdlib", "--out", str(out)]).pools == "stdlib,numpy,pandas"
