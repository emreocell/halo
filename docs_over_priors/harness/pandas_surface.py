"""The slice of pandas a pandas-enabled item may use, and what the sandbox does to keep the rest out.

Standalone on purpose (standard library only): the sandbox child imports this file from its own directory.

An item opts in by listing `pandas` and `numpy` among its imports. Candidate code sees `pandas` through a facade
holding only `ALLOWED_NAMES`, and the AST screen refuses `BLOCKED_ATTRIBUTES` on any object. Methods hang off objects
rather than the facade, so the child also hardens the real classes before the audit hook arms: it removes
`REMOVED_METHODS` (expression evaluation, file and clipboard I/O, plotting), makes every method that takes a function
by name (`agg("sum")`) refuse a name outside `DISPATCH_NAMES`, because pandas resolves such a name with `getattr` on the
object or on NumPy, and stops attribute access by label from answering a private name (`series.__array_interface__`
read off an index label), because NumPy looks its protocols up on the object at run time where the screen cannot see
them. Everything numpy items cannot rule out at the Python level holds here too, so pandas items run only in the
container.
"""

import inspect

PACKAGE = "pandas"
# Expected values are computed with this release, on `NUMPY_VERSION`, when items are built, and candidates are scored
# with the same pair; the scoring images install both.
VERSION = "2.3.3"
NUMPY_VERSION = "2.5.5"

ALLOWED_NAMES = frozenset(
    (
        "DataFrame Series Index MultiIndex RangeIndex Categorical NA NamedAgg IndexSlice concat merge merge_ordered "
        "cut qcut melt pivot pivot_table crosstab get_dummies factorize unique isna isnull notna notnull to_numeric "
        "wide_to_long"
    ).split()
)

# Write, read, plot or evaluate: present on every DataFrame and Series, so they are removed from the classes.
REMOVED_METHODS = frozenset(
    {
        "boxplot",
        "eval",
        "hist",
        "plot",
        "query",
        "style",
        "to_clipboard",
        "to_csv",
        "to_excel",
        "to_feather",
        "to_gbq",
        "to_hdf",
        "to_html",
        "to_json",
        "to_latex",
        "to_markdown",
        "to_orc",
        "to_parquet",
        "to_pickle",
        "to_sql",
        "to_stata",
        "to_xarray",
        "to_xml",
    }
)

# Attribute and import names refused when pandas is enabled: the removed methods, the modules and option machinery
# the facade leaves out, and the methods that run a caller-supplied function over the data.
BLOCKED_ATTRIBUTES = REMOVED_METHODS | frozenset(
    {
        "ExcelFile",
        "ExcelWriter",
        "HDFStore",
        "api",
        "apply",
        "applymap",
        "compat",
        "core",
        "describe_option",
        "extensions",
        "get_option",
        "io",
        "json_normalize",
        "map",
        "option_context",
        "options",
        "pipe",
        "plotting",
        "register_dataframe_accessor",
        "register_extension_dtype",
        "register_index_accessor",
        "register_series_accessor",
        "reset_option",
        "set_option",
        "show_versions",
        "testing",
        "to_string",
        "util",
    }
)
BLOCKED_PREFIX = "read_"

# Methods that accept a function, or the name of one, and the keyword they take it under.
DISPATCH_METHODS = {
    "agg": "func",
    "aggregate": "func",
    "apply": "func",
    "applymap": "func",
    "map": "func",
    "pipe": "func",
    "transform": "func",
}
DISPATCH_ALIASES = ("arg", "mapper")
# Without a function these read every other keyword as a named aggregation: `name=func` or `name=(column, func)`.
AGGREGATING_METHODS = frozenset({"agg", "aggregate"})
# Reductions and transforms pandas itself names as strings (pivot_table's "mean", groupby kernels).
DISPATCH_NAMES = frozenset(
    (
        "all any bfill count cumcount cummax cummin cumprod cumsum diff ffill first head idxmax idxmin kurt last max "
        "mean median min mode ngroup nth nunique ohlc pct_change prod quantile rank sem shift size skew std sum tail "
        "unique value_counts var"
    ).split()
)

# pandas computes the stack level of a warning by walking frames, which the audit hook refuses; every module that
# imported the helper gets `_no_frame_walk` instead (warnings are dropped in the child anyway).
STACK_LEVEL_MODULE = "pandas.util._exceptions"
STACK_LEVEL_FUNCTION = "find_stack_level"

# Roots of the class trees the hardening walks; every loaded subclass is covered.
HARDENED_ROOTS = (
    ("pandas.core.generic", "NDFrame"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.groupby.groupby", "BaseGroupBy"),
    ("pandas.core.window.rolling", "BaseWindow"),
    ("pandas.core.resample", "Resampler"),
)
# Methods that look a name they are given up with `getattr` only under some of those roots, on the object or on each
# group's Series or resampler; elsewhere the same method takes labels (`DataFrame.filter`) or checks the name against a
# fixed list (`Series.pct_change`, `DataFrame.fillna`).
SCOPED_DISPATCH_METHODS = {
    HARDENED_ROOTS[2]: {"filter": "func", "pct_change": "fill_method"},
    HARDENED_ROOTS[4]: {"fillna": "method"},
}
SERIES = ("pandas.core.series", "Series")


class Absent:
    """A class attribute that reads as missing, for removed routes."""

    def __init__(self, name: str):
        self.name = name

    def __get__(self, instance, owner=None):
        raise AttributeError(f"{getattr(owner, '__name__', 'object')!r} object has no attribute {self.name!r}")


def check_function(value, reserved: frozenset[str] = frozenset()) -> None:
    """Raise PermissionError when `value`, or a function name nested in a list, tuple or dict value, is a string
    outside `DISPATCH_NAMES` or in `reserved`; callables pass, since they give a candidate nothing it could not call
    itself."""
    if isinstance(value, str):
        if value not in DISPATCH_NAMES or value in reserved:
            raise PermissionError(f"sandbox: pandas function name {value!r} is not allowed")
    elif isinstance(value, dict):
        for item in value.values():
            check_function(item, reserved)
    elif isinstance(value, list | tuple):
        for item in value:
            check_function(item, reserved)


def check_label(value) -> None:
    """Raise PermissionError when `value`, or a string nested in a list, tuple or dict, starts with "_": an argument a
    dispatching method passes on or reads as a label never names a private attribute."""
    if isinstance(value, str):
        if value.startswith("_"):
            raise PermissionError(f"sandbox: pandas argument {value!r} is not allowed")
    elif isinstance(value, dict):
        for key, item in value.items():
            check_label(key)
            check_label(item)
    elif isinstance(value, list | tuple):
        for item in value:
            check_label(item)


def check_call(
    args: tuple,
    kwargs: dict,
    keyword: str,
    declared: frozenset[str] = frozenset(),
    *,
    position: int = 0,
    aggregates: bool = False,
    pairs: bool = True,
    reserved: frozenset[str] = frozenset(),
) -> None:
    """Raise PermissionError unless every argument of a dispatching method's call is safe to hand to pandas.

    The function, passed at `position` or under `keyword` or an alias, goes through `check_function`. When an
    aggregating method gets no function, pandas reads each keyword outside the method's `declared` parameters as a
    named aggregation; a `(column, func)` pair checks its column with `check_label` and its function with
    `check_function` when `pairs` holds (a Series reads both elements as functions, so it passes False), and any other
    value goes through `check_function`. Every other positional argument and keyword value goes through `check_label`.
    """
    for index, value in enumerate(args):
        if index == position:
            check_function(value, reserved)
        else:
            check_label(value)
    named = aggregates and (args[position] if len(args) > position else kwargs.get(keyword)) is None
    for name, value in kwargs.items():
        if name == keyword or name in DISPATCH_ALIASES:
            check_function(value, reserved)
        elif named and name not in declared:
            if pairs and isinstance(value, tuple | list) and len(value) == 2:
                check_label(value[0])
                check_function(value[1], reserved)
            else:
                check_function(value, reserved)
        else:
            check_label(value)


def _guarded(method, name: str, keyword: str, series: type, reserved: frozenset[str]):
    parameters = list(inspect.signature(method).parameters.values())[1:]
    declared = frozenset(
        parameter.name
        for parameter in parameters
        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    )
    names = [parameter.name for parameter in parameters]
    position = next((names.index(alias) for alias in (keyword, *DISPATCH_ALIASES) if alias in names), 0)
    aggregates = name in AGGREGATING_METHODS

    def guarded(self, *args, **kwargs):
        pairs = not isinstance(self, series)
        check_call(
            args, kwargs, keyword, declared, position=position, aggregates=aggregates, pairs=pairs, reserved=reserved
        )
        return method(self, *args, **kwargs)

    guarded.__name__, guarded.__qualname__, guarded.__doc__ = method.__name__, method.__qualname__, method.__doc__
    return guarded


def public_attribute_lookup(lookup):
    """`lookup`, a class's `__getattr__`, made to refuse a name that starts with "_" before it falls back to a row or
    column label; pandas reads only public names that way, and every NumPy protocol name is private."""

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return lookup(self, name)

    __getattr__.__qualname__, __getattr__.__doc__ = lookup.__qualname__, lookup.__doc__
    return __getattr__


def hardened_classes(modules) -> list[type]:
    """Every loaded class under `HARDENED_ROOTS`, roots first."""
    pending = [getattr(modules[module], name) for module, name in HARDENED_ROOTS]
    seen: list[type] = []
    while pending:
        cls = pending.pop(0)
        if cls not in seen:
            seen.append(cls)
            pending.extend(cls.__subclasses__())
    return seen


def _no_frame_walk() -> int:
    return 1


def harden(modules, reserved: frozenset[str] = frozenset()) -> None:
    """Remove `REMOVED_METHODS` from the pandas classes, guard their dispatch methods, make their label lookups refuse
    private names and drop the frame walk of pandas' warnings; run before the hook arms.

    `reserved` names the methods candidate code sees updated (the shim's class patches): pandas would look such a name
    up on the released class, so no dispatching method accepts it, a group's included, since `pivot_table` and
    `crosstab` look their aggregation name up on each column Series once the group has aggregated.
    """
    walker = getattr(modules[STACK_LEVEL_MODULE], STACK_LEVEL_FUNCTION)
    for name, module in list(modules.items()):
        if name.partition(".")[0] == PACKAGE and getattr(module, STACK_LEVEL_FUNCTION, None) is walker:
            setattr(module, STACK_LEVEL_FUNCTION, _no_frame_walk)
    series = getattr(modules[SERIES[0]], SERIES[1])
    scoped = [(getattr(modules[module], name), methods) for (module, name), methods in SCOPED_DISPATCH_METHODS.items()]
    for cls in hardened_classes(modules):
        for name in REMOVED_METHODS:
            if name in vars(cls) or hasattr(cls, name):
                setattr(cls, name, Absent(name))
        dispatching = dict(DISPATCH_METHODS)
        for root, methods in scoped:
            if issubclass(cls, root):
                dispatching.update(methods)
        for name, keyword in dispatching.items():
            if name in vars(cls):
                setattr(cls, name, _guarded(vars(cls)[name], name, keyword, series, reserved))
        if "__getattr__" in vars(cls):
            cls.__getattr__ = public_attribute_lookup(vars(cls)["__getattr__"])


class _Discard:
    def write(self, text: str) -> int:
        return len(text)


def warm_up(pandas) -> None:
    """Run one call of every facade name and of the methods the pool uses, so the lazy imports pandas makes on first
    use have happened before the audit hook arms; the caller arms it only after this returns."""
    frame = pandas.DataFrame({"k": ["a", "b", "a"], "v": [3, None, 1], "w": [1, 2, 3]})
    series, index, texts = frame["w"], pandas.Index([3, 1, 2]), pandas.Series(["a b", "c d e", "f"])
    calls = (
        lambda: (repr(frame), repr(series), repr(index), str(frame), frame.describe(), frame.info(buf=_Discard())),
        lambda: (frame.sort_values("v", na_position="first"), series.sort_values(), frame.sort_index()),
        lambda: (frame.drop_duplicates("k", keep="last"), frame.fillna(0, limit=1), frame.dropna(axis=1, how="all")),
        lambda: (frame.idxmax(numeric_only=True), frame["v"].cummax(skipna=False), series.rank(method="dense")),
        lambda: (series.shift(2, fill_value=0), series.value_counts(normalize=True, dropna=False)),
        lambda: (series.between(1, 2, inclusive="neither"), series.replace(1, 9), series.mask(series > 1, 0)),
        lambda: (frame.groupby("k").agg("sum"), frame.groupby("k")["w"].agg(["sum", "mean"])),
        lambda: (frame.groupby("k", sort=False, dropna=False).agg(total=("w", "sum")), frame.groupby("k").size()),
        lambda: (frame.groupby("k")["w"].transform("cumsum"), frame.groupby("k").cumcount(), frame.agg("sum")),
        lambda: (series.rolling(2, min_periods=1, center=True).mean(), series.expanding().sum(), series.ewm(2).mean()),
        lambda: (pandas.concat([frame, frame], axis=1), pandas.concat([frame, frame], ignore_index=True)),
        lambda: (pandas.merge(frame, frame, on="k", how="outer", sort=True), frame.merge(frame, on="k")),
        lambda: pandas.merge_ordered(frame, frame, on="k"),
        lambda: pandas.pivot_table(frame, values="w", index="k", columns="v", aggfunc="sum", margins=True),
        lambda: (pandas.pivot(frame, columns="k", values="w"), pandas.crosstab(["a", "b"], ["x", "y"], margins=True)),
        lambda: pandas.crosstab(["a", "b"], ["x", "y"], normalize=True),
        lambda: (pandas.melt(frame, id_vars=["k"], value_vars=["w"], ignore_index=False), frame.melt()),
        lambda: (pandas.get_dummies(frame, prefix_sep="-", drop_first=True), pandas.factorize([3, 1, 3], sort=True)),
        lambda: (pandas.unique(series), pandas.to_numeric(["1", "x"], errors="coerce"), pandas.isna(frame)),
        lambda: (pandas.isnull(frame), pandas.notna(frame), pandas.notnull(frame), pandas.cut([1, 2, 3], 2)),
        lambda: (pandas.qcut([1, 2, 3, 4], 2, labels=False), pandas.Categorical(["a", "b"]), pandas.NA),
        lambda: pandas.wide_to_long(pandas.DataFrame({"A1": [1], "A2": [2], "id": [0]}), "A", i="id", j="n"),
        lambda: (pandas.MultiIndex.from_tuples([(1, 2)]), pandas.RangeIndex(3), pandas.IndexSlice[:], frame.T),
        lambda: (pandas.NamedAgg("w", "sum"), frame.set_index(["k", "w"]).loc[pandas.IndexSlice["a", :], :]),
        lambda: (index.difference([1], sort=False), index.union([4]), index.intersection([1], sort=None)),
        lambda: (index.symmetric_difference([4]), index.get_indexer([1, 9]), index.get_loc(1), index.isin([1])),
        lambda: (index.duplicated(keep="last"), index.tolist(), frame.to_dict(), frame.to_numpy(), series.to_list()),
        lambda: (texts.str.rsplit(n=1, expand=True), texts.str.rsplit(" "), texts.str.split(" ", expand=True)),
        lambda: (texts.str.get(1), texts.str.contains("a.", case=False, regex=False), texts.str.center(9, "*")),
        lambda: (texts.str.contains("a."), texts.str.replace("a", "b"), texts.str.len(), texts.str.upper()),
        lambda: (frame.nlargest(2, "w"), series.nsmallest(2), series.abs()),
        lambda: (
            frame.round(1),
            frame[["v", "w"]].cumsum(),
            frame.mean(numeric_only=True),
            frame[["v", "w"]].clip(0, 2),
        ),
        lambda: (frame.astype({"w": float}), frame.rename(columns={"w": "x"}), frame.reset_index(), frame.copy()),
        lambda: (series.interpolate(), series.ffill(), series.bfill(), series.diff(), series.pct_change()),
        lambda: (frame.pivot_table(index="k", values="w"), frame.value_counts(), frame.nunique(), frame.isin([1])),
        lambda: (series.where(series > 1), frame.head(1), frame.tail(1), frame.iloc[0], frame.loc[0, "k"]),
        lambda: (frame.groupby("k").rank(), frame.groupby("k").shift(), frame.groupby("k").first(), series.mode()),
        lambda: (frame.groupby("k")["w"].apply(sum), frame.agg({"w": ["sum", "max"]}), series.quantile(0.5)),
    )
    for call in calls:
        call()
