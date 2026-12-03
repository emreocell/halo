"""Pool functions over pandas, for items that opt in to pandas.

Each function calls one pandas callable and returns what it returns; results cross the wire through
`wire.plainify`, a DataFrame or Series as its labels and values. `plainify` drops the dtype and the name of a table, its
columns and its index, so answers are compared as plain values: an int64 and an object column holding the same Python
ints, or two Series that differ only in name, score alike. Tables come in as a dict that maps each column name to the
list of its values, and are built into a DataFrame only when they are not one already, so a function that calls a
method stands in for that method when candidate code sees it updated (the first parameter is `self`).
`rolling_mean` and `groupby_agg` chain two calls, and the Index methods exist only as `lib_api` functions (see
`catalog.in_place`).
"""

import random

from docs_over_priors.harness.pandas_surface import PACKAGE as PANDAS_LIBRARY
from docs_over_priors.pool.spec import Param, PoolFunction

TABLE = "table: a dict that maps each column name to the list of that column's values, or a DataFrame"
VALUES = "list of values, or a Series"
GIVEN = "`{}` is a table given as a dict that maps each column name to the list of that column's values."
RETURN_TABLE = "Return the resulting pandas DataFrame; its column labels, row labels and values are compared."
RETURN_SERIES = "Return the resulting pandas Series; its row labels and values are compared."
NAMES = ("ana", "ben", "cy", "dee", "eli", "fay", "gus", "hal")
WORDS = ("red", "blue", "green", "gold")


def _maybe_missing(rng: random.Random, value: object, share: float = 0.25) -> object:
    return None if rng.random() < share else value


def _sort_values_case(rng: random.Random) -> tuple[dict, str]:
    rows = rng.randint(4, 6)
    frame = {
        "name": rng.sample(NAMES, rows),
        "score": [rng.randint(0, 9) for _ in range(rows)],
        "weight": [_maybe_missing(rng, rng.randint(1, 40) / 4) for _ in range(rows)],
    }
    return frame, rng.choice(("score", "weight"))


def _drop_duplicates_case(rng: random.Random) -> tuple[dict]:
    rows = rng.randint(5, 7)
    keys = [rng.choice(WORDS[:3]) for _ in range(rows)]
    return ({"key": keys, "value": [rng.choice((1, 2, rng.randint(3, 9))) for _ in range(rows)]},)


def _fillna_case(rng: random.Random) -> tuple[dict, int]:
    rows = rng.randint(4, 6)
    frame = {column: [_maybe_missing(rng, float(rng.randint(-5, 9)), 0.4) for _ in range(rows)] for column in "ab"}
    frame["a"][rng.randrange(rows)] = None
    return frame, rng.randint(-1, 3)


def _dropna_case(rng: random.Random) -> tuple[dict]:
    rows = rng.randint(4, 6)
    frame = {column: [_maybe_missing(rng, rng.randint(0, 9), 0.3) for _ in range(rows)] for column in "abc"}
    blank = rng.randrange(rows)
    for column in frame.values():
        column[blank] = None
    return (frame,)


def _idxmax_case(rng: random.Random) -> tuple[dict]:
    values = rng.sample(range(-20, 60), 9)
    return ({column: values[index * 3 : index * 3 + 3] for index, column in enumerate(("x", "y", "z"))},)


def _rank_case(rng: random.Random) -> tuple[list[int]]:
    return ([rng.randint(0, 6) for _ in range(rng.randint(5, 7))],)


def _shift_case(rng: random.Random) -> tuple[list[int]]:
    return ([rng.randint(-9, 20) for _ in range(rng.randint(4, 6))],)


def _value_counts_case(rng: random.Random) -> tuple[list]:
    values = [rng.choice(WORDS) for _ in range(rng.randint(6, 9))]
    if rng.random() < 0.5:
        values[rng.randrange(len(values))] = None
    return (values,)


def _cummax_case(rng: random.Random) -> tuple[list]:
    values = [float(rng.randint(-5, 15)) for _ in range(rng.randint(5, 7))]
    values[rng.randrange(1, len(values) - 1)] = None
    return (values,)


def _between_case(rng: random.Random) -> tuple[list[int], int, int]:
    left = rng.randint(0, 5)
    right = left + rng.randint(2, 6)
    values = [rng.randint(-2, 14) for _ in range(rng.randint(5, 7))]
    values[0], values[-1] = left, right
    rng.shuffle(values)
    return values, left, right


def _replace_case(rng: random.Random) -> tuple[list[int], int, int]:
    values = [rng.randint(0, 5) for _ in range(rng.randint(5, 7))]
    return values, rng.choice(values), rng.randint(6, 30)


def _mask_case(rng: random.Random) -> tuple[list[int], list[bool], int]:
    length = rng.randint(4, 6)
    condition = [rng.random() < 0.5 for _ in range(length)]
    condition[0], condition[-1] = True, False
    return [rng.randint(0, 20) for _ in range(length)], condition, rng.randint(-9, -1)


def _merge_case(rng: random.Random) -> tuple[dict, dict]:
    left_keys = rng.sample(NAMES[:6], rng.randint(3, 4))
    right_keys = rng.sample(NAMES[:6], rng.randint(3, 4))
    left = {"key": left_keys, "x": [rng.randint(0, 9) for _ in left_keys]}
    right = {"key": right_keys, "y": [rng.randint(10, 19) for _ in right_keys]}
    return left, right


def _concat_case(rng: random.Random) -> tuple[list[dict]]:
    first = {"a": [rng.randint(0, 9) for _ in range(2)], "b": [rng.randint(0, 9) for _ in range(2)]}
    second = {
        "a": [rng.randint(0, 9) for _ in range(2)],
        rng.choice(("b", "c")): [rng.randint(0, 9) for _ in range(2)],
    }
    return ([first, second],)


def _pivot_table_case(rng: random.Random) -> tuple[dict, str, str, str]:
    rows = rng.randint(5, 7)
    data = {
        "region": [rng.choice(("north", "south", "west")) for _ in range(rows)],
        "item": [rng.choice(("pen", "cup")) for _ in range(rows)],
        "amount": [rng.randint(1, 20) for _ in range(rows)],
    }
    return data, "amount", "region", "item"


def _crosstab_case(rng: random.Random) -> tuple[list[str], list[str]]:
    rows = rng.randint(5, 7)
    return [rng.choice(("north", "south", "west")) for _ in range(rows)], [rng.choice(WORDS[:2]) for _ in range(rows)]


def _melt_case(rng: random.Random) -> tuple[dict, list[str], list[str]]:
    rows = rng.randint(2, 3)
    frame = {"id": rng.sample(NAMES, rows), **{column: [rng.randint(0, 9) for _ in range(rows)] for column in "xyz"}}
    return frame, ["id"], rng.sample(["x", "y", "z"], 2)


def _get_dummies_case(rng: random.Random) -> tuple[dict]:
    rows = rng.randint(3, 5)
    data = {
        "color": [_maybe_missing(rng, rng.choice(WORDS[:3]), 0.2) for _ in range(rows)],
        "size": [rng.choice(("s", "m")) for _ in range(rows)],
    }
    return (data,)


def _factorize_case(rng: random.Random) -> tuple[list]:
    values = [rng.choice(WORDS) for _ in range(rng.randint(5, 7))]
    if rng.random() < 0.5:
        values[rng.randrange(len(values))] = None
    return (values,)


def _labels_case(rng: random.Random) -> tuple[list[int], list[int]]:
    values = rng.sample(range(0, 15), rng.randint(4, 6))
    return values, rng.sample(range(0, 15), rng.randint(3, 5))


def _get_indexer_case(rng: random.Random) -> tuple[list[int], list[int]]:
    values = rng.sample(range(0, 30), rng.randint(4, 6))
    target = rng.sample(values, 2) + [rng.choice((31, 40, 52))]
    rng.shuffle(target)
    return values, target


def _get_loc_case(rng: random.Random) -> tuple[list[int], int]:
    values = rng.sample(range(0, 30), rng.randint(4, 6))
    return values, rng.choice(values)


def _duplicated_case(rng: random.Random) -> tuple[list[int]]:
    return ([rng.randint(0, 4) for _ in range(rng.randint(5, 8))],)


def _rsplit_case(rng: random.Random) -> tuple[list[str]]:
    def text() -> str:
        words = [rng.choice(("ab", "cd", "ef", "gh-ij", "kl-mn")) for _ in range(rng.randint(2, 3))]
        return " ".join(words)

    return ([text() for _ in range(rng.randint(2, 4))],)


def _get_case(rng: random.Random) -> tuple[list[str], int]:
    texts = ["".join(rng.choice("abcdefgh") for _ in range(rng.randint(3, 6))) for _ in range(rng.randint(2, 4))]
    return texts, rng.randint(0, 2)


def _contains_case(rng: random.Random) -> tuple[list[str], str]:
    texts = [rng.choice(("A.b", "a.c", "Axb", "abc", "x.A", "xyz")) for _ in range(rng.randint(4, 6))]
    return texts, rng.choice(("a.", "A."))


def _rolling_case(rng: random.Random) -> tuple[list[int], int]:
    return [rng.randint(0, 12) for _ in range(rng.randint(5, 7))], rng.randint(2, 3)


def _groupby_case(rng: random.Random) -> tuple[dict, str, str]:
    rows = rng.randint(5, 7)
    frame = {
        "team": [_maybe_missing(rng, rng.choice(("west", "east", "north")), 0.2) for _ in range(rows)],
        "points": [rng.randint(0, 9) for _ in range(rows)],
    }
    return frame, "team", rng.choice(("sum", "max", "min", "count"))


PANDAS_FUNCTIONS = (
    PoolFunction(
        name="sort_values",
        library=PANDAS_LIBRARY,
        summary="Sort the rows of a table by the values of one column.",
        returns="DataFrame holding the same rows in sorted order; every row keeps its row label",
        params=(
            Param("frame", TABLE),
            Param("by", "name of the column to sort by"),
            Param(
                "ascending",
                "True sorts from the smallest value to the largest, False from the largest to the smallest",
                default=True,
                flipped_default=False,
                default_behavior="Sort from the smallest value to the largest.",
            ),
            Param(
                "na_position",
                "'last' puts the rows whose value is missing after all others, 'first' before them",
                default="last",
                flipped_default="first",
                default_behavior="Put rows whose value is missing at the end.",
            ),
        ),
        task=f"Sort the rows of the table `frame` by the values of its column `by`. {GIVEN.format('frame')} {RETURN_TABLE}",
        aliases=("order_rows", "sort_rows_by"),
        source="""
import pandas as _pd

_sort_values = _pd.DataFrame.sort_values


def sort_values(frame, by, ascending=True, na_position="last"):
    frame = frame if isinstance(frame, _pd.DataFrame) else _pd.DataFrame(frame)
    return _sort_values(frame, by, ascending=ascending, na_position=na_position)
""",
        case=_sort_values_case,
    ),
    PoolFunction(
        name="drop_duplicates",
        library=PANDAS_LIBRARY,
        summary="Remove repeated rows from a table.",
        returns="DataFrame without the repeated rows; the rows kept keep their row labels and order",
        params=(
            Param("frame", TABLE),
            Param(
                "subset",
                "name of the column whose values decide whether two rows repeat; None compares whole rows",
                default=None,
                flipped_default="key",
                default_behavior="Two rows repeat only when every column agrees.",
            ),
            Param(
                "keep",
                "'first' keeps the first of the repeated rows, 'last' the last one",
                default="first",
                flipped_default="last",
                default_behavior="Keep the first row of each set of repeats.",
            ),
        ),
        task=f"Remove the repeated rows of the table `frame`. {GIVEN.format('frame')} {RETURN_TABLE}",
        aliases=("dedupe_rows", "unique_rows"),
        source="""
import pandas as _pd

_drop_duplicates = _pd.DataFrame.drop_duplicates


def drop_duplicates(frame, subset=None, keep="first"):
    frame = frame if isinstance(frame, _pd.DataFrame) else _pd.DataFrame(frame)
    return _drop_duplicates(frame, subset, keep=keep)
""",
        case=_drop_duplicates_case,
    ),
    PoolFunction(
        name="fillna",
        library=PANDAS_LIBRARY,
        summary="Replace the missing values of a table.",
        returns="DataFrame in which missing values are replaced by `value`",
        params=(
            Param("frame", TABLE),
            Param("value", "the value that replaces a missing one"),
            Param(
                "limit",
                "the most missing values replaced in each column, counted from the top; None replaces all of them",
                default=None,
                flipped_default=1,
                default_behavior="Replace every missing value.",
            ),
        ),
        task=f"Replace the missing values of the table `frame` with `value`. {GIVEN.format('frame')} {RETURN_TABLE}",
        aliases=("fill_missing", "replace_missing"),
        source="""
import pandas as _pd

_fillna = _pd.DataFrame.fillna


def fillna(frame, value, limit=None):
    frame = frame if isinstance(frame, _pd.DataFrame) else _pd.DataFrame(frame)
    return _fillna(frame, value, limit=limit)
""",
        case=_fillna_case,
    ),
    PoolFunction(
        name="dropna",
        library=PANDAS_LIBRARY,
        summary="Remove the rows or columns of a table that hold missing values.",
        returns="DataFrame without the dropped rows or columns; what is kept keeps its labels",
        params=(
            Param("frame", TABLE),
            Param(
                "axis",
                "0 drops rows, 1 drops columns",
                default=0,
                flipped_default=1,
                default_behavior="Drop rows, not columns.",
            ),
            Param(
                "how",
                "'any' drops a row or column holding at least one missing value, 'all' only one whose values are "
                "all missing",
                default="any",
                flipped_default="all",
                default_behavior="Drop a row as soon as one of its values is missing.",
            ),
        ),
        task=f"Remove the rows of the table `frame` that hold missing values. {GIVEN.format('frame')} {RETURN_TABLE}",
        aliases=("drop_missing", "discard_incomplete"),
        source="""
import pandas as _pd

_dropna = _pd.DataFrame.dropna


def dropna(frame, axis=0, how="any"):
    frame = frame if isinstance(frame, _pd.DataFrame) else _pd.DataFrame(frame)
    return _dropna(frame, axis=axis, how=how)
""",
        case=_dropna_case,
    ),
    PoolFunction(
        name="idxmax",
        library=PANDAS_LIBRARY,
        summary="Label of the largest value along an axis of a numeric table.",
        returns="Series: for each column (or row), the label of the row (or column) holding its largest value",
        params=(
            Param("frame", TABLE + " of numbers"),
            Param(
                "axis",
                "0 looks down each column and gives a row label, 1 looks along each row and gives a column label",
                default=0,
                flipped_default=1,
                default_behavior="Give, for each column, the row label of its largest value.",
            ),
        ),
        task=f"Find where the largest values of the numeric table `frame` sit. {GIVEN.format('frame')} {RETURN_SERIES}",
        aliases=("label_of_max", "argmax_label"),
        source="""
import pandas as _pd

_idxmax = _pd.DataFrame.idxmax


def idxmax(frame, axis=0):
    frame = frame if isinstance(frame, _pd.DataFrame) else _pd.DataFrame(frame)
    return _idxmax(frame, axis)
""",
        case=_idxmax_case,
    ),
    PoolFunction(
        name="rank",
        library=PANDAS_LIBRARY,
        summary="Rank of each value of a series, from 1 for the smallest.",
        returns="Series of float ranks, one per value",
        params=(
            Param("values", VALUES),
            Param(
                "method",
                "how tied values are ranked: 'average' gives each the mean of their ranks, 'min' the lowest, 'max' "
                "the highest, 'first' the order they appear in, 'dense' the lowest with no gaps after a tie",
                default="average",
                flipped_default="dense",
                default_behavior="Give tied values the mean of the ranks they span.",
            ),
            Param(
                "ascending",
                "True ranks the smallest value 1, False the largest",
                default=True,
                flipped_default=False,
                default_behavior="Rank the smallest value 1.",
            ),
            Param(
                "pct",
                "True divides every rank by the number of values",
                default=False,
                flipped_default=True,
                default_behavior="Return the ranks themselves, not fractions of the count.",
            ),
        ),
        task=f"Rank the values of `values`. {RETURN_SERIES}",
        aliases=("rank_values", "ordinal_ranks"),
        source="""
import pandas as _pd

_rank = _pd.Series.rank


def rank(values, method="average", ascending=True, pct=False):
    values = values if isinstance(values, _pd.Series) else _pd.Series(values)
    return _rank(values, method=method, ascending=ascending, pct=pct)
""",
        case=_rank_case,
    ),
    PoolFunction(
        name="shift",
        library=PANDAS_LIBRARY,
        summary="Move the values of a series down by a number of places.",
        returns="Series of floats of the same length; the places left empty hold NaN",
        params=(
            Param("values", VALUES),
            Param(
                "periods",
                "how many places to move the values; a negative number moves them up",
                default=1,
                flipped_default=2,
                default_behavior="Move the values down by one place.",
            ),
        ),
        task=f"Move the values of `values` down, leaving missing values in the places left empty. {RETURN_SERIES}",
        aliases=("lag_values", "offset_values"),
        source="""
import pandas as _pd

_shift = _pd.Series.shift


def shift(values, periods=1):
    values = values if isinstance(values, _pd.Series) else _pd.Series(values)
    return _shift(values, periods)
""",
        case=_shift_case,
    ),
    PoolFunction(
        name="value_counts",
        library=PANDAS_LIBRARY,
        summary="How often each distinct value occurs in a series.",
        returns="Series whose row labels are the distinct values and whose values are their counts",
        params=(
            Param("values", VALUES),
            Param(
                "normalize",
                "True gives each count as a fraction of the number of values counted",
                default=False,
                flipped_default=True,
                default_behavior="Give the counts themselves.",
            ),
            Param(
                "sort",
                "True orders the result by count, False keeps the order in which values first appear",
                default=True,
                flipped_default=False,
                default_behavior="Order the result by count.",
            ),
            Param(
                "ascending",
                "with `sort`, True lists the rarest value first, False the most common",
                default=False,
                flipped_default=True,
                default_behavior="List the most common value first.",
            ),
            Param(
                "dropna",
                "True leaves missing values out of the count, False counts them too",
                default=True,
                flipped_default=False,
                default_behavior="Leave missing values out of the count.",
            ),
        ),
        task=f"Count how often each distinct value occurs in `values`. {RETURN_SERIES}",
        aliases=("count_values", "tally_values"),
        source="""
import pandas as _pd

_value_counts = _pd.Series.value_counts


def value_counts(values, normalize=False, sort=True, ascending=False, dropna=True):
    values = values if isinstance(values, _pd.Series) else _pd.Series(values)
    return _value_counts(values, normalize, sort, ascending, dropna=dropna)
""",
        case=_value_counts_case,
    ),
    PoolFunction(
        name="cummax",
        library=PANDAS_LIBRARY,
        summary="Running maximum of a series.",
        returns="Series of floats: at each place, the largest value seen up to it",
        params=(
            Param("values", "list of numbers, some of them None for a missing value, or a Series"),
            Param(
                "skipna",
                "True passes over missing values (they stay missing in the result), False lets one missing value "
                "make every later result missing",
                default=True,
                flipped_default=False,
                default_behavior="Pass over missing values; a missing value stays missing in the result.",
            ),
        ),
        task=f"Return the running maximum of `values`. {RETURN_SERIES}",
        aliases=("running_max", "cumulative_peak"),
        source="""
import pandas as _pd

_cummax = _pd.Series.cummax


def cummax(values, skipna=True):
    values = values if isinstance(values, _pd.Series) else _pd.Series(values)
    return _cummax(values, skipna=skipna)
""",
        case=_cummax_case,
    ),
    PoolFunction(
        name="between",
        library=PANDAS_LIBRARY,
        summary="Whether each value of a series lies between two bounds.",
        returns="Series of booleans, one per value",
        params=(
            Param("values", VALUES),
            Param("left", "lower bound"),
            Param("right", "upper bound"),
            Param(
                "inclusive",
                "which bounds count as inside: 'both', 'neither', 'left' or 'right'",
                default="both",
                flipped_default="neither",
                default_behavior="A value equal to a bound counts as inside.",
            ),
        ),
        task=f"Tell for each value of `values` whether it lies between `left` and `right`. {RETURN_SERIES}",
        aliases=("in_range", "within_bounds"),
        source="""
import pandas as _pd

_between = _pd.Series.between


def between(values, left, right, inclusive="both"):
    values = values if isinstance(values, _pd.Series) else _pd.Series(values)
    return _between(values, left, right, inclusive)
""",
        case=_between_case,
    ),
    PoolFunction(
        name="replace",
        library=PANDAS_LIBRARY,
        summary="Replace every occurrence of one value in a series by another.",
        returns="Series of the same length",
        params=(
            Param("values", VALUES),
            Param("to_replace", "the value to look for"),
            Param("value", "the value that takes its place"),
        ),
        task=f"Replace every occurrence of `to_replace` in `values` by `value`. {RETURN_SERIES}",
        aliases=("swap_values", "substitute_values"),
        source="""
import pandas as _pd

_replace = _pd.Series.replace


def replace(values, to_replace, value):
    values = values if isinstance(values, _pd.Series) else _pd.Series(values)
    return _replace(values, to_replace, value)
""",
        case=_replace_case,
    ),
    PoolFunction(
        name="mask",
        library=PANDAS_LIBRARY,
        summary="Overwrite the values of a series where a condition holds.",
        returns="Series of the same length",
        params=(
            Param("values", VALUES),
            Param("cond", "list of booleans, one per value"),
            Param("other", "the value written where `cond` is true"),
        ),
        task=f"Return `values` with `other` in every place where `cond` is true. {RETURN_SERIES}",
        aliases=("blank_where", "overwrite_where"),
        source="""
import pandas as _pd

_mask = _pd.Series.mask


def mask(values, cond, other):
    values = values if isinstance(values, _pd.Series) else _pd.Series(values)
    return _mask(values, cond, other)
""",
        case=_mask_case,
    ),
    PoolFunction(
        name="merge",
        library=PANDAS_LIBRARY,
        summary="Join two tables on the columns they share.",
        returns="DataFrame with one row per matching pair of rows, numbered from 0",
        params=(
            Param("left", "left " + TABLE),
            Param("right", "right " + TABLE),
            Param(
                "how",
                "'inner' keeps keys found in both tables, 'left' every key of `left`, 'right' every key of `right`, "
                "'outer' every key of either",
                default="inner",
                flipped_default="outer",
                default_behavior="Keep only the keys found in both tables.",
            ),
            Param(
                "sort",
                "True sorts the result by the join key, False keeps the order of `left`",
                default=False,
                flipped_default=True,
                default_behavior="Keep the order of the keys in `left`.",
            ),
        ),
        task=f"Join the tables `left` and `right` on the columns they share. {GIVEN.format('left')} {GIVEN.format('right')} {RETURN_TABLE}",
        aliases=("join_tables", "combine_tables"),
        source="""
import pandas as _pd

_merge = _pd.merge


def merge(left, right, how="inner", sort=False):
    left = left if isinstance(left, (_pd.DataFrame, _pd.Series)) else _pd.DataFrame(left)
    right = right if isinstance(right, (_pd.DataFrame, _pd.Series)) else _pd.DataFrame(right)
    return _merge(left, right, how, sort=sort)
""",
        case=_merge_case,
    ),
    PoolFunction(
        name="concat",
        library=PANDAS_LIBRARY,
        summary="Join a list of tables into one.",
        returns="DataFrame holding the tables one after another; missing cells hold NaN",
        params=(
            Param("objs", "list of tables, each a dict that maps column names to lists of values, or a DataFrame"),
            Param(
                "axis",
                "0 puts the tables below each other, 1 next to each other",
                default=0,
                flipped_default=1,
                default_behavior="Put the tables below each other.",
            ),
            Param(
                "join",
                "'outer' keeps every label of the other axis, 'inner' only the labels all tables share",
                default="outer",
                flipped_default="inner",
                default_behavior="Keep every column of every table.",
            ),
            Param(
                "ignore_index",
                "True numbers the joined axis from 0, False keeps the labels of the tables",
                default=False,
                flipped_default=True,
                default_behavior="Keep the row labels of the tables.",
            ),
        ),
        task=f"Join the tables of `objs` into one table. Each table of `objs` is a dict that maps each column name to "
        f"the list of that column's values. {RETURN_TABLE}",
        aliases=("stack_tables", "bind_tables"),
        source="""
import pandas as _pd

_concat = _pd.concat


def concat(objs, axis=0, join="outer", ignore_index=False):
    objs = [obj if isinstance(obj, (_pd.DataFrame, _pd.Series)) else _pd.DataFrame(obj) for obj in objs]
    return _concat(objs, axis=axis, join=join, ignore_index=ignore_index)
""",
        case=_concat_case,
    ),
    PoolFunction(
        name="pivot_table",
        library=PANDAS_LIBRARY,
        summary="Summarize one column of a table over the combinations of two others.",
        returns="DataFrame with one row per value of `index` and one column per value of `columns`",
        params=(
            Param("data", TABLE),
            Param("values", "name of the column to summarize"),
            Param("index", "name of the column whose values become the row labels"),
            Param("columns", "name of the column whose values become the column labels"),
            Param(
                "aggfunc",
                "how the values of a cell are summarized: 'mean', 'sum', 'min', 'max' or 'count'",
                default="mean",
                flipped_default="sum",
                default_behavior="Summarize each cell by the mean of its values.",
            ),
            Param(
                "fill_value",
                "the value of a cell no row falls into; None leaves it missing",
                default=None,
                flipped_default=0,
                default_behavior="Leave a cell missing when no row falls into it.",
            ),
            Param(
                "margins",
                "True adds a row and a column 'All' that summarize every row and every column",
                default=False,
                flipped_default=True,
                default_behavior="Add no totals row or column.",
            ),
        ),
        task=f"Summarize the column `values` of the table `data` with one row per value of the column `index` and "
        f"one column per value of the column `columns`. {GIVEN.format('data')} {RETURN_TABLE}",
        aliases=("summary_grid", "cross_summary"),
        source="""
import pandas as _pd

_pivot_table = _pd.pivot_table


def pivot_table(data, values, index, columns, aggfunc="mean", fill_value=None, margins=False):
    data = data if isinstance(data, _pd.DataFrame) else _pd.DataFrame(data)
    return _pivot_table(data, values, index, columns, aggfunc, fill_value, margins)
""",
        case=_pivot_table_case,
    ),
    PoolFunction(
        name="crosstab",
        library=PANDAS_LIBRARY,
        summary="Count how often each pair of values of two equally long lists occurs.",
        returns="DataFrame with one row per value of `index` and one column per value of `columns`",
        params=(
            Param("index", "list of values that become the row labels"),
            Param("columns", "list of values, as long as `index`, that become the column labels"),
            Param(
                "margins",
                "True adds a row and a column 'All' holding the totals",
                default=False,
                flipped_default=True,
                default_behavior="Add no totals row or column.",
            ),
            Param(
                "normalize",
                "True divides every count by the number of pairs",
                default=False,
                flipped_default=True,
                default_behavior="Give the counts themselves.",
            ),
        ),
        task=f"Count how often each pair (`index[i]`, `columns[i]`) occurs. {RETURN_TABLE}",
        aliases=("count_grid", "pair_counts"),
        source="""
import pandas as _pd

_crosstab = _pd.crosstab


def crosstab(index, columns, margins=False, normalize=False):
    return _crosstab(index, columns, margins=margins, normalize=normalize)
""",
        case=_crosstab_case,
    ),
    PoolFunction(
        name="melt",
        library=PANDAS_LIBRARY,
        summary="Turn columns of a wide table into rows of a long one.",
        returns="DataFrame with the identifier columns, a column naming the melted column and a column of values",
        params=(
            Param("frame", TABLE),
            Param("id_vars", "list of the names of the columns that identify a row"),
            Param("value_vars", "list of the names of the columns to turn into rows"),
            Param(
                "var_name",
                "name of the column that holds the melted column names; None names it 'variable'",
                default=None,
                flipped_default="field",
                default_behavior="Call the column of melted column names 'variable'.",
            ),
            Param(
                "value_name",
                "name of the column that holds the values",
                default="value",
                flipped_default="amount",
                default_behavior="Call the column of values 'value'.",
            ),
        ),
        task=f"Turn the columns `value_vars` of the table `frame` into rows, keeping the columns `id_vars` on every "
        f"row. {GIVEN.format('frame')} {RETURN_TABLE}",
        aliases=("unpivot", "long_format"),
        source="""
import pandas as _pd

_melt = _pd.melt


def melt(frame, id_vars, value_vars, var_name=None, value_name="value"):
    frame = frame if isinstance(frame, _pd.DataFrame) else _pd.DataFrame(frame)
    return _melt(frame, id_vars, value_vars, var_name, value_name)
""",
        case=_melt_case,
    ),
    PoolFunction(
        name="get_dummies",
        library=PANDAS_LIBRARY,
        summary="One boolean column per distinct value of each column of a table.",
        returns="DataFrame of booleans with one column per column and value, named '<column><prefix_sep><value>'",
        params=(
            Param("data", "table of text columns: " + TABLE),
            Param(
                "prefix",
                "text that starts every new column name; None uses the name of the original column",
                default=None,
                flipped_default="is",
                default_behavior="Start each new column name with the name of its original column.",
            ),
            Param(
                "prefix_sep",
                "text between the prefix and the value in a new column name",
                default="_",
                flipped_default="=",
                default_behavior="Join prefix and value with an underscore.",
            ),
            Param(
                "dummy_na",
                "True adds a column for missing values as well",
                default=False,
                flipped_default=True,
                default_behavior="Add no column for missing values.",
            ),
            Param(
                "drop_first",
                "True leaves out the column of the first value of each original column",
                default=False,
                flipped_default=True,
                default_behavior="Keep a column for every value.",
            ),
        ),
        task=f"Turn each column of the table `data` into one boolean column per distinct value. "
        f"{GIVEN.format('data')} {RETURN_TABLE}",
        aliases=("one_hot", "indicator_columns"),
        source="""
import pandas as _pd

_get_dummies = _pd.get_dummies


def get_dummies(data, prefix=None, prefix_sep="_", dummy_na=False, drop_first=False):
    data = data if isinstance(data, (_pd.DataFrame, _pd.Series)) else _pd.DataFrame(data)
    return _get_dummies(data, prefix, prefix_sep, dummy_na, drop_first=drop_first)
""",
        case=_get_dummies_case,
    ),
    PoolFunction(
        name="factorize",
        library=PANDAS_LIBRARY,
        summary="Encode values as integer codes.",
        returns="tuple (codes, uniques): a code per value and the distinct values, `uniques[code]` giving the value",
        params=(
            Param("values", "list of values, some of them None for a missing value"),
            Param(
                "sort",
                "True numbers the distinct values in sorted order, False in the order they first appear",
                default=False,
                flipped_default=True,
                default_behavior="Number the distinct values in the order they first appear.",
            ),
            Param(
                "use_na_sentinel",
                "True gives a missing value the code -1, False gives it a code of its own after the others",
                default=True,
                flipped_default=False,
                default_behavior="Give a missing value the code -1.",
            ),
        ),
        task="Encode the values of `values` as integer codes. Return the pair (codes, uniques) as pandas returns it.",
        aliases=("encode_codes", "label_codes"),
        source="""
import pandas as _pd

_factorize = _pd.factorize


def factorize(values, sort=False, use_na_sentinel=True):
    return _factorize(values, sort, use_na_sentinel)
""",
        case=_factorize_case,
    ),
    PoolFunction(
        name="difference",
        library=PANDAS_LIBRARY,
        summary="Labels of an index that another collection does not hold.",
        returns="Index of the distinct labels of `values` missing from `other`",
        params=(
            Param("values", "list of labels, or an Index"),
            Param("other", "list of labels to leave out"),
            Param(
                "sort",
                "None sorts the result when it can, False keeps the order of `values`",
                default=None,
                flipped_default=False,
                default_behavior="Sort the result.",
            ),
        ),
        task="Return the distinct labels of `values` that `other` does not hold, as a pandas Index.",
        aliases=("labels_not_in", "minus_labels"),
        source="""
import pandas as _pd

_difference = _pd.Index.difference


def difference(values, other, sort=None):
    values = values if isinstance(values, _pd.Index) else _pd.Index(values)
    return _difference(values, other, sort)
""",
        case=_labels_case,
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="union",
        library=PANDAS_LIBRARY,
        summary="Labels of an index together with those of another collection.",
        returns="Index of the labels found in either",
        params=(
            Param("values", "list of distinct labels, or an Index"),
            Param("other", "list of distinct labels to add"),
            Param(
                "sort",
                "None sorts the result when it can, False keeps the labels of `values` first, in their order",
                default=None,
                flipped_default=False,
                default_behavior="Sort the result.",
            ),
        ),
        task="Return the labels found in `values` or in `other`, as a pandas Index.",
        aliases=("combine_labels", "merge_labels"),
        source="""
import pandas as _pd

_union = _pd.Index.union


def union(values, other, sort=None):
    values = values if isinstance(values, _pd.Index) else _pd.Index(values)
    return _union(values, other, sort)
""",
        case=_labels_case,
        order_sensitive=False,
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="get_indexer",
        library=PANDAS_LIBRARY,
        summary="Position of each of several labels in an index of distinct labels.",
        returns="array of ints, one per label of `target`; -1 for a label the index does not hold",
        params=(Param("values", "list of distinct labels, or an Index"), Param("target", "list of labels to look up")),
        task="Return, for every label of `target`, its position in `values`, with -1 for a missing label. Return "
        "plain Python lists and numbers, or the array pandas returns.",
        aliases=("positions_of", "locate_labels"),
        source="""
import pandas as _pd

_get_indexer = _pd.Index.get_indexer


def get_indexer(values, target):
    values = values if isinstance(values, _pd.Index) else _pd.Index(values)
    return _get_indexer(values, target)
""",
        case=_get_indexer_case,
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="get_loc",
        library=PANDAS_LIBRARY,
        summary="Position of a label in an index of distinct labels.",
        returns="int; the position of `key`",
        params=(Param("values", "list of distinct labels, or an Index"), Param("key", "the label to look up")),
        task="Return the position of the label `key` in `values`.",
        aliases=("position_of", "locate_label"),
        source="""
import pandas as _pd

_get_loc = _pd.Index.get_loc


def get_loc(values, key):
    values = values if isinstance(values, _pd.Index) else _pd.Index(values)
    return _get_loc(values, key)
""",
        case=_get_loc_case,
    ),
    PoolFunction(
        name="duplicated",
        library=PANDAS_LIBRARY,
        summary="Whether each label of an index repeats a label kept elsewhere.",
        returns="array of booleans, one per label",
        params=(
            Param("values", "list of labels, or an Index"),
            Param(
                "keep",
                "'first' marks every repeat after the first occurrence, 'last' every repeat before the last one, "
                "False every label that occurs more than once",
                default="first",
                flipped_default="last",
                default_behavior="Leave the first occurrence of each label unmarked.",
            ),
        ),
        task="Mark the labels of `values` that repeat an earlier label. Return plain Python lists and booleans, or "
        "the array pandas returns.",
        aliases=("repeat_flags", "seen_before"),
        source="""
import pandas as _pd

_duplicated = _pd.Index.duplicated


def duplicated(values, keep="first"):
    values = values if isinstance(values, _pd.Index) else _pd.Index(values)
    return _duplicated(values, keep)
""",
        case=_duplicated_case,
        supports_list_mutations=True,
    ),
    PoolFunction(
        name="rsplit",
        library=PANDAS_LIBRARY,
        summary="Split each text of a series from the right.",
        returns="Series of lists of parts, or a DataFrame with one column per part when `expand` is True",
        params=(
            Param("texts", "list of strings, or a Series of strings"),
            Param(
                "pat",
                "the separator; None splits at runs of whitespace",
                default=None,
                flipped_default="-",
                default_behavior="Split at runs of whitespace.",
            ),
            Param(
                "n",
                "the most splits made in each text, counted from the right; -1 makes every split",
                default=-1,
                flipped_default=1,
                default_behavior="Split at every separator.",
            ),
            Param(
                "expand",
                "True returns a DataFrame with one column per part, False a Series of lists",
                default=False,
                flipped_default=True,
                default_behavior="Return a Series that holds one list of parts per text.",
            ),
        ),
        task="Split each text of `texts` into parts. Return the resulting pandas Series or DataFrame; its labels and "
        "values are compared.",
        aliases=("split_from_right", "right_split"),
        source="""
import pandas as _pd

_rsplit = _pd.Series.str.rsplit


def rsplit(texts, pat=None, n=-1, expand=False):
    texts = texts if isinstance(texts, _pd.Series.str) else _pd.Series(texts, dtype=object).str
    return _rsplit(texts, pat, n=n, expand=expand)
""",
        case=_rsplit_case,
    ),
    PoolFunction(
        name="get",
        library=PANDAS_LIBRARY,
        summary="Character at a position of each text of a series.",
        returns="Series of one-character strings; NaN where a text is too short",
        params=(Param("texts", "list of strings, or a Series of strings"), Param("i", "the position to read")),
        task=f"Return the character at position `i` of each text of `texts`. {RETURN_SERIES}",
        aliases=("char_at", "nth_char"),
        source="""
import pandas as _pd

_get = _pd.Series.str.get


def get(texts, i):
    texts = texts if isinstance(texts, _pd.Series.str) else _pd.Series(texts, dtype=object).str
    return _get(texts, i)
""",
        case=_get_case,
    ),
    PoolFunction(
        name="contains",
        library=PANDAS_LIBRARY,
        summary="Whether each text of a series contains a pattern.",
        returns="Series of booleans, one per text",
        params=(
            Param("texts", "list of strings, or a Series of strings"),
            Param("pat", "the pattern to look for"),
            Param(
                "case",
                "True matches letters with their case, False ignores case",
                default=True,
                flipped_default=False,
                default_behavior="Letters must match in case.",
            ),
            Param(
                "regex",
                "True reads `pat` as a regular expression, False as literal text",
                default=True,
                flipped_default=False,
                default_behavior="Read `pat` as a regular expression.",
            ),
        ),
        task=f"Tell for each text of `texts` whether it contains the pattern `pat`. {RETURN_SERIES}",
        aliases=("has_pattern", "matches_pattern"),
        source="""
import pandas as _pd

_contains = _pd.Series.str.contains


def contains(texts, pat, case=True, regex=True):
    texts = texts if isinstance(texts, _pd.Series.str) else _pd.Series(texts, dtype=object).str
    return _contains(texts, pat, case, regex=regex)
""",
        case=_contains_case,
    ),
    PoolFunction(
        name="rolling_mean",
        library=PANDAS_LIBRARY,
        summary="Mean over a sliding window of a series.",
        returns="Series of floats; NaN where a window holds fewer than `min_periods` values",
        params=(
            Param("values", VALUES),
            Param("window", "the number of values in each window"),
            Param(
                "min_periods",
                "the fewest values a window needs to give a mean; None means a full window",
                default=None,
                flipped_default=1,
                default_behavior="Give a mean only for full windows.",
            ),
            Param(
                "center",
                "False ends each window at its own place, True centres it there",
                default=False,
                flipped_default=True,
                default_behavior="End each window at the place it belongs to.",
            ),
        ),
        task=f"Return the mean of `values` over a sliding window of `window` values. {RETURN_SERIES}",
        aliases=("moving_average", "window_mean"),
        source="""
import pandas as _pd


def rolling_mean(values, window, min_periods=None, center=False):
    values = values if isinstance(values, _pd.Series) else _pd.Series(values)
    return values.rolling(window, min_periods=min_periods, center=center).mean()
""",
        case=_rolling_case,
    ),
    PoolFunction(
        name="groupby_agg",
        library=PANDAS_LIBRARY,
        summary="Summarize the rows of a table group by group.",
        returns="DataFrame with one row per group, labelled by the group's value of `by`",
        params=(
            Param("frame", TABLE),
            Param("by", "name of the column whose values form the groups"),
            Param("func", "name of the summary: 'sum', 'max', 'min', 'mean' or 'count'"),
            Param(
                "sort",
                "True orders the groups by their value, False by first appearance",
                default=True,
                flipped_default=False,
                default_behavior="Order the groups by their value.",
            ),
            Param(
                "dropna",
                "True leaves out rows whose value of `by` is missing, False makes them a group of their own",
                default=True,
                flipped_default=False,
                default_behavior="Leave out rows whose group value is missing.",
            ),
        ),
        task=f"Summarize the other columns of the table `frame` with `func` for each group of rows that share a "
        f"value of the column `by`. {GIVEN.format('frame')} {RETURN_TABLE}",
        aliases=("aggregate_groups", "group_reduce"),
        source="""
import pandas as _pd


def groupby_agg(frame, by, func, sort=True, dropna=True):
    frame = frame if isinstance(frame, _pd.DataFrame) else _pd.DataFrame(frame)
    return frame.groupby(by, sort=sort, dropna=dropna).agg(func)
""",
        case=_groupby_case,
    ),
)
