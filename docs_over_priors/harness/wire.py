"""Plain-value wire format shared by the sandbox child and the parent.

JSON has no tuples and only string keys, so both are tagged: every JSON object on
the wire is a tag, `{"tuple": [...]}` or `{"dict": [[key, value], ...]}`. Only exact
builtin types encode; a subclass or any other object raises `TypeError`, and an
integer too large to survive JSON text raises `ValueError`.

Standalone on purpose (standard library only): the sandbox child imports this
file from its own directory, outside the package.
"""

TUPLE_TAG = "tuple"
DICT_TAG = "dict"
SCALARS = (bool, int, float, str)
# json.dumps and json.loads refuse integers past the interpreter's 4300-digit text limit;
# 14000 bits is about 4200 digits, so everything that encodes also round-trips.
MAX_INT_BITS = 14_000
# Keys of the plain form of a pandas table (see `plainify`).
FRAME_COLUMNS = "columns"
FRAME_INDEX = "index"
FRAME_DATA = "data"
SERIES_VALUES = "values"


def encode(value):
    """JSON-ready form of a plain value; raises TypeError for anything else and ValueError for an oversized int."""
    kind = type(value)
    if kind is int and value.bit_length() > MAX_INT_BITS:
        raise ValueError("integer is too large for the wire format")
    if value is None or kind in SCALARS:
        return value
    if kind is list:
        return [encode(item) for item in value]
    if kind is tuple:
        return {TUPLE_TAG: [encode(item) for item in value]}
    if kind is dict:
        return {DICT_TAG: [[encode(key), encode(item)] for key, item in value.items()]}
    raise TypeError(f"{kind.__name__} is not a plain value")


def plainify(value, array_types=(), table_types=()):
    """`value` with every instance of `array_types` (NumPy arrays and scalars, pandas indexes and extension arrays)
    replaced by its `tolist()`, and every pandas table of `table_types` (DataFrame, Series) by its plain form.

    A DataFrame becomes `{"columns": [...], "index": [...], "data": [one list per column]}` and a Series
    `{"index": [...], "values": [...]}`; names and dtypes are left out, the Python type of each value stays.
    Lists, tuples and dicts are searched recursively; the wire format itself never carries an array, so
    results that hold one cross it as the nested lists and Python scalars `tolist()` produces.
    """
    kind = type(value)
    if table_types:
        frame, series = table_types
        if isinstance(value, frame):
            return {
                FRAME_COLUMNS: value.columns.tolist(),
                FRAME_INDEX: value.index.tolist(),
                FRAME_DATA: [column.tolist() for _, column in value.items()],
            }
        if isinstance(value, series):
            return {FRAME_INDEX: value.index.tolist(), SERIES_VALUES: value.tolist()}
    if array_types and isinstance(value, array_types):
        return value.tolist()
    if kind is list:
        return [plainify(item, array_types, table_types) for item in value]
    if kind is tuple:
        return tuple(plainify(item, array_types, table_types) for item in value)
    if kind is dict:
        return {
            plainify(key, array_types, table_types): plainify(item, array_types, table_types)
            for key, item in value.items()
        }
    return value


def result_types(numpy=None, pandas=None) -> tuple[tuple, tuple]:
    """The `array_types` and `table_types` arguments of `plainify` for the loaded NumPy and pandas modules (None when
    a module is not loaded)."""
    array_types: tuple = () if numpy is None else (numpy.ndarray, numpy.generic)
    if pandas is None:
        return array_types, ()
    return (*array_types, pandas.Index, pandas.api.extensions.ExtensionArray), (pandas.DataFrame, pandas.Series)


def decode(data):
    """Inverse of `encode`; raises ValueError on anything `encode` cannot produce."""
    kind = type(data)
    if data is None or kind in SCALARS:
        return data
    if kind is list:
        return [decode(item) for item in data]
    if kind is dict and len(data) == 1:
        ((tag, body),) = data.items()
        if tag == TUPLE_TAG and type(body) is list:
            return tuple(decode(item) for item in body)
        if tag == DICT_TAG and type(body) is list:
            return _decode_pairs(body)
    raise ValueError("malformed wire value")


def _decode_pairs(body):
    result = {}
    for pair in body:
        if type(pair) is not list or len(pair) != 2:
            raise ValueError("malformed wire dict entry")
        key, value = decode(pair[0]), decode(pair[1])
        try:
            result[key] = value
        except TypeError as error:
            raise ValueError("unhashable wire dict key") from error
    if len(result) != len(body):
        raise ValueError("duplicate wire dict key")
    return result
