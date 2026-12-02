"""Plain-value wire format shared by the sandbox child and the parent.

JSON has no tuples and only string keys, so both are tagged: every JSON object on
the wire is a tag, `{"tuple": [...]}` or `{"dict": [[key, value], ...]}`. Only exact
builtin types encode; a subclass or any other object raises `TypeError`.

Standalone on purpose (standard library only): the sandbox child imports this
file from its own directory, outside the package.
"""

TUPLE_TAG = "tuple"
DICT_TAG = "dict"
SCALARS = (bool, int, float, str)


def encode(value):
    """JSON-ready form of a plain value; raises TypeError for anything else."""
    kind = type(value)
    if value is None or kind in SCALARS:
        return value
    if kind is list:
        return [encode(item) for item in value]
    if kind is tuple:
        return {TUPLE_TAG: [encode(item) for item in value]}
    if kind is dict:
        return {DICT_TAG: [[encode(key), encode(item)] for key, item in value.items()]}
    raise TypeError(f"{kind.__name__} is not a plain value")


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
