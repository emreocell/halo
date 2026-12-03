"""Python 3.13: `copy.replace(obj, /, **changes)` makes a modified copy through the replace protocol.

The release gives namedtuples, dataclasses and the datetime types a `__replace__` method; here the function
reaches the same replacement for them and calls a class's own `__replace__` for every other type.
"""

import dataclasses
import datetime


def replace(obj, /, **changes):
    cls = type(obj)
    own = cls.__dict__.get("__replace__") or next(
        (klass.__dict__["__replace__"] for klass in cls.__mro__ if "__replace__" in klass.__dict__), None
    )
    if own is not None:
        return own(obj, **changes)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(obj, **changes)
    if isinstance(obj, tuple) and hasattr(cls, "_fields") and hasattr(obj, "_replace"):
        return obj._replace(**changes)
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        return obj.replace(**changes)
    raise TypeError(f"replace() does not support {cls.__name__} objects")


_FACADE_PATCHES = {"copy": ({"replace": replace}, ())}
