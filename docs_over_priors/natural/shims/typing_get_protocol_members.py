"""Python 3.13: `typing.get_protocol_members`.

Python 3.12 already records each protocol's members in `__protocol_attrs__`; the release leaves out
`__match_args__`, which 3.12 counts as a member, and refuses anything that is not a protocol class.
"""

import typing


def get_protocol_members(tp, /):
    if not (isinstance(tp, type) and getattr(tp, "_is_protocol", False) and tp != typing.Protocol):
        raise TypeError(f"{tp!r} is not a Protocol")
    return frozenset(tp.__protocol_attrs__ - {"__match_args__"})


_FACADE_PATCHES = {"typing": ({"get_protocol_members": get_protocol_members}, ())}
