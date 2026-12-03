"""Python 3.13: `typing.is_protocol`, true for a protocol class and for no alias of one, nor for `Protocol` itself."""

import typing


def is_protocol(tp, /):
    return isinstance(tp, type) and getattr(tp, "_is_protocol", False) and tp != typing.Protocol


_FACADE_PATCHES = {"typing": ({"is_protocol": is_protocol}, ())}
