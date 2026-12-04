"""The object-model and date shims against the real release they emulate, on inputs beyond the items' cases.

These run only on an interpreter that ships the change (3.13 or 3.14) and skip on the 3.12 the sandbox targets.
"""

import collections
import copy
import dataclasses
import datetime
import itertools
import sys
import typing
from typing import Generic, Protocol, TypeVar

import pytest

from docs_over_priors.natural.shims import (
    copy_replace,
    datetime_date_strptime,
    datetime_time_strptime,
    typing_get_protocol_members,
    typing_is_protocol,
)

needs_313 = pytest.mark.skipif(sys.version_info < (3, 13), reason="the real change ships with Python 3.13")
needs_314 = pytest.mark.skipif(sys.version_info < (3, 14), reason="the real change ships with Python 3.14")
T = TypeVar("T")
DATE_STRINGS = [
    "2024-02-29",
    "2023-02-29",
    "2016-12-31",
    "1999-1-5",
    "2024-13-01",
    "2024-00-10",
    "24-03-15",
    "2024-03-15 ",
    "",
    "x",
    "2024-03-15 12:00:00",
    "2016-12-31 23:59:60",
    "2012-06-30 23:59:61",
    "2024-03-15 25:00:00",
    "0001-01-01",
    "9999-12-31",
]
DATE_FORMATS = ["%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d/%m", "%Y%m%d", "%y-%m-%d", "%j %Y", "%Y-W%W-%w", "%Y-%m-%d %z"]
TIME_STRINGS = ["00:00:00", "23:59:59", "23:59:60", "23:59:61", "24:00:00", "12:30", "1:2:3", "", "x", "12:30:45.5"]
TIME_FORMATS = ["%H:%M:%S", "%H:%M", "%I:%M %p", "%H:%M:%S.%f", "%H:%M:%S %z", "%H%M", "%d %H:%M", "%Y-%m-%d %H:%M"]


def outcome(function, *args):
    """The value of `function(*args)`, or the type of the exception it raised."""
    try:
        return function(*args)
    except Exception as error:  # the exception type is part of the behaviour under test
        return type(error)


class Plain:
    pass


class Quack(Protocol):
    def quack(self) -> str: ...

    size: int


class Sub(Quack, Protocol):
    def swim(self) -> None: ...

    @property
    def depth(self) -> int: ...


class Walker(Quack):
    pass


class Box(Protocol[T]):
    item: T

    def get(self) -> T: ...


class Boxed(Generic[T]):
    pass


class Runtime(Protocol):
    __slots__ = ()

    def read(self) -> bytes: ...


@needs_313
def test_get_protocol_members_matches_the_release():
    candidates = [
        Quack,
        Sub,
        Walker,
        Box,
        Box[int],
        Boxed,
        Plain,
        Runtime,
        Protocol,
        Generic,
        int,
        None,
        "Quack",
        Plain(),
    ]
    for tp in candidates:
        ours = outcome(typing_get_protocol_members.get_protocol_members, tp)
        real = outcome(typing.get_protocol_members, tp)
        assert ours == real, tp


@needs_313
def test_is_protocol_matches_the_release():
    candidates = [Quack, Sub, Walker, Box, Box[int], Boxed, Plain, Runtime, Protocol, Generic, int, None, "Quack"]
    for tp in candidates:
        assert typing_is_protocol.is_protocol(tp) == typing.is_protocol(tp), tp


@needs_314
def test_date_strptime_matches_the_release():
    for string, fmt in itertools.product(DATE_STRINGS, DATE_FORMATS):
        ours = outcome(datetime_date_strptime.date.strptime, string, fmt)
        real = outcome(datetime.date.strptime, string, fmt)
        assert (ours == real) if ours is not None else real is None, (string, fmt)
        assert isinstance(ours, datetime.date) == isinstance(real, datetime.date)


@needs_314
def test_time_strptime_matches_the_release():
    for string, fmt in itertools.product(TIME_STRINGS, TIME_FORMATS):
        ours = outcome(datetime_time_strptime.time.strptime, string, fmt)
        real = outcome(datetime.time.strptime, string, fmt)
        assert ours == real, (string, fmt)


@needs_314
def test_the_shimmed_classes_still_recognise_released_instances():
    assert isinstance(datetime.date(2024, 1, 1), datetime_date_strptime.date)
    assert isinstance(datetime.datetime(2024, 1, 1), datetime_date_strptime.date)
    assert isinstance(datetime.time(1, 2), datetime_time_strptime.time)


Pair = collections.namedtuple("Pair", "left right")


@dataclasses.dataclass(frozen=True)
class Frozen:
    left: int
    right: int = 0


@dataclasses.dataclass
class Counted:
    left: int
    right: int = dataclasses.field(init=False, default=5)


class Custom:
    def __init__(self, value):
        self.value = value

    def __replace__(self, **changes):
        return Custom(changes.get("value", self.value))


class Inherits(Custom):
    pass


@needs_313
def test_replace_matches_the_release():
    stamp = datetime.datetime(2024, 3, 15, 8, 30, 15, 7)
    cases = [
        (Pair(1, 2), {"left": 9}),
        (Pair(1, 2), {"middle": 9}),
        (Pair(1, 2), {}),
        (Frozen(1, 2), {"right": 7}),
        (Frozen(1), {"nope": 1}),
        (Counted(1), {"right": 2}),
        (Counted(1), {"left": 2}),
        (stamp, {"year": 2000, "microsecond": 0}),
        (stamp.date(), {"day": 1}),
        (stamp.time(), {"hour": 23}),
        (stamp, {"month": 13}),
        (stamp.date(), {"hour": 1}),
        ([1, 2], {}),
        ({"a": 1}, {"a": 2}),
        ("text", {}),
        (3, {}),
        (None, {}),
    ]
    for obj, changes in cases:
        ours = outcome(lambda o=obj, c=changes: copy_replace.replace(o, **c))
        real = outcome(lambda o=obj, c=changes: copy.replace(o, **c))
        assert ours == real, (obj, changes)
    assert copy_replace.replace(Custom(1), value=4).value == copy.replace(Custom(1), value=4).value
    assert copy_replace.replace(Inherits(1), value=4).value == copy.replace(Inherits(1), value=4).value
    assert outcome(copy_replace.replace, Custom) == outcome(copy.replace, Custom)
