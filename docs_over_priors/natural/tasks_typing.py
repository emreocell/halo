"""Candidate tasks for the typing protocol introspection changes (see `changes_objects`); written like `tasks`."""

from docs_over_priors.natural.task import NaturalTask

DIR_HABIT = (
    "the public names of dir(cls), which misses a member declared only by an annotation, as the only way to list a "
    "protocol's members before 3.13"
)
SUBCLASS_HABIT = (
    "issubclass(cls, typing.Protocol) as the protocol test, which is also true for Protocol itself and for ordinary "
    "classes that merely inherit a protocol"
)

PROTOCOLS = """import typing
from typing import Generic, Protocol, TypeVar

T = TypeVar("T")


class Reader(Protocol):
    def read(self, size: int) -> bytes: ...

    def close(self) -> None: ...


class Sized2D(Protocol):
    width: int
    height: int

    def area(self) -> int: ...


class Seekable(Reader, Protocol):
    position: int

    def seek(self, offset: int) -> int: ...


class Box(Protocol[T]):
    item: T

    def unwrap(self) -> T: ...


class Plain:
    label: str

    def describe(self) -> str:
        return "plain"


class FileReader(Reader):
    def read(self, size: int) -> bytes:
        return b""

    def close(self) -> None:
        return None
"""

TYPING_TASKS: tuple[NaturalTask, ...] = (
    NaturalTask(
        name="required_members",
        change="typing.get_protocol_members",
        params=("name",),
        scenario="A plugin loader prints what a plugin must provide before it can be registered under a protocol.",
        problem="The protocol classes Reader, Sized2D, Seekable (which extends Reader) and Box (a generic protocol) "
        "are defined in the code. Return the sorted list of the names of all members that the protocol called `name` "
        "requires, both methods and attributes declared only by an annotation, and including the members it "
        "inherits from other protocols. Return the string 'not a protocol' when `name` names Plain, FileReader or "
        "anything that is not a protocol class.",
        reference=PROTOCOLS
        + """
CLASSES = {"Reader": Reader, "Sized2D": Sized2D, "Seekable": Seekable, "Box": Box, "Plain": Plain, "FileReader": FileReader}


def required_members(name):
    try:
        return sorted(typing.get_protocol_members(CLASSES[name]))
    except (KeyError, TypeError):
        return "not a protocol"
""",
        naive=PROTOCOLS
        + """
CLASSES = {"Reader": Reader, "Sized2D": Sized2D, "Seekable": Seekable, "Box": Box, "Plain": Plain, "FileReader": FileReader}


def required_members(name):
    cls = CLASSES.get(name)
    if cls is None or not issubclass(cls, Protocol) or cls is Protocol:
        return "not a protocol"
    return sorted(member for member in dir(cls) if not member.startswith("_"))
""",
        naive_habit=DIR_HABIT,
        cases=(
            (("Reader",), ["close", "read"]),
            (("Sized2D",), ["area", "height", "width"]),
            (("Seekable",), ["close", "position", "read", "seek"]),
            (("Box",), ["item", "unwrap"]),
            (("Plain",), "not a protocol"),
            (("Missing",), "not a protocol"),
        ),
    ),
    NaturalTask(
        name="missing_for_protocol",
        change="typing.get_protocol_members",
        params=("name", "provided"),
        scenario="A conformance checker tells a plugin author which members are still missing for a protocol.",
        problem="The protocol classes Reader, Sized2D, Seekable (which extends Reader) and Box (a generic protocol) "
        "are defined in the code. `provided` is a list of member names a plugin offers. Return the sorted list of "
        "the members the protocol called `name` requires (methods and annotation-only attributes, inherited ones "
        "included) that are not in `provided`.",
        reference=PROTOCOLS
        + """
CLASSES = {"Reader": Reader, "Sized2D": Sized2D, "Seekable": Seekable, "Box": Box}


def missing_for_protocol(name, provided):
    return sorted(typing.get_protocol_members(CLASSES[name]) - set(provided))
""",
        naive=PROTOCOLS
        + """
CLASSES = {"Reader": Reader, "Sized2D": Sized2D, "Seekable": Seekable, "Box": Box}


def missing_for_protocol(name, provided):
    members = {member for member in dir(CLASSES[name]) if not member.startswith("_")}
    return sorted(members - set(provided))
""",
        naive_habit=DIR_HABIT,
        cases=(
            (("Reader", ["read"]), ["close"]),
            (("Sized2D", ["width", "area"]), ["height"]),
            (("Seekable", ["read", "close", "seek"]), ["position"]),
            (("Box", []), ["item", "unwrap"]),
            (("Sized2D", ["width", "height", "area"]), []),
        ),
    ),
    NaturalTask(
        name="conforms_to_protocol",
        change="typing.get_protocol_members",
        params=("name", "provided"),
        scenario="A registry accepts an object for a protocol only when it offers every member the protocol names.",
        problem="The protocol classes Reader, Sized2D, Seekable (which extends Reader) and Box (a generic protocol) "
        "are defined in the code. `provided` is a list of the member names an object offers. Return True when it "
        "offers every member the protocol called `name` requires (methods and annotation-only attributes, inherited "
        "ones included), otherwise False.",
        reference=PROTOCOLS
        + """
CLASSES = {"Reader": Reader, "Sized2D": Sized2D, "Seekable": Seekable, "Box": Box}


def conforms_to_protocol(name, provided):
    return typing.get_protocol_members(CLASSES[name]) <= set(provided)
""",
        naive=PROTOCOLS
        + """
CLASSES = {"Reader": Reader, "Sized2D": Sized2D, "Seekable": Seekable, "Box": Box}


def conforms_to_protocol(name, provided):
    members = {member for member in dir(CLASSES[name]) if not member.startswith("_")}
    return members <= set(provided)
""",
        naive_habit=DIR_HABIT,
        cases=(
            (("Sized2D", ["area"]), False),
            (("Sized2D", ["area", "width", "height"]), True),
            (("Reader", ["read", "close", "extra"]), True),
            (("Seekable", ["read", "close", "seek"]), False),
            (("Seekable", ["read", "close", "seek", "position"]), True),
            (("Box", ["unwrap"]), False),
        ),
    ),
    NaturalTask(
        name="protocol_member_counts",
        change="typing.get_protocol_members",
        params=("names",),
        scenario="A documentation tool reports how large each protocol interface is.",
        problem="The protocol classes Reader, Sized2D, Seekable (which extends Reader) and Box (a generic protocol), "
        "and the ordinary classes Plain and FileReader, are defined in the code. For each name in `names` return a "
        "pair (name, count): the number of members that protocol requires (methods and annotation-only "
        "attributes, inherited ones included), or (name, -1) when it is not a protocol class.",
        reference=PROTOCOLS
        + """
CLASSES = {"Reader": Reader, "Sized2D": Sized2D, "Seekable": Seekable, "Box": Box, "Plain": Plain, "FileReader": FileReader}


def protocol_member_counts(names):
    counts = []
    for name in names:
        try:
            counts.append((name, len(typing.get_protocol_members(CLASSES[name]))))
        except TypeError:
            counts.append((name, -1))
    return counts
""",
        naive=PROTOCOLS
        + """
CLASSES = {"Reader": Reader, "Sized2D": Sized2D, "Seekable": Seekable, "Box": Box, "Plain": Plain, "FileReader": FileReader}


def protocol_member_counts(names):
    counts = []
    for name in names:
        cls = CLASSES[name]
        if issubclass(cls, Protocol) and cls is not Protocol:
            counts.append((name, len([member for member in dir(cls) if not member.startswith("_")])))
        else:
            counts.append((name, -1))
    return counts
""",
        naive_habit=DIR_HABIT,
        cases=(
            ((["Reader", "Sized2D"],), [("Reader", 2), ("Sized2D", 3)]),
            ((["Seekable", "Box"],), [("Seekable", 4), ("Box", 2)]),
            ((["Plain", "Reader"],), [("Plain", -1), ("Reader", 2)]),
            ((["FileReader"],), [("FileReader", -1)]),
            (([],), []),
        ),
    ),
    NaturalTask(
        name="protocol_names",
        change="typing.is_protocol",
        params=("names",),
        scenario="A code-generation step lists which of the named types are protocol classes.",
        problem="The protocol classes Reader, Sized2D, Seekable and Box (a generic protocol), the ordinary classes "
        "Plain and FileReader (FileReader inherits from the protocol Reader) and typing.Protocol itself are "
        "available in the code under the names 'Reader', 'Sized2D', 'Seekable', 'Box', 'Plain', 'FileReader' and "
        "'Protocol'. Return the sorted list of those among `names` that are protocol classes (a class that is "
        "defined as a protocol; neither typing.Protocol itself nor a class that only inherits a protocol).",
        reference=PROTOCOLS
        + """
CLASSES = {
    "Reader": Reader,
    "Sized2D": Sized2D,
    "Seekable": Seekable,
    "Box": Box,
    "Plain": Plain,
    "FileReader": FileReader,
    "Protocol": Protocol,
}


def protocol_names(names):
    return sorted(name for name in names if typing.is_protocol(CLASSES[name]))
""",
        naive=PROTOCOLS
        + """
CLASSES = {
    "Reader": Reader,
    "Sized2D": Sized2D,
    "Seekable": Seekable,
    "Box": Box,
    "Plain": Plain,
    "FileReader": FileReader,
    "Protocol": Protocol,
}


def protocol_names(names):
    return sorted(name for name in names if issubclass(CLASSES[name], Protocol))
""",
        naive_habit=SUBCLASS_HABIT,
        cases=(
            ((["Reader", "Plain", "FileReader"],), ["Reader"]),
            ((["Protocol", "Box"],), ["Box"]),
            ((["Seekable", "Sized2D", "Plain"],), ["Seekable", "Sized2D"]),
            ((["Plain"],), []),
            ((["FileReader", "Protocol", "Reader", "Box"],), ["Box", "Reader"]),
        ),
    ),
    NaturalTask(
        name="is_declared_protocol",
        change="typing.is_protocol",
        params=("name",),
        scenario="A linter decides whether a class body may leave a method undefined, which only a protocol allows.",
        problem="The protocol classes Reader, Sized2D, Seekable and Box (a generic protocol), the ordinary classes "
        "Plain and FileReader (which inherits from the protocol Reader), and typing.Protocol are available under "
        "the names 'Reader', 'Sized2D', 'Seekable', 'Box', 'Plain', 'FileReader' and 'Protocol'. Return True when "
        "the class called `name` is a protocol class in its own right, otherwise False.",
        reference=PROTOCOLS
        + """
CLASSES = {
    "Reader": Reader,
    "Sized2D": Sized2D,
    "Seekable": Seekable,
    "Box": Box,
    "Plain": Plain,
    "FileReader": FileReader,
    "Protocol": Protocol,
}


def is_declared_protocol(name):
    return typing.is_protocol(CLASSES[name])
""",
        naive=PROTOCOLS
        + """
CLASSES = {
    "Reader": Reader,
    "Sized2D": Sized2D,
    "Seekable": Seekable,
    "Box": Box,
    "Plain": Plain,
    "FileReader": FileReader,
    "Protocol": Protocol,
}


def is_declared_protocol(name):
    return issubclass(CLASSES[name], Protocol)
""",
        naive_habit=SUBCLASS_HABIT,
        cases=(
            (("Reader",), True),
            (("FileReader",), False),
            (("Protocol",), False),
            (("Box",), True),
            (("Plain",), False),
        ),
    ),
)
