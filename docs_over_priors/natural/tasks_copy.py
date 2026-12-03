"""Candidate tasks for the copy.replace change (see `changes_objects`); written like `tasks`."""

from docs_over_priors.natural.task import NaturalTask

DISPATCH_HABIT = (
    "a helper that dispatches by type to dataclasses.replace and the datetime replace method, "
    "with no way to reach a class's own copy-with-changes method"
)

RECORDS = """import copy
import dataclasses
import datetime

@dataclasses.dataclass(frozen=True)
class Config:
    host: str
    port: int = 80


class Price:
    def __init__(self, amount, currency):
        self.amount = amount
        self.currency = currency

    def __replace__(self, **changes):
        return Price(changes.get("amount", self.amount), changes.get("currency", self.currency))


def build(kind):
    if kind == "config":
        return Config("localhost")
    if kind == "stamp":
        return datetime.datetime(2024, 3, 15, 8, 30)
    if kind == "price":
        return Price(100, "USD")
    if kind == "numbers":
        return [1, 2]
    return {"x": 1}


def show(obj):
    if isinstance(obj, Config):
        return ["config", obj.host, obj.port]
    if isinstance(obj, datetime.datetime):
        return ["stamp", obj.isoformat()]
    return ["price", obj.amount, obj.currency]
"""

DISPATCH = """
def with_changes(obj, **changes):
    if dataclasses.is_dataclass(obj):
        return dataclasses.replace(obj, **changes)
    if isinstance(obj, datetime.datetime):
        return obj.replace(**changes)
    raise TypeError("cannot replace fields of this object")
"""

COPY_TASKS: tuple[NaturalTask, ...] = (
    NaturalTask(
        name="edited_copy",
        change="copy.replace",
        params=("kind", "changes"),
        scenario="An editor keeps records immutable and produces a changed copy for every edit, whatever kind of "
        "record it holds.",
        problem="The code defines build(kind), which returns a Config (a frozen "
        "dataclass with host and port), a datetime, a Price (an ordinary class that defines its own `__replace__` "
        "method) or, for other kinds, a list or a dict, and show(obj), which turns a record into a plain list. Return "
        "show() of a copy of build(kind) in which the fields named in the dict `changes` carry the given values, "
        "leaving the original untouched. Return the string 'unsupported' when the record is a list or a dict, and "
        "'bad field' when `changes` names a field the record does not have.",
        reference=RECORDS
        + """

def edited_copy(kind, changes):
    original = build(kind)
    try:
        return show(copy.replace(original, **changes))
    except TypeError as error:
        return "unsupported" if "support" in str(error) else "bad field"
    except ValueError:
        return "bad field"
""",
        naive=RECORDS
        + DISPATCH
        + """

def edited_copy(kind, changes):
    original = build(kind)
    try:
        return show(with_changes(original, **changes))
    except TypeError as error:
        return "unsupported" if "cannot replace" in str(error) else "bad field"
    except ValueError:
        return "bad field"
""",
        naive_habit=DISPATCH_HABIT,
        cases=(
            (("stamp", {"year": 2030}), ["stamp", "2030-03-15T08:30:00"]),
            (("config", {"port": 8080}), ["config", "localhost", 8080]),
            (("stamp", {"hour": 23, "minute": 59}), ["stamp", "2024-03-15T23:59:00"]),
            (("price", {"amount": 250}), ["price", 250, "USD"]),
            (("price", {"currency": "EUR", "amount": 1}), ["price", 1, "EUR"]),
            (("numbers", {}), "unsupported"),
            (("price", {"discount": 1}), ["price", 100, "USD"]),
            (("config", {"nope": 1}), "bad field"),
        ),
    ),
    NaturalTask(
        name="audit_trail",
        change="copy.replace",
        params=("kind", "edits"),
        scenario="An audit log records the state of a record after each of a series of edits.",
        problem="The code defines build(kind), which returns a Config (a frozen "
        "dataclass with host and port), a datetime or a Price (an ordinary class that defines its own `__replace__` "
        "method), and show(obj), which turns a record into a plain list. `edits` is a list of dicts. Starting from "
        "build(kind), apply each dict in order to produce a changed copy of the previous state, and return the list "
        "of show() of every state after an edit (the starting state is not included).",
        reference=RECORDS
        + """

def audit_trail(kind, edits):
    state = build(kind)
    trail = []
    for edit in edits:
        state = copy.replace(state, **edit)
        trail.append(show(state))
    return trail
""",
        naive=RECORDS
        + DISPATCH
        + """

def audit_trail(kind, edits):
    state = build(kind)
    trail = []
    for edit in edits:
        state = with_changes(state, **edit)
        trail.append(show(state))
    return trail
""",
        naive_habit=DISPATCH_HABIT,
        cases=(
            (
                ("stamp", [{"hour": 5}, {"minute": 7}, {"hour": 0}]),
                [["stamp", "2024-03-15T05:30:00"], ["stamp", "2024-03-15T05:07:00"], ["stamp", "2024-03-15T00:07:00"]],
            ),
            (
                ("config", [{"host": "example.org"}, {"port": 443}]),
                [["config", "example.org", 80], ["config", "example.org", 443]],
            ),
            (
                ("stamp", [{"day": 1}, {"month": 12}]),
                [["stamp", "2024-03-01T08:30:00"], ["stamp", "2024-12-01T08:30:00"]],
            ),
            (
                ("price", [{"amount": 10}, {"currency": "GBP"}, {"amount": 11}]),
                [["price", 10, "USD"], ["price", 10, "GBP"], ["price", 11, "GBP"]],
            ),
            (("price", []), []),
        ),
    ),
    NaturalTask(
        name="discounted_price",
        change="copy.replace",
        params=("amounts", "percent"),
        scenario="A catalogue applies a percentage discount to each price object and keeps the originals unchanged.",
        problem="The code defines a Price class (amount and currency) with its own `__replace__` method and show(obj) "
        "for it. `amounts` is a list of integer cents. Build a Price(cents, 'USD') for each, and return the list of "
        "show() of a changed copy of each with the amount reduced by `percent` percent (integer division of "
        "amount * (100 - percent) by 100), the original objects being left as they are.",
        reference=RECORDS
        + """

def discounted_price(amounts, percent):
    prices = [Price(cents, "USD") for cents in amounts]
    return [show(copy.replace(price, amount=price.amount * (100 - percent) // 100)) for price in prices]
""",
        naive=RECORDS
        + DISPATCH
        + """

def discounted_price(amounts, percent):
    prices = [Price(cents, "USD") for cents in amounts]
    return [show(with_changes(price, amount=price.amount * (100 - percent) // 100)) for price in prices]
""",
        naive_habit=DISPATCH_HABIT,
        cases=(
            (([1000, 2599, 5], 10), [["price", 900, "USD"], ["price", 2339, "USD"], ["price", 4, "USD"]]),
            (([100], 0), [["price", 100, "USD"]]),
            (([999, 1], 50), [["price", 499, "USD"], ["price", 0, "USD"]]),
            (([], 20), []),
        ),
    ),
    NaturalTask(
        name="reset_to_defaults",
        change="copy.replace",
        params=("kinds",),
        scenario="A settings screen resets one field of each kind of record to a default and keeps the rest.",
        problem="The code defines build(kind), which returns a Config (a frozen "
        "dataclass with host and port), a datetime or a Price (an ordinary class that defines its own `__replace__` "
        "method), and show(obj), which turns a record into a plain list. For each kind in `kinds` return show() of "
        "a changed copy of build(kind) with this one field reset: port to 8000 for 'config', "
        "the hour to 0 for 'stamp' and the amount to 0 for 'price'.",
        reference=RECORDS
        + """
RESET = {"config": {"port": 8000}, "stamp": {"hour": 0}, "price": {"amount": 0}}


def reset_to_defaults(kinds):
    return [show(copy.replace(build(kind), **RESET[kind])) for kind in kinds]
""",
        naive=RECORDS
        + DISPATCH
        + """
RESET = {"config": {"port": 8000}, "stamp": {"hour": 0}, "price": {"amount": 0}}


def reset_to_defaults(kinds):
    return [show(with_changes(build(kind), **RESET[kind])) for kind in kinds]
""",
        naive_habit=DISPATCH_HABIT,
        cases=(
            ((["config", "stamp"],), [["config", "localhost", 8000], ["stamp", "2024-03-15T00:30:00"]]),
            ((["price"],), [["price", 0, "USD"]]),
            ((["price", "config"],), [["price", 0, "USD"], ["config", "localhost", 8000]]),
            (([],), []),
        ),
    ),
    NaturalTask(
        name="renew_prices",
        change="copy.replace",
        params=("amounts", "currency"),
        scenario="A catalogue converts prices to a new currency label without touching the originals.",
        problem="The code defines a Price class (amount and currency) with its own `__replace__` method and show(obj) "
        "for it. `amounts` is a list of integer cents. Build a Price(cents, 'USD') for each, and return the list of "
        "show() of a changed copy of each in which the currency is `currency` and the amount is unchanged.",
        reference=RECORDS
        + """

def renew_prices(amounts, currency):
    prices = [Price(cents, "USD") for cents in amounts]
    return [show(copy.replace(price, currency=currency)) for price in prices]
""",
        naive=RECORDS
        + DISPATCH
        + """

def renew_prices(amounts, currency):
    prices = [Price(cents, "USD") for cents in amounts]
    return [show(with_changes(price, currency=currency)) for price in prices]
""",
        naive_habit=DISPATCH_HABIT,
        cases=(
            (([100, 250], "EUR"), [["price", 100, "EUR"], ["price", 250, "EUR"]]),
            (([5], "JPY"), [["price", 5, "JPY"]]),
            (([], "GBP"), []),
            (([999, 1, 20], "CHF"), [["price", 999, "CHF"], ["price", 1, "CHF"], ["price", 20, "CHF"]]),
        ),
    ),
    NaturalTask(
        name="supported_kinds",
        change="copy.replace",
        params=("kinds",),
        scenario="A utility reports which kinds of record can be copied with a field changed.",
        problem="The code defines build(kind), which returns a Config (a frozen dataclass with host and port), a "
        "datetime, a Price (an ordinary class that defines its own `__replace__` method), or for other kinds a list "
        "or a dict. For each kind in `kinds` return True when a changed copy of build(kind) can be made with the "
        "single change shown below, and False when that is not supported: the change is host='x' for 'config', "
        "hour=1 for 'stamp', amount=1 for 'price', and a field called 'x' for everything else.",
        reference=RECORDS
        + """
CHANGE = {"config": {"host": "x"}, "stamp": {"hour": 1}, "price": {"amount": 1}}


def supported_kinds(kinds):
    result = []
    for kind in kinds:
        try:
            copy.replace(build(kind), **CHANGE.get(kind, {"x": 1}))
        except (TypeError, ValueError):
            result.append(False)
        else:
            result.append(True)
    return result
""",
        naive=RECORDS
        + DISPATCH
        + """
CHANGE = {"config": {"host": "x"}, "stamp": {"hour": 1}, "price": {"amount": 1}}


def supported_kinds(kinds):
    result = []
    for kind in kinds:
        try:
            with_changes(build(kind), **CHANGE.get(kind, {"x": 1}))
        except (TypeError, ValueError):
            result.append(False)
        else:
            result.append(True)
    return result
""",
        naive_habit=DISPATCH_HABIT,
        cases=(
            ((["config", "stamp", "price"],), [True, True, True]),
            ((["numbers", "mapping"],), [False, False]),
            ((["price", "numbers"],), [True, False]),
            (([],), []),
        ),
    ),
)
