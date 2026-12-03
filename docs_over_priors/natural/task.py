"""One candidate task of the natural slice: a function written against a real change, with pinned hidden cases."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NaturalTask:
    name: str
    change: str
    params: tuple[str, ...]
    scenario: str
    problem: str
    reference: str
    naive: str
    naive_habit: str
    cases: tuple[tuple[tuple, object], ...]
