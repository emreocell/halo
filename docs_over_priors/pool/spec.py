"""Declarative description of one base function of the synthetic library."""

import random
from collections.abc import Callable
from dataclasses import dataclass


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


MISSING = _Missing()


@dataclass(frozen=True)
class Param:
    """One parameter. A parameter with a default also carries the value it flips to.

    `default_behavior` states, as a requirement on the result, what the original
    default produces; it keeps the task unambiguous when a mutation changes that
    default. `kw_only` marks a parameter that must be passed by keyword.
    `flip_erases_input` marks a flipped default that makes the result independent
    of the other arguments (a product accumulated from 0).
    """

    name: str
    description: str
    default: object = MISSING
    flipped_default: object = MISSING
    default_behavior: str = ""
    kw_only: bool = False
    flip_erases_input: bool = False

    @property
    def has_default(self) -> bool:
        return self.default is not MISSING


@dataclass(frozen=True)
class PoolFunction:
    """A pure, deterministic function wrapped from the standard library.

    `source` defines a function called `name`, imports its modules under private
    aliases, and returns only builtin types (lists, tuples, dicts, scalars). `case`
    draws one positional argument tuple for the required parameters. `supports_list_mutations`
    enables mutations that require a list result.
    """

    name: str
    library: str
    summary: str
    returns: str
    params: tuple[Param, ...]
    task: str
    aliases: tuple[str, ...]
    source: str
    case: Callable[[random.Random], tuple]
    order_sensitive: bool = True
    supports_list_mutations: bool = False

    @property
    def required_params(self) -> tuple[Param, ...]:
        return tuple(param for param in self.params if not param.has_default)

    @property
    def default_params(self) -> tuple[Param, ...]:
        return tuple(param for param in self.params if param.has_default)

    def task_text(self) -> str:
        clauses = [param.default_behavior for param in self.default_params]
        return " ".join([self.task, *clauses])

    def load(self) -> Callable:
        """Compile the source on the host and return the original function.

        Pool sources are trusted code written in this package, unlike candidates.
        """
        namespace: dict = {}
        exec(compile(self.source, f"<pool:{self.name}>", "exec"), namespace)
        return namespace[self.name]
