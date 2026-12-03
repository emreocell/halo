"""Types shared by the mutation families and the renderers that consume them."""

import random
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from docs_over_priors.pool import Param, PoolFunction

PLACEHOLDER = re.compile(r"<([a-z][a-z0-9_]*)>")
LIB_API = "lib_api"

Behaviour = Callable[[Callable], Callable]


@dataclass(frozen=True)
class ApiView:
    """How the library exposes one function after a mutation: its name and parameter list."""

    name: str
    params: tuple[Param, ...]

    def signature(self) -> str:
        parts: list[str] = []
        for index, param in enumerate(self.params):
            if param.kw_only and not any(earlier.kw_only for earlier in self.params[:index]):
                parts.append("*")
            parts.append(f"{param.name}={param.default!r}" if param.has_default else param.name)
        return ", ".join(parts)


@dataclass(frozen=True)
class Call:
    """A call to a library function plus the statements that bring its value back to the original shape.

    Texts are templates: `<param>` names the solve-side variable that holds the
    original parameter `param`, and `<result>` the variable that receives the value.
    """

    name: str
    args: tuple[str, ...]
    after: tuple[str, ...] = ()

    def render(self, binding: Mapping[str, str], target: str, owner: str = LIB_API, receiver: str = "") -> list[str]:
        """Statements that call the function as an attribute of the imported module `owner`.

        With a `receiver` (a class path under `owner`, such as `Series.str`) the function is a method, called on the
        first argument, which already holds the object, through the accessor the path names (`values.str`).
        """
        names = {**binding, "result": target}
        filled = [fill(arg, names) for arg in self.args]
        callee = f"{owner}.{self.name}"
        if receiver:
            accessor = receiver.partition(".")[2]
            callee = f"{filled.pop(0)}{f'.{accessor}' if accessor else ''}.{self.name}"
        arguments = ", ".join(filled)
        return [f"{target} = {callee}({arguments})", *(fill(line, names) for line in self.after)]


def fill(template: str, names: Mapping[str, str]) -> str:
    return PLACEHOLDER.sub(lambda match: names[match.group(1)], template)


def refs(names: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"<{name}>" for name in names)


@dataclass(frozen=True)
class Mutation:
    """Everything a family decides about one item: the new API, its changelog and both calls.

    `reference_call` meets the task through the mutated API; `naive_call` is written
    from the original one. `shim_body` replaces the wrapper's default pass-through
    body. `spec` maps the original function to the behaviour a task phrased in
    domain terms asks for, when that differs from the original; `task_note` is the
    requirement phrase that goes with it, and `control_after` holds the statements
    the unmutated API needs to meet that same task.

    `behaviour` is the documented mutated behaviour written host-side, independently
    of `shim_body`: it maps the original function to one taking the required
    arguments as the mutated API reads them. Only families that change what a
    function computes have one, and only they can serve as an item's library step.
    `input_shift` maps a required parameter to the offset between the original
    meaning of a value and the mutated one.
    """

    view: ApiView
    changelog: str
    reference_call: Call
    naive_call: Call
    details: dict[str, str]
    shim_body: str | None = None
    doc_notes: tuple[str, ...] = ()
    return_text: str | None = None
    param_text: Mapping[str, str] = field(default_factory=dict)
    spec: Behaviour | None = None
    task_note: str = ""
    control_after: tuple[str, ...] = ()
    behaviour: Behaviour | None = None
    input_shift: Mapping[str, int] = field(default_factory=dict)
    doc_summary: str | None = None
    band_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MutationFamily:
    """`seen_in_training` is False for families held out of the training split entirely.

    `is_library_eligible` narrows `is_eligible` for the item's last step: a
    mutation that wipes out its input there leaves the whole item with one answer.
    """

    name: str
    is_eligible: Callable[[PoolFunction], bool]
    mutate: Callable[[PoolFunction, random.Random], Mutation]
    seen_in_training: bool = True
    changes_behaviour: bool = False
    is_library_eligible: Callable[[PoolFunction], bool] = lambda function: True


def original_view(function: PoolFunction) -> ApiView:
    return ApiView(function.name, function.params)


def required_names(function: PoolFunction) -> tuple[str, ...]:
    return tuple(param.name for param in function.required_params)


def unchanged(function: PoolFunction) -> Mutation:
    """The no-op mutation behind control items: the API is as documented upstream."""
    call = Call(function.name, refs(required_names(function)))
    return Mutation(original_view(function), "", call, call, {})
