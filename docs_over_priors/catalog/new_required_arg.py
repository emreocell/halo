"""Family `new_required_arg`: the function gains a required keyword-only argument.

Some items ask for the unrestricted result (the argument takes its neutral value),
others for a restricted one, so the value to pass comes from the task. Held out of
the training split entirely.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass

from docs_over_priors.catalog.mutation import ApiView, Call, Mutation, MutationFamily, refs, required_names
from docs_over_priors.pool import Param, PoolFunction


@dataclass(frozen=True)
class Extension:
    """A new keyword-only parameter that post-processes a list result."""

    key: str
    description: str
    neutral: str
    shim_line: str
    task_phrase: str
    control_line: str
    active_values: tuple[str, ...]
    spec: Callable[[str], Callable[[Callable], Callable]]
    changelog: str
    doc_notes: tuple[str, ...] = ()


def _limit_spec(value: str) -> Callable[[Callable], Callable]:
    count = int(value)
    return lambda original: lambda *args: original(*args)[:count]


def _reverse_spec(_: str) -> Callable[[Callable], Callable]:
    return lambda original: lambda *args: original(*args)[::-1]


EXTENSIONS = (
    Extension(
        key="limit",
        description="the maximum number of results returned, or None to return all of them",
        neutral="None",
        shim_line="return result if limit is None else result[:limit]",
        task_phrase="keep only the first {value} of the results",
        control_line="<result> = <result>[:{value}]",
        active_values=("2", "3", "4"),
        spec=_limit_spec,
        changelog="`{name}` takes a new required keyword-only argument `limit`: the maximum number of results, "
        "or `None` for all of them.",
    ),
    Extension(
        key="reverse",
        description="True returns the results in reverse order, False keeps the usual order",
        neutral="False",
        shim_line="return result[::-1] if reverse else result",
        task_phrase="give the results in reverse order",
        control_line="<result> = <result>[::-1]",
        active_values=("True",),
        spec=_reverse_spec,
        changelog="`{name}` now requires the keyword-only argument `reverse`; pass `True` for reversed output and "
        "`False` for the usual order.",
        doc_notes=("The return description gives the order when `reverse` is False.",),
    ),
)


def is_eligible(function: PoolFunction) -> bool:
    return function.supports_list_mutations


def mutate(function: PoolFunction, rng: random.Random) -> Mutation:
    extension = rng.choice(EXTENSIONS)
    value = extension.neutral
    task_note = ""
    control_after: tuple[str, ...] = ()
    spec = None
    if rng.random() < 0.5:
        value = rng.choice(extension.active_values)
        task_note = extension.task_phrase.format(value=value)
        control_after = (extension.control_line.format(value=value),)
        spec = extension.spec(value)
    new_param = Param(extension.key, extension.description, kw_only=True)
    params = (*function.params, new_param)
    call_args = ", ".join(param.name for param in function.params)
    return Mutation(
        view=ApiView(function.name, params),
        changelog=extension.changelog.format(name=function.name),
        reference_call=Call(function.name, (*refs(required_names(function)), f"{extension.key}={value}")),
        naive_call=Call(function.name, refs(required_names(function))),
        details={"argument": extension.key, "value": value},
        shim_body=f"result = _original_{function.name}({call_args})\n{extension.shim_line}",
        doc_notes=extension.doc_notes,
        param_text={extension.key: extension.description},
        spec=spec,
        task_note=task_note,
        control_after=control_after,
    )


NEW_REQUIRED_ARG = MutationFamily("new_required_arg", is_eligible, mutate, seen_in_training=False)
