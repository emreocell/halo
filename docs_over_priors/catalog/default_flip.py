"""Family `default_flip`: one default value changes, so omitting the argument now means something else.

As a domain step the task describes the old default's effect, so a correct solution
passes the old value explicitly while a habitual one omits it. As a library step the
task keeps the library's defaults, so the new default decides the result.
"""

import dataclasses
import random

from docs_over_priors.catalog.mutation import (
    ApiView,
    Behaviour,
    Call,
    Mutation,
    MutationFamily,
    refs,
    required_names,
)
from docs_over_priors.pool import PoolFunction

CHANGELOG_TEMPLATES = (
    "The default of `{param}` in `{name}` changed from `{old}` to `{new}`. Callers that relied on the old "
    "default must now pass `{param}` explicitly.",
    "Behavior change: `{param}` of `{name}` now defaults to `{new}`; before this release it defaulted to `{old}`.",
    "`{name}`: new default `{param}={new}` (previously `{param}={old}`).",
)


def is_eligible(function: PoolFunction) -> bool:
    return bool(function.default_params)


def is_library_eligible(function: PoolFunction) -> bool:
    return not any(param.flip_erases_input for param in function.default_params)


def _with_default(name: str, value: object) -> Behaviour:
    return lambda original: lambda *args: original(*args, **{name: value})


def mutate(function: PoolFunction, rng: random.Random) -> Mutation:
    flipped = rng.choice(function.default_params)
    params = tuple(
        dataclasses.replace(param, default=param.flipped_default) if param is flipped else param
        for param in function.params
    )
    old, new = repr(flipped.default), repr(flipped.flipped_default)
    args = refs(required_names(function))
    return Mutation(
        view=ApiView(function.name, params),
        changelog=rng.choice(CHANGELOG_TEMPLATES).format(name=function.name, param=flipped.name, old=old, new=new),
        reference_call=Call(function.name, (*args, f"{flipped.name}={old}")),
        naive_call=Call(function.name, args),
        details={"param": flipped.name, "old_default": old, "new_default": new},
        behaviour=_with_default(flipped.name, flipped.flipped_default),
    )


DEFAULT_FLIP = MutationFamily(
    "default_flip", is_eligible, mutate, changes_behaviour=True, is_library_eligible=is_library_eligible
)
