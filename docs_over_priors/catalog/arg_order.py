"""Family `arg_order`: the required positional parameters are reordered."""

import random

from docs_over_priors.catalog.in_place import is_method
from docs_over_priors.catalog.mutation import ApiView, Call, Mutation, MutationFamily, refs, required_names
from docs_over_priors.pool import PoolFunction

CHANGELOG_TEMPLATES = (
    "The positional order of `{name}` changed: it is now `{name}({new})`, where it used to be `{name}({old})`. "
    "Parameter names are unchanged.",
    "Breaking change: the leading arguments of `{name}` were reordered from `({old})` to `({new})`. "
    "Update positional call sites.",
    "`{name}` now expects its arguments as `({new})`; the earlier order was `({old})`. Keyword names stay the same.",
)


def _fixed(function: PoolFunction) -> int:
    """How many leading parameters keep their place: a method's object stays first."""
    return 1 if is_method(function) else 0


def is_eligible(function: PoolFunction) -> bool:
    return function.order_sensitive and len(function.required_params) - _fixed(function) >= 2


def mutate(function: PoolFunction, rng: random.Random) -> Mutation:
    required = function.required_params
    fixed = _fixed(function)
    order = list(range(fixed, len(required)))
    while order == sorted(order):
        rng.shuffle(order)
    new_required = tuple(required[index] for index in (*range(fixed), *order))
    old_names = required_names(function)
    new_names = tuple(param.name for param in new_required)
    # A method's changelog spells its parameters as its signature does, without the object it is called on.
    old, new = ", ".join(old_names[fixed:]), ", ".join(new_names[fixed:])
    return Mutation(
        view=ApiView(function.name, (*new_required, *function.default_params)),
        changelog=rng.choice(CHANGELOG_TEMPLATES).format(name=function.name, old=old, new=new),
        reference_call=Call(function.name, refs(new_names)),
        naive_call=Call(function.name, refs(old_names)),
        details={"old_order": old, "new_order": new},
    )


ARG_ORDER = MutationFamily("arg_order", is_eligible, mutate)
