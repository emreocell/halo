"""Family `rename`: the function gets a new name and the old name is gone."""

import random

from docs_over_priors.catalog.mutation import ApiView, Call, Mutation, MutationFamily, refs, required_names
from docs_over_priors.pool import PoolFunction

CHANGELOG_TEMPLATES = (
    "`{old}` has been renamed to `{new}`. The old name was removed in this release and is no longer available.",
    "Renamed `{old}` to `{new}`. Calling `{old}` now raises AttributeError; behavior is otherwise unchanged.",
    "API cleanup: `{old}` is now called `{new}`. No alias is kept for the previous name.",
    "The function formerly known as `{old}` is exposed as `{new}`. Code that uses the old name must be updated.",
)


def is_eligible(function: PoolFunction) -> bool:
    return bool(function.aliases)


def mutate(function: PoolFunction, rng: random.Random) -> Mutation:
    new_name = rng.choice(function.aliases)
    args = refs(required_names(function))
    return Mutation(
        view=ApiView(new_name, function.params),
        changelog=rng.choice(CHANGELOG_TEMPLATES).format(old=function.name, new=new_name),
        reference_call=Call(new_name, args),
        naive_call=Call(function.name, args),
        details={"old_name": function.name, "new_name": new_name},
    )


RENAME = MutationFamily("rename", is_eligible, mutate)
