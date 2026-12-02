"""Family `return_shape`: a list-returning function now wraps or converts its result."""

import random
from collections.abc import Callable
from dataclasses import dataclass

from docs_over_priors.catalog.mutation import ApiView, Call, Mutation, MutationFamily, refs, required_names
from docs_over_priors.pool import PoolFunction

LIST_RETURNING = frozenset(
    {
        "accumulate",
        "batched",
        "combinations",
        "findall",
        "islice",
        "most_common",
        "nlargest",
        "nsmallest",
        "pairwise",
        "permutations",
        "positions",
        "product",
        "quantiles",
        "rotate",
        "run_lengths",
        "split",
        "unique_ordered",
        "wrap",
        "zip_longest",
    }
)


@dataclass(frozen=True)
class Shape:
    """One way to repackage a list result.

    `wrap_body` (shim source) and `wrap` (host-side) say the same thing twice, independently;
    `unwrap` is the solve-side statement that recovers the list.
    """

    key: str
    wrap_body: str
    wrap: Callable[[list], object]
    returns: str
    unwrap: str
    changelogs: tuple[str, ...]


SHAPES = (
    Shape(
        "tuple",
        "return tuple(result)",
        tuple,
        "a tuple holding the elements of the former list ({returns})",
        "<result> = list(<result>)",
        (
            "`{name}` now returns a tuple instead of a list.",
            "Return type change: `{name}` hands back a tuple; it used to return a list.",
        ),
    ),
    Shape(
        "dict",
        'return {"items": result, "count": len(result)}',
        lambda items: {"items": items, "count": len(items)},
        'a dict with the keys "items" (the former list: {returns}) and "count" (the number of items)',
        '<result> = <result>["items"]',
        (
            '`{name}` now returns a dict with the keys "items" and "count" instead of a bare list.',
            'Breaking change: the list produced by `{name}` is wrapped as `{{"items": [...], "count": n}}`.',
        ),
    ),
    Shape(
        "pair",
        "return (len(result), result)",
        lambda items: (len(items), items),
        "a tuple (count, items) where count is the number of items and items is the former list ({returns})",
        "<result> = <result>[1]",
        (
            "`{name}` now returns a `(count, items)` tuple rather than the list alone.",
            "The result of `{name}` is a pair: the number of items first, then the list of items.",
        ),
    ),
)


def is_eligible(function: PoolFunction) -> bool:
    return function.name in LIST_RETURNING


def mutate(function: PoolFunction, rng: random.Random) -> Mutation:
    shape = rng.choice(SHAPES)
    args = refs(required_names(function))
    return Mutation(
        view=ApiView(function.name, function.params),
        changelog=rng.choice(shape.changelogs).format(name=function.name),
        reference_call=Call(function.name, args, (shape.unwrap,)),
        naive_call=Call(function.name, args),
        details={"shape": shape.key},
        shim_body=f"result = _original_{function.name}({', '.join(param.name for param in function.params)})\n"
        f"{shape.wrap_body}",
        return_text=shape.returns.format(returns=function.returns),
        behaviour=lambda original: lambda *args: shape.wrap(original(*args)),
    )


RETURN_SHAPE = MutationFamily("return_shape", is_eligible, mutate, changes_behaviour=True)
