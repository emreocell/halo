"""Family `deprecate_replace`: the function is removed and a differently shaped one takes over.

The replacement has a new name, renamed parameters, and every parameter after the
first is keyword-only. Held out of the training split entirely.
"""

import dataclasses
import random
import re

from docs_over_priors.catalog.mutation import ApiView, Call, Mutation, MutationFamily, refs, required_names
from docs_over_priors.pool import PoolFunction

PARAMETER_NAMES = {
    "iterable": "items",
    "items": "sequence",
    "values": "numbers",
    "n": "size",
    "k": "count",
    "r": "length",
    "a": "ordered",
    "x": "value",
    "start": "first",
    "stop": "end",
    "step": "stride",
    "text": "content",
    "width": "columns",
    "prefix": "lead",
    "pattern": "regex",
    "string": "subject",
    "data": "samples",
    "initial": "seed",
    "lo": "floor",
    "days": "offset",
    "end": "finish",
    "inclusive": "closed",
    "year": "calendar_year",
    "month": "month_number",
    "sep": "separator",
    "base": "radix",
    "fillvalue": "padding",
    "placeholder": "marker",
    "maxsplit": "splits",
    "count": "total",
    "first": "left",
    "second": "right",
    "iso_date": "day",
    "mapping": "values_by_name",
    "method": "strategy",
    "proportional": "through_origin",
    "repl": "replacement",
    "template": "format_string",
    "y": "other",
}

CHANGELOG_TEMPLATES = (
    "`{old}` was removed. Use `{new}({signature})` instead; every parameter after the first is keyword-only.",
    "Removed `{old}`. Its replacement is `{new}({signature})`, which takes everything after the first argument by "
    "keyword.",
    "`{old}` is gone; `{new}({signature})` replaces it with renamed, keyword-only options.",
)


def is_eligible(function: PoolFunction) -> bool:
    return len(function.params) >= 2 and bool(function.aliases)


def renamed(function: PoolFunction) -> dict[str, str]:
    """Old parameter name to new one; a name is kept when its synonym would collide inside the function."""
    mapping: dict[str, str] = {}
    taken = {param.name for param in function.params}
    for param in function.params:
        candidate = PARAMETER_NAMES.get(param.name, param.name)
        if candidate != param.name and candidate in taken:
            candidate = param.name
        taken.add(candidate)
        mapping[param.name] = candidate
    return mapping


def _published_names(text: str, names: dict[str, str]) -> str:
    return re.sub(r"`(\w+)`", lambda match: f"`{names.get(match[1], match[1])}`", text)


def mutate(function: PoolFunction, rng: random.Random) -> Mutation:
    new_name = rng.choice(function.aliases)
    mapping = renamed(function)
    params = tuple(
        dataclasses.replace(param, name=mapping[param.name], kw_only=index > 0)
        for index, param in enumerate(function.params)
    )
    view = ApiView(new_name, params)
    first, *rest = function.required_params
    keyword_args = tuple(f"{mapping[param.name]}=<{param.name}>" for param in rest)
    returns = (
        "int; negative when the second date is before the first"
        if function.name == "days_between"
        else function.returns
    )
    param_text = {param.name: _published_names(param.description, mapping) for param in params}
    if function.name == "linear_regression":
        param_text[mapping["y"]] = "list of dependent values, as many as there are independent values"
    original_args = ", ".join(f"{param.name}={mapping[param.name]}" for param in function.params)
    return Mutation(
        view=view,
        changelog=rng.choice(CHANGELOG_TEMPLATES).format(old=function.name, new=new_name, signature=view.signature()),
        reference_call=Call(new_name, (f"<{first.name}>", *keyword_args)),
        naive_call=Call(function.name, refs(required_names(function))),
        details={"old_name": function.name, "new_name": new_name},
        shim_body=f"return _original_{function.name}({original_args})",
        return_text=_published_names(returns, mapping),
        param_text=param_text,
        band_notes=(f"Replaces `{function.name}`, which was removed.",),
    )


DEPRECATE_REPLACE = MutationFamily("deprecate_replace", is_eligible, mutate, seen_in_training=False)
