"""Family `index_base`: positions, months or ordinals are numbered from another base than the original."""

import dataclasses
import random
from collections.abc import Callable
from dataclasses import dataclass, field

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


@dataclass(frozen=True)
class IndexRule:
    """How one function's numbering moves.

    `inputs` maps a parameter to the offset the mutated API adds to the original
    value, and `result` is the offset added to the returned position (`list_result`
    when a list of positions comes back). Texts describe the new numbering.
    """

    inputs: dict[str, int] = field(default_factory=dict)
    result: int = 0
    list_result: bool = False
    param_text: dict[str, str] = field(default_factory=dict)
    return_text: str | None = None
    note: str = ""
    task_note: str = ""
    changelog: str = ""
    doc_summary: str | None = None


RULES = {
    "bisect_left": IndexRule(
        inputs={"lo": 1},
        result=1,
        param_text={"lo": "first position of the searched range (positions are numbered from 1)"},
        return_text="int; the insertion position, numbered from 1",
        note="Positions are numbered from 1: the first element of `a` sits at position 1.",
        task_note="indices count from zero",
        changelog="`bisect_left` now numbers positions from 1 instead of 0, for `lo` and for the returned position.",
    ),
    "bisect_right": IndexRule(
        result=1,
        return_text="int; the insertion position, numbered from 1",
        note="Positions are numbered from 1: the first element of `a` sits at position 1.",
        task_note="indices count from zero",
        changelog="`bisect_right` returns a 1-based position; it used to return a 0-based index.",
    ),
    "islice": IndexRule(
        inputs={"start": 1, "stop": 1},
        param_text={
            "start": "position of the first element to include (positions are numbered from 1)",
            "stop": "position at which selection ends, exclusive (positions are numbered from 1)",
        },
        note="Positions are numbered from 1: the first element of `iterable` sits at position 1.",
        task_note="indices count from zero",
        changelog="`islice` takes 1-based positions for `start` and `stop`; before, both were 0-based indices.",
    ),
    "fibonacci": IndexRule(
        inputs={"n": 1},
        param_text={"n": "which Fibonacci number to return, counting from 1 (fibonacci(1) is 0, fibonacci(2) is 1)"},
        note="The sequence is numbered from 1.",
        doc_summary="Return the n-th Fibonacci number.",
        changelog="`fibonacci` counts from 1: `fibonacci(1)` is the first number of the sequence, `0`.",
    ),
    "last_day_of_month": IndexRule(
        inputs={"month": -1},
        param_text={"month": "month number from 0 to 11 (0 is January)"},
        note="Months are numbered from 0.",
        task_note="months are numbered from 1 (January) to 12",
        changelog="`last_day_of_month` numbers months from 0 (January) to 11 (December) instead of 1 to 12.",
    ),
    "positions": IndexRule(
        result=1,
        list_result=True,
        return_text="list of positions, in increasing order, numbered from 1",
        note="Positions are numbered from 1: the first element of `items` sits at position 1.",
        changelog="`positions` reports 1-based positions; it used to report 0-based indices.",
    ),
    "nth": IndexRule(
        inputs={"n": 1},
        param_text={"n": "position of the wanted element (positions are numbered from 1)"},
        note="Positions are numbered from 1: the first element of `iterable` sits at position 1.",
        changelog="`nth` is 1-based: `n=1` selects the first element. It used to be 0-based.",
    ),
    "argmax": IndexRule(
        result=1,
        return_text="int; the position of the largest element, numbered from 1 (the first one when several tie)",
        note="Positions are numbered from 1.",
        changelog="`argmax` returns a 1-based position instead of a 0-based index.",
    ),
    "get_indexer": IndexRule(
        result=1,
        list_result=True,
        return_text="list of ints, one per label of `target`: its position numbered from 1, or 0 for a missing label",
        note="Positions are numbered from 1: the first label of the index sits at position 1, and 0 marks a label "
        "the index does not hold.",
        task_note="positions count from zero and -1 marks a missing label",
        changelog="`get_indexer` reports 1-based positions, with 0 for a missing label; it used to report 0-based "
        "positions, with -1 for a missing label.",
    ),
    "get_loc": IndexRule(
        result=1,
        return_text="int; the position of `key`, numbered from 1",
        note="Positions are numbered from 1: the first label of the index sits at position 1.",
        task_note="positions count from zero",
        changelog="`get_loc` returns a 1-based position instead of a 0-based one.",
    ),
    "get": IndexRule(
        inputs={"i": 1},
        param_text={"i": "the position to read, numbered from 1 (1 is the first character)"},
        note="Positions are numbered from 1: the first character of a text sits at position 1.",
        task_note="positions count from zero",
        changelog="`get` takes a 1-based position: `i=1` reads the first character. It used to be 0-based.",
    ),
}


def is_eligible(function: PoolFunction) -> bool:
    return function.name in RULES


def _shifted(text: str, offset: int) -> str:
    return f"{text} + {offset}" if offset > 0 else f"{text} - {-offset}"


def _renumbered(rule: IndexRule, names: tuple[str, ...]) -> Behaviour:
    """The documented numbering, host-side: shift the inputs back, call the original, shift the result."""

    def behaviour(original: Callable) -> Callable:
        def mutated(*args):
            shifted = [
                arg - rule.inputs[name] if name in rule.inputs else arg for name, arg in zip(names, args, strict=True)
            ]
            result = original(*shifted)
            if rule.list_result:
                return [position + rule.result for position in result]
            # Rules with no result offset return elements or lists, which cannot be added to.
            return result + rule.result if rule.result else result

        return mutated

    return behaviour


def mutate(function: PoolFunction, rng: random.Random) -> Mutation:
    rule = RULES[function.name]
    params = tuple(
        dataclasses.replace(param, default=param.default + rule.inputs[param.name])
        if param.has_default and param.name in rule.inputs
        else param
        for param in function.params
    )
    original_args = ", ".join(
        _shifted(param.name, -rule.inputs[param.name]) if param.name in rule.inputs else param.name
        for param in function.params
    )
    call = f"_original_{function.name}({original_args})"
    if rule.list_result:
        body = f"return [{_shifted('position', rule.result)} for position in {call}]"
    elif rule.result:
        body = f"return {_shifted(call, rule.result)}"
    else:
        body = f"return {call}"
    args = tuple(
        _shifted(f"<{name}>", rule.inputs[name]) if name in rule.inputs else f"<{name}>"
        for name in required_names(function)
    )
    after: tuple[str, ...] = ()
    if rule.list_result:
        after = (f"<result> = [{_shifted('position', -rule.result)} for position in <result>]",)
    elif rule.result:
        after = (f"<result> = {_shifted('<result>', -rule.result)}",)
    return Mutation(
        view=ApiView(function.name, params),
        changelog=rule.changelog,
        reference_call=Call(function.name, args, after),
        naive_call=Call(function.name, refs(required_names(function))),
        details={"numbering": "shifted"},
        shim_body=body,
        doc_notes=(rule.note,),
        doc_summary=rule.doc_summary,
        return_text=rule.return_text,
        param_text=rule.param_text,
        task_note=rule.task_note,
        behaviour=_renumbered(rule, required_names(function)),
        input_shift={name: offset for name, offset in rule.inputs.items() if name in required_names(function)},
    )


INDEX_BASE = MutationFamily("index_base", is_eligible, mutate, changes_behaviour=True)
