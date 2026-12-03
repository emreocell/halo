"""Turn a (family, function, seed) triple into a plan: the steps of one item and their solve-side names.

Every plan has two kinds of step. Domain steps carry the item's family: the task
describes what they must compute in domain terms, so a solution written from the
original API habit gets them wrong. One library step follows them: the task names
its lib_api function and keeps the library's defaults, and its family changes what
the function computes, so a solution that skips lib_api and rebuilds the original
behaviour from the standard library gets the item wrong as well. The library step
either consumes the domain result (a pipeline) or is a second, parallel output.
"""

import dataclasses
import random
from collections.abc import Callable, Collection
from dataclasses import dataclass

from docs_over_priors.catalog.families import FAMILIES
from docs_over_priors.catalog.in_place import IN_PLACE_TARGETS
from docs_over_priors.catalog.mutation import Call, Mutation, MutationFamily, fill, refs, required_names, unchanged
from docs_over_priors.catalog.stages import STAGE_BY_FUNCTION, Stage, choose_chain
from docs_over_priors.pool import POOL, POOL_BY_NAME, PoolFunction, pool_of

Allowed = Collection[tuple[str, str]] | None

DOMAIN = "domain"
LIBRARY = "library"
PIPELINE = "pipeline"
PARALLEL = "parallel"
MAIN_NAME = "main"
CHECK_NAME = "check"


@dataclass(frozen=True)
class PlannedStep:
    """One mutated function inside an item.

    `binding` maps each required parameter of the original function to the
    solve-side variable that holds it, and `target` names the variable receiving the
    step's value. `carried` is the parameter fed by the previous step, if any;
    `clause` is the step's task wording and `mode` is `domain` or `library`.
    `extra_args` and `alias` adjust the rendered call: an added keyword argument, a second documented name.
    """

    family: MutationFamily
    function: PoolFunction
    mutation: Mutation
    binding: dict[str, str]
    target: str
    carried: str | None
    clause: str
    mode: str
    extra_args: tuple[str, ...] = ()
    alias: str = ""

    def expected(self) -> Callable:
        """The behaviour the task asks of this step, host-side, as a function of the solve-side arguments."""
        original = self.function.load()
        if self.mode == LIBRARY:
            return self.mutation.behaviour(original) if self.mutation.behaviour else original
        return self.mutation.spec(original) if self.mutation.spec else original

    def call(self, naive: bool) -> Call:
        if self.mode == LIBRARY:
            call = Call(self.mutation.view.name, refs(required_names(self.function)))
        else:
            call = self.mutation.naive_call if naive else self.mutation.reference_call
        if not self.extra_args and not self.alias:
            return call
        return dataclasses.replace(call, name=self.alias or call.name, args=(*call.args, *self.extra_args))


@dataclass(frozen=True)
class Plan:
    """The steps of one item (the library step last) plus the parameters of `solve`.

    `solve_params` lists (step index, original parameter name) pairs. `layout` is
    `pipeline` (the library step consumes the domain result) or `parallel` (solve
    returns the tuple `(main, check)`).
    """

    steps: tuple[PlannedStep, ...]
    solve_params: tuple[tuple[int, str], ...]
    task: str
    layout: str

    @property
    def solve_names(self) -> tuple[str, ...]:
        return tuple(self.steps[index].binding[name] for index, name in self.solve_params)

    @property
    def domain_steps(self) -> tuple[PlannedStep, ...]:
        return self.steps[:-1]

    @property
    def library_step(self) -> PlannedStep:
        return self.steps[-1]


@dataclass(frozen=True)
class Pick:
    family: MutationFamily
    function: PoolFunction
    stage: Stage | None
    mode: str = DOMAIN


def is_allowed(family: MutationFamily, function: PoolFunction, allowed: Allowed) -> bool:
    return family.is_eligible(function) and (allowed is None or (family.name, function.name) in allowed)


def library_options(
    allowed: Allowed, taken: set[str], pool: tuple[PoolFunction, ...] = POOL
) -> list[tuple[MutationFamily, PoolFunction]]:
    """Every (family, function) pair of `pool` that may serve as a library step, outside the functions already used."""
    return [
        (family, function)
        for function in pool
        if function.name not in taken
        for family in FAMILIES.values()
        if family.changes_behaviour and family.is_library_eligible(function) and is_allowed(family, function, allowed)
    ]


def build_plan(
    family: MutationFamily,
    function: PoolFunction,
    rng: random.Random,
    count: int,
    allowed: Allowed,
    *,
    in_place: bool = False,
) -> Plan:
    """Choose the domain steps (a chain of up to `count` stages around `function`, or `function` alone), add a
    library step and mutate each.

    `allowed` limits which (family, function) pairs may be mutated, so a split keeps
    its pairs apart; None allows every eligible pair. `in_place` words the library
    step by what its standard-library function does instead of by its name.
    """
    pool = pool_of(function)
    usable = {
        candidate.name
        for candidate in pool
        if any(is_allowed(other, candidate, allowed) for other in FAMILIES.values())
    }
    chain = choose_chain(function, count, usable, rng)
    if chain is None:
        picks = [Pick(family, function, STAGE_BY_FUNCTION.get(function.name))]
    else:
        picks = []
        for stage in chain:
            chosen = POOL_BY_NAME[stage.function]
            options = [other for other in FAMILIES.values() if is_allowed(other, chosen, allowed)]
            picks.append(Pick(family if chosen is function else rng.choice(options), chosen, stage))
    picks.append(_library_pick(picks, allowed, rng, pool))
    mutations = [pick.family.mutate(pick.function, rng) for pick in picks]
    return assemble(picks, mutations, in_place=in_place)


def _library_pick(domain: list[Pick], allowed: Allowed, rng: random.Random, pool: tuple[PoolFunction, ...]) -> Pick:
    options = library_options(allowed, {pick.function.name for pick in domain}, pool)
    if not options:
        raise ValueError("no behaviour-changing (family, function) pair is available for the library step")
    last = domain[-1].stage
    if last is not None:
        following = [
            (family, function)
            for family, function in options
            if (stage := STAGE_BY_FUNCTION.get(function.name)) is not None and last.produces in stage.consumes
        ]
        if following:
            family, function = rng.choice(following)
            return Pick(family, function, STAGE_BY_FUNCTION[function.name], LIBRARY)
    family, function = rng.choice(options)
    return Pick(family, function, None, LIBRARY)


def assemble(picks: list[Pick], mutations: list[Mutation], *, in_place: bool = False) -> Plan:
    layout = PIPELINE if picks[-1].stage is not None else PARALLEL
    used: set[str] = set()
    solve_params: list[tuple[int, str]] = []
    steps: list[PlannedStep] = []
    previous = ""
    for index, (pick, mutation) in enumerate(zip(picks, mutations, strict=True)):
        # Domain steps after the first always form a chain; the library step joins it only in a pipeline.
        chained = index > 0 and (pick.mode == DOMAIN or layout == PIPELINE)
        carried = pick.stage.data_param if chained else None
        binding: dict[str, str] = {}
        for param in pick.function.required_params:
            if param.name == carried:
                binding[param.name] = previous
                continue
            name = param.name
            while name in used or name in (MAIN_NAME, CHECK_NAME):
                name += "_2"
            used.add(name)
            binding[param.name] = name
            solve_params.append((index, param.name))
        target = _target(index, len(picks), layout)
        step = PlannedStep(pick.family, pick.function, mutation, binding, target, carried, "", pick.mode)
        steps.append(dataclasses.replace(step, clause=_clause(step, pick.stage, layout, in_place)))
        previous = target
    return Plan(tuple(steps), tuple(solve_params), compose_task(steps, picks[0].stage, layout), layout)


def _target(index: int, total: int, layout: str) -> str:
    if layout == PARALLEL:
        return CHECK_NAME if index == total - 1 else (MAIN_NAME if index == total - 2 else f"step{index + 1}")
    return "result" if index == total - 1 else f"step{index + 1}"


def _clause(step: PlannedStep, stage: Stage | None, layout: str, in_place: bool) -> str:
    if step.mode == LIBRARY:
        return _in_place_library_clause(step, layout) if in_place else _library_clause(step, layout)
    if stage is None:
        return ""
    clause = fill(stage.clause, step.binding)
    return f"{clause} ({step.mutation.task_note})" if step.mutation.task_note else clause


def _argument_names(step: PlannedStep) -> list[str]:
    return [
        f"`{step.binding[param]}`" if step.binding[param] == param else f"`{step.binding[param]}` as its `{param}`"
        for param in required_names(step.function)
        if param != step.carried
    ]


def _library_clause(step: PlannedStep, layout: str) -> str:
    name = step.mutation.view.name
    defaults = "leaving every optional parameter at its documented default"
    if layout == PARALLEL:
        arguments = ", ".join(step.binding[param] for param in required_names(step.function))
        return f"the value `lib_api.{name}({arguments})` returns, {defaults}"
    extras = _argument_names(step)
    tail = f" together with {' and '.join(extras)}" if extras else ""
    return f"pass that to `lib_api.{name}`{tail} and keep what it returns, {defaults}"


def _in_place_library_clause(step: PlannedStep, layout: str) -> str:
    target = IN_PLACE_TARGETS[step.function.name]
    function = f"the `{target.module}` function that {target.role}, as updated in the notice above,"
    defaults = "leaving every optional parameter at its documented default"
    arguments = " and ".join(_argument_names(step))
    if layout == PARALLEL:
        return f"the value returned for {arguments} by {function} {defaults}"
    tail = f" together with {arguments}" if arguments else ""
    return f"pass that{tail} to {function} and keep what it returns, {defaults}"


def compose_task(steps: list[PlannedStep], first_stage: Stage | None, layout: str) -> str:
    domain, library = steps[:-1], steps[-1]
    if layout == PIPELINE:
        data = domain[0].binding[first_stage.data_param]
        clauses = "; then ".join(step.clause for step in steps)
        return f"Starting from `{data}`, {clauses}. Return the result of the last step."
    return (
        f"Return a tuple `({MAIN_NAME}, {CHECK_NAME})` of two values.\n"
        f"- `{MAIN_NAME}`: {_domain_task(domain, first_stage)}\n"
        f"- `{CHECK_NAME}`: {library.clause}."
    )


def _domain_task(domain: list[PlannedStep], first_stage: Stage | None) -> str:
    if len(domain) == 1:
        step = domain[0]
        note = step.mutation.task_note
        task = step.function.task_text()
        return f"{task} {note[0].upper()}{note[1:]}." if note else task
    data = domain[0].binding[first_stage.data_param]
    clauses = "; then ".join(step.clause for step in domain)
    return f"starting from `{data}`, {clauses}; `{MAIN_NAME}` is the result of the last of these steps."


def control_plan(plan: Plan) -> Plan:
    """The same task over the unmutated API: each domain step keeps its spec and task note, and its call gets
    the statements that meet what the mutation's new argument used to do; the library step keeps the original
    behaviour."""
    steps = []
    for step in plan.steps:
        plain = unchanged(step.function)
        call = Call(plain.reference_call.name, plain.reference_call.args, step.mutation.control_after)
        mutation = dataclasses.replace(
            plain, reference_call=call, spec=step.mutation.spec, task_note=step.mutation.task_note
        )
        steps.append(dataclasses.replace(step, mutation=mutation))
    return dataclasses.replace(plan, steps=tuple(steps))
