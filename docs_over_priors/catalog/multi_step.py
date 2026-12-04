"""Multi-step tasks: the documented computation plus one or two ordinary steps whose results depend on it.

The ordinary steps call the computation in a loop over a batch of requests, use its result in a small
computation, or both, so the documented change reaches the final value through code the task adds around it.
"""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from textwrap import indent

from docs_over_priors.catalog.hidden_tests import OUTSIDE, Sampler, Suites, build_suites, plan_sampler
from docs_over_priors.catalog.plan import Plan

HELPER = "solve_one"
BATCH = "requests"
LOOP_SIZES = (2, 3)
PROBE_DRAWS = 12
# (loop, computation) shapes; the first is drawn per item, the others are fallbacks in this order.
SHAPES = ((True, False), (False, True), (True, True))
FALLBACKS = ((True, True), (True, False))


def _numbers(value: object) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) >= 2
        and all(type(item) in (int, float) and math.isfinite(item) for item in value)
    )


def _parts(value: object) -> bool:
    return isinstance(value, (list, tuple)) and bool(value) and all(isinstance(part, (list, tuple)) for part in value)


def _texts(value: object) -> bool:
    return isinstance(value, (list, tuple)) and bool(value) and all(type(item) is str for item in value)


def _flags(value: object) -> bool:
    return isinstance(value, (list, tuple)) and len(value) >= 2 and all(type(item) is bool for item in value)


@dataclass(frozen=True)
class Computation:
    """A small computation over a value, written twice: as solution source (`code`, over `{value}`) and host-side
    (`compute`, over the plain value). `task` describes it, `{that}` naming the value."""

    name: str
    applies: Callable[[object], bool]
    compute: Callable[[object], object]
    code: str
    task: str


COMPUTATIONS = (
    Computation(
        "weighted_sum",
        _numbers,
        lambda value: sum((index + 1) * item for index, item in enumerate(value)),
        "sum((index + 1) * item for index, item in enumerate({value}))",
        "the position-weighted sum of {that}: each element multiplied by its 1-based position, all added up",
    ),
    Computation(
        "differences",
        _numbers,
        lambda value: [later - earlier for earlier, later in pairwise(value)],
        "[later - earlier for earlier, later in zip({value}, {value}[1:])]",
        "the list of differences between consecutive elements of {that}, each element minus the one before it",
    ),
    Computation(
        "flatten",
        _parts,
        lambda value: [item for part in value for item in part],
        "[item for part in {value} for item in part]",
        "one flat list that holds the elements of every part of {that}, part after part, in order",
    ),
    Computation(
        "join",
        _texts,
        " | ".join,
        '" | ".join({value})',
        'one string that joins the texts of {that} in order, with " | " between neighbours',
    ),
    Computation(
        "count_true",
        _flags,
        lambda value: sum(1 for flag in value if flag),
        "sum(1 for flag in {value} if flag)",
        "the number of elements of {that} that are True",
    ),
)


@dataclass(frozen=True)
class MultiStep:
    """The ordinary steps around a plan: `loop` over a batch of requests, then `computation` (or neither)."""

    loop: bool
    computation: Computation | None
    names: tuple[str, ...]

    @property
    def batch(self) -> str:
        return BATCH if BATCH not in self.names else f"{BATCH}_batch"

    @property
    def params(self) -> tuple[str, ...]:
        return (self.batch,) if self.loop else self.names

    def task(self, plan_task: str) -> str:
        if not self.loop:
            return f"{plan_task}\nDo not return that value itself: return {self.computation.task.format(that='it')}."
        single = len(self.names) == 1
        what = f"a list of values of `{self.names[0]}`" if single else f"a list of `({', '.join(self.names)})` tuples"
        ending = "that list" if self.computation is None else self.computation.task.format(that="that list")
        return (
            f"`{self.batch}` is {what}, one per request. For each request, in order, compute the value described "
            f"below from that request's arguments:\n{indent(plan_task, '    ')}\n"
            f"Collect these values in a list, one per request in the same order, and return {ending}."
        )

    def solution(self, single: str) -> str:
        """The solution around `single`, the source of the one-request solution named `HELPER`."""
        call = f"{HELPER}({', '.join(self.names)})"
        if self.loop:
            lines = [f"outputs = [{call} for {', '.join(self.names)} in {self.batch}]"]
            value = "outputs"
        else:
            lines = [f"output = {call}"]
            value = "output"
        final = value if self.computation is None else self.computation.code.format(value=value)
        body = "\n".join(f"    {line}" for line in [*lines, f"return {final}"])
        return f"{single}\n\ndef solve({', '.join(self.params)}):\n{body}\n"

    def describe(self) -> dict:
        return {"loop": self.loop, "computation": self.computation.name if self.computation else None}

    def finish(self, value: object) -> object:
        """The final value from the plan's value(s), or `OUTSIDE` when the computation does not apply to it."""
        if value is OUTSIDE or self.computation is None:
            return value
        return self.computation.compute(value) if self.computation.applies(value) else OUTSIDE


def multi_step_sampler(plan: Plan, step: MultiStep) -> Sampler:
    single = plan_sampler(plan)

    def sample(rng: random.Random) -> tuple[tuple, object, object] | None:
        draws = [single(rng) for _ in range(rng.choice(LOOP_SIZES) if step.loop else 1)]
        if any(drawn is None for drawn in draws):
            return None
        if step.loop:
            requests = [args[0] if len(step.names) == 1 else args for args, _, _ in draws]
            controls = [control for _, _, control in draws]
            control = OUTSIDE if any(value is OUTSIDE for value in controls) else controls
            args, expected = (requests,), [expected for _, expected, _ in draws]
        else:
            args, expected, control = draws[0]
        expected = step.finish(expected)
        if expected is OUTSIDE:
            return None
        return args, expected, step.finish(control)

    return sample


def plan_multi_step(plan: Plan, seed: int) -> tuple[MultiStep, Suites]:
    """The item's ordinary steps and the suites over its final values.

    Raises ValueError when no shape yields enough cases that separate the documented behaviour from the original.
    """
    rng = random.Random(f"multi-step-{seed}")
    probe, probe_rng = plan_sampler(plan), random.Random(f"multi-step-probe-{seed}")
    values = [drawn[1] for drawn in (probe(probe_rng) for _ in range(PROBE_DRAWS)) if drawn is not None]
    first = rng.choice(SHAPES)
    errors = []
    for loop, computes in (first, *(shape for shape in FALLBACKS if shape != first)):
        computation = None
        if computes:
            fitting = [
                candidate
                for candidate in COMPUTATIONS
                if values and (candidate.applies(values) if loop else all(map(candidate.applies, values)))
            ]
            if not fitting:
                continue
            computation = rng.choice(fitting)
        step = MultiStep(loop, computation, plan.solve_names)
        try:
            return step, build_suites(plan, random.Random(f"multi-step-tests-{seed}"), multi_step_sampler(plan, step))
        except ValueError as error:
            errors.append(str(error))
    raise ValueError(f"no multi-step shape fits this plan: {'; '.join(errors) or 'no computation applies'}")
