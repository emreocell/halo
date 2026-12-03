"""Assemble every field of one item from a (family, function, seed, difficulty) tuple."""

import dataclasses
import random
from collections.abc import Callable, Collection
from dataclasses import dataclass

from docs_over_priors.catalog.difficulty import PROFILES
from docs_over_priors.catalog.doc_styles import resolve_doc_style
from docs_over_priors.catalog.documentation import NO_CHANGE_BULLET, DocEntry, render_doc, usage_example
from docs_over_priors.catalog.families import FAMILIES
from docs_over_priors.catalog.hidden_tests import CASES_PER_ITEM, Suites, build_suites
from docs_over_priors.catalog.in_place import (
    IN_PLACE,
    IN_PLACE_TARGETS,
    MODULE,
    PRESENTATIONS,
    documented_view,
    in_place_pairs,
    is_in_place_function,
    pick_scenario,
    real_view,
)
from docs_over_priors.catalog.mutation import MutationFamily, original_view
from docs_over_priors.catalog.phrasing import prepare_phrasing
from docs_over_priors.catalog.plan import Plan, PlannedStep, build_plan, control_plan
from docs_over_priors.catalog.prompts import build_in_place_prompt, build_prompt
from docs_over_priors.catalog.shim import UNPATCHED_SHIM, ShimEntry, render_in_place_shim, render_shim
from docs_over_priors.catalog.solutions import render_solution
from docs_over_priors.catalog.update_notice import Update, render_notice
from docs_over_priors.harness.expectations import DEFAULT_ENTRY_POINT, Suite, suite_to_data
from docs_over_priors.pool import PoolFunction, pool_of

LEGACY_WORDING_DRAW_BOUND = 3


@dataclass(frozen=True)
class ItemParts:
    """The generated fields of one item. `tests` is a stored suite (see `harness.expectations`)."""

    doc: str
    prompt: list[dict[str, str]]
    shim_source: str
    tests: dict | None
    reference_solution: str
    naive_solution: str
    meta: dict


@dataclass(frozen=True)
class GeneratedItem:
    """A mutated item and its control twin over the unmutated API.

    The twin's `tests` is None when an input of the mutated item lies outside the
    unmutated API's domain; its reference solution and shim still serve as the
    rebuild-the-original-behaviour check of the mutated item.
    """

    mutated: ItemParts
    control: ItemParts


@dataclass(frozen=True)
class _ItemContent:
    doc: str
    prompt: list[dict[str, str]]
    shim_source: str


def pick_distractors(plan: Plan, count: int, rng: random.Random) -> list[PoolFunction]:
    """Unchanged functions to document alongside the plan's, similar ones (same library or name token) first."""
    used = {step.function.name for step in plan.steps}
    libraries = {step.function.library for step in plan.steps}
    tokens = {token for step in plan.steps for token in step.function.name.split("_")}
    others = [candidate for candidate in pool_of(plan.steps[0].function) if candidate.name not in used]
    similar = [c for c in others if c.library in libraries or tokens & set(c.name.split("_"))]
    rest = [candidate for candidate in others if candidate not in similar]
    rng.shuffle(similar)
    rng.shuffle(rest)
    return [*similar, *rest][:count]


def _step_entry(step: PlannedStep) -> DocEntry:
    return DocEntry(step.function, step.mutation.view, step.mutation)


def _in_place_entry(step: PlannedStep) -> DocEntry:
    return dataclasses.replace(_step_entry(step), view=documented_view(step.function, step.mutation.view))


def _meta(plan, family, function, difficulty, band, distractors, differing) -> dict:
    steps = [
        {
            "family": step.family.name,
            "function": step.function.name,
            "mode": step.mode,
            "details": step.mutation.details,
        }
        for step in plan.steps
    ]
    primary = next(step for step in plan.domain_steps if step.function.name == function.name)
    return {
        "mutation": primary.mutation.details,
        "steps": steps,
        "layout": plan.layout,
        "difficulty": difficulty,
        "band": band,
        "family_seen": all(step.family.seen_in_training for step in plan.steps),
        "primary_family_seen": family.seen_in_training,
        "distractors": [other.name for other in distractors],
        "test_cases": CASES_PER_ITEM,
        "separating_cases": differing,
    }


def _build_items(
    plan: Plan,
    suites: Suites,
    meta: dict,
    render: Callable[[Plan, bool], _ItemContent],
    *,
    entry_point: str | None = None,
) -> GeneratedItem:
    in_place = entry_point is not None
    solution_entry = DEFAULT_ENTRY_POINT if entry_point is None else entry_point

    def assemble(shown: Plan, control: bool, suite: Suite | None) -> ItemParts:
        content = render(shown, control)
        if suite is not None and entry_point is not None:
            suite = dataclasses.replace(suite, entry_point=entry_point)
        reference = render_solution(shown, naive=False, entry_point=solution_entry, in_place=in_place)
        naive = (
            reference if control else render_solution(shown, naive=True, entry_point=solution_entry, in_place=in_place)
        )
        prompt_chars = sum(len(message["content"]) for message in content.prompt)
        return ItemParts(
            doc=content.doc,
            prompt=content.prompt,
            shim_source=content.shim_source,
            tests=suite_to_data(suite) if suite is not None else None,
            reference_solution=reference,
            naive_solution=naive,
            meta={**meta, "control": control, "doc_chars": len(content.doc), "prompt_chars": prompt_chars},
        )

    return GeneratedItem(
        mutated=assemble(plan, False, suites.mutated),
        control=assemble(control_plan(plan), True, suites.control),
    )


def _module_item(
    plan: Plan,
    family: MutationFamily,
    function: PoolFunction,
    seed: int,
    difficulty: int,
    suites: Suites,
    version: str,
) -> GeneratedItem:
    profile = PROFILES[difficulty]
    layout_seed = f"layout-{seed}"
    layout = random.Random(layout_seed)
    band = layout.random() < profile.band
    # Distractor selection depends on consuming this layout draw with the fixed bound.
    layout.randrange(LEGACY_WORDING_DRAW_BOUND)
    distractors = pick_distractors(plan, layout.choice(profile.distractors), layout)
    examples = {other.name: usage_example(other, layout) if profile.examples else "" for other in distractors}
    meta = _meta(plan, family, function, difficulty, band, distractors, suites.differing)
    doc_style = resolve_doc_style(seed)
    meta["doc_style"] = doc_style
    phrasing, example = prepare_phrasing(plan, seed, suites.mutated)
    meta["task_phrasing"] = phrasing.name

    def render(shown: Plan, control: bool) -> _ItemContent:
        entries = [_step_entry(step) for step in shown.steps]
        entries += [DocEntry(other, original_view(other), example=examples[other.name]) for other in distractors]
        random.Random(layout_seed + "-order").shuffle(entries)
        changelogs = [NO_CHANGE_BULLET] if control else [step.mutation.changelog for step in plan.steps]
        doc = render_doc(entries, changelogs, version, band, random.Random(layout_seed + "-doc"), style=doc_style)
        prompt = build_prompt(plan.solve_names, plan.task, doc, phrasing, example=example)
        shim_entries = [ShimEntry(step.function, step.mutation.view, step.mutation.shim_body) for step in shown.steps]
        shim_entries += [ShimEntry(other, original_view(other)) for other in distractors]
        return _ItemContent(doc, prompt, render_shim(shim_entries, version))

    return _build_items(plan, suites, meta, render)


def _in_place_item(
    plan: Plan, family: MutationFamily, function: PoolFunction, seed: int, difficulty: int, suites: Suites
) -> GeneratedItem:
    """Both twins over the real standard library: the mutated one patches it, the control twin leaves it alone.

    The documentation is an update notice of the plan's functions only, the task
    names none of them, and the answer defines a descriptively named function.
    """
    scenario = pick_scenario(function, random.Random(f"scenario-{seed}"))
    modules = {IN_PLACE_TARGETS[step.function.name].module for step in plan.steps}
    clashes = modules & {scenario.entry_point, *plan.solve_names}
    if clashes:
        raise ValueError(f"solution names would shadow the imported modules {sorted(clashes)}")
    order = list(range(len(plan.steps)))
    random.Random(f"layout-{seed}-order").shuffle(order)
    doc_style = resolve_doc_style(seed)
    meta = {
        # Every section of an update notice states its change, the role the changelog band plays for `lib_api`.
        **_meta(plan, family, function, difficulty, True, [], suites.differing),
        "doc_style": doc_style,
        "presentation": IN_PLACE,
        # The in-place prompt has its own fixed format; the `lib_api` phrasings name `lib_api` and `solve`.
        "task_phrasing": IN_PLACE,
        "entry_point": scenario.entry_point,
    }

    def render(shown: Plan, control: bool) -> _ItemContent:
        steps = [shown.steps[index] for index in order]
        updates = [Update(_in_place_entry(step), "" if control else step.family.name) for step in steps]
        doc = render_notice(updates, doc_style, random.Random(f"notice-{seed}"))
        prompt = build_in_place_prompt(scenario.entry_point, plan.solve_names, scenario.text, plan.task, doc)
        shim_entries = [
            ShimEntry(step.function, real_view(step.function, step.mutation.view), step.mutation.shim_body)
            for step in shown.steps
        ]
        shim = UNPATCHED_SHIM if control else render_in_place_shim(shim_entries)
        return _ItemContent(doc, prompt, shim)

    return _build_items(plan, suites, meta, render, entry_point=scenario.entry_point)


def generate_item(
    family: MutationFamily,
    function: PoolFunction,
    seed: int,
    difficulty: int = 1,
    allowed: Collection[tuple[str, str]] | None = None,
    presentation: str = MODULE,
) -> GeneratedItem:
    """Deterministic in its arguments: the same tuple always yields the same item and twin.

    `allowed` restricts the (family, function) pairs the item may mutate. The twin
    has the same task, inputs and layout over an unmutated API; its reference
    solution is the habitual one. `presentation` is `module` (the `lib_api` module)
    or `in_place` (the real standard library, patched; every step's function must
    have an in-place target, and the primary one raises ValueError otherwise).
    """
    if presentation not in PRESENTATIONS:
        raise ValueError(f"unknown presentation {presentation!r}; expected one of {PRESENTATIONS}")
    in_place = presentation == IN_PLACE
    if in_place:
        if not is_in_place_function(function):
            raise ValueError(f"{function.name} has no real standard-library callable to update in place")
        allowed = in_place_pairs(allowed, FAMILIES)
    profile = PROFILES[difficulty]
    rng = random.Random(seed)
    version = f"{rng.randint(2, 6)}.{rng.randint(0, 9)}.0"
    plan = build_plan(family, function, rng, rng.choice(profile.steps), allowed, in_place=in_place)
    suites = build_suites(plan, random.Random(f"tests-{seed}"))
    if in_place:
        return _in_place_item(plan, family, function, seed, difficulty, suites)
    return _module_item(plan, family, function, seed, difficulty, suites, version)
