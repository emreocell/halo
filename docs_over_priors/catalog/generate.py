"""Assemble every field of one item from a (family, function, seed, difficulty) tuple."""

import random
from collections.abc import Collection
from dataclasses import dataclass

from docs_over_priors.catalog.difficulty import PROFILES
from docs_over_priors.catalog.doc_styles import resolve_doc_style
from docs_over_priors.catalog.documentation import NO_CHANGE_BULLET, DocEntry, render_doc, usage_example
from docs_over_priors.catalog.hidden_tests import CASES_PER_ITEM, build_suites
from docs_over_priors.catalog.mutation import MutationFamily, original_view
from docs_over_priors.catalog.phrasing import prepare_phrasing
from docs_over_priors.catalog.plan import Plan, PlannedStep, build_plan, control_plan
from docs_over_priors.catalog.prompts import WORDINGS, build_prompt
from docs_over_priors.catalog.shim import ShimEntry, render_shim
from docs_over_priors.catalog.solutions import render_solution
from docs_over_priors.harness.expectations import suite_to_data
from docs_over_priors.pool import POOL, PoolFunction


@dataclass(frozen=True)
class ItemParts:
    """The generated fields of one item. `tests` is a stored suite (see `harness.expectations`)."""

    doc: str
    prompt: list[dict[str, str]]
    shim_source: str
    tests: dict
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


def generate_item(
    family: MutationFamily,
    function: PoolFunction,
    seed: int,
    difficulty: int = 1,
    allowed: Collection[tuple[str, str]] | None = None,
) -> GeneratedItem:
    """Deterministic in its arguments: the same tuple always yields the same item and twin.

    `allowed` restricts the (family, function) pairs the item may mutate. The twin
    has the same task, inputs and layout over an unmutated API; its reference
    solution is the habitual one.
    """
    profile = PROFILES[difficulty]
    rng = random.Random(seed)
    version = f"{rng.randint(2, 6)}.{rng.randint(0, 9)}.0"
    plan = build_plan(family, function, rng, rng.choice(profile.steps), allowed)
    suites = build_suites(plan, random.Random(f"tests-{seed}"))
    layout_seed = f"layout-{seed}"
    layout = random.Random(layout_seed)
    band = layout.random() < profile.band
    # Task phrasing is seeded separately; this draw only keeps the layout stream (distractors, order) unchanged.
    layout.randrange(len(WORDINGS))
    distractors = pick_distractors(plan, layout.choice(profile.distractors), layout)
    examples = {other.name: usage_example(other, layout) if profile.examples else "" for other in distractors}
    meta = _meta(plan, family, function, difficulty, band, distractors, suites.differing)
    doc_style = resolve_doc_style(seed)
    meta["doc_style"] = doc_style
    phrasing, example = prepare_phrasing(plan, seed, suites.mutated)
    meta["task_phrasing"] = phrasing.name

    def render(shown: Plan, control: bool, tests) -> ItemParts:
        entries = [_step_entry(step) for step in shown.steps]
        entries += [DocEntry(other, original_view(other), example=examples[other.name]) for other in distractors]
        random.Random(layout_seed + "-order").shuffle(entries)
        changelogs = [NO_CHANGE_BULLET] if control else [step.mutation.changelog for step in plan.steps]
        doc = render_doc(entries, changelogs, version, band, random.Random(layout_seed + "-doc"), style=doc_style)
        prompt = build_prompt(plan.solve_names, plan.task, doc, phrasing, example=example)
        shim_entries = [ShimEntry(step.function, step.mutation.view, step.mutation.shim_body) for step in shown.steps]
        shim_entries += [ShimEntry(other, original_view(other)) for other in distractors]
        reference = render_solution(shown, naive=False)
        return ItemParts(
            doc=doc,
            prompt=prompt,
            shim_source=render_shim(shim_entries, version),
            tests=tests,
            reference_solution=reference,
            naive_solution=reference if control else render_solution(plan, naive=True),
            meta={**meta, "control": control, "doc_chars": len(doc), "prompt_chars": _chars(prompt)},
        )

    control_tests = suite_to_data(suites.control) if suites.control is not None else None
    return GeneratedItem(
        mutated=render(plan, False, suite_to_data(suites.mutated)),
        control=render(control_plan(plan), True, control_tests),
    )


def pick_distractors(plan: Plan, count: int, rng: random.Random) -> list[PoolFunction]:
    """Unchanged functions to document alongside the plan's, similar ones (same library or name token) first."""
    used = {step.function.name for step in plan.steps}
    libraries = {step.function.library for step in plan.steps}
    tokens = {token for step in plan.steps for token in step.function.name.split("_")}
    others = [candidate for candidate in POOL if candidate.name not in used]
    similar = [c for c in others if c.library in libraries or tokens & set(c.name.split("_"))]
    rest = [candidate for candidate in others if candidate not in similar]
    rng.shuffle(similar)
    rng.shuffle(rest)
    return [*similar, *rest][:count]


def _step_entry(step: PlannedStep) -> DocEntry:
    replaces = step.mutation.details.get("old_name", "") if step.family.name == "deprecate_replace" else ""
    return DocEntry(step.function, step.mutation.view, step.mutation, replaces)


def _chars(prompt: list[dict[str, str]]) -> int:
    return sum(len(message["content"]) for message in prompt)


def _meta(plan, family, function, difficulty, band, distractors, differing) -> dict:
    steps = [
        {"family": step.family.name, "function": step.function.name, "mode": step.mode, "details": step.mutation.details}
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
