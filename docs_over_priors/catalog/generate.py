"""Assemble every field of one item from a (family, function, seed, difficulty) tuple."""

import dataclasses
import random
from collections.abc import Callable, Collection
from dataclasses import dataclass

from docs_over_priors.catalog.difficulty import PROFILES
from docs_over_priors.catalog.distractor_changes import (
    DEFAULT_CHANGE,
    DEPRECATION,
    NEW_KEYWORD,
    DistractorChange,
    find_change,
    pick_distractor_changes,
)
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
from docs_over_priors.catalog.item_options import DEFAULT_OPTIONS, RELEASE_NOTES, ItemOptions
from docs_over_priors.catalog.multi_step import HELPER, plan_multi_step
from docs_over_priors.catalog.mutation import MutationFamily, original_view
from docs_over_priors.catalog.phrasing import prepare_phrasing, select_phrasing
from docs_over_priors.catalog.plan import Plan, PlannedStep, build_plan, control_plan
from docs_over_priors.catalog.prompts import build_in_place_prompt, build_prompt
from docs_over_priors.catalog.release_notes import distractor_change, documented_change, render_release_notes
from docs_over_priors.catalog.shim import UNPATCHED_SHIM, ShimEntry, render_in_place_shim, render_shim
from docs_over_priors.catalog.solutions import render_solution
from docs_over_priors.catalog.update_notice import Update, render_notice
from docs_over_priors.harness.expectations import DEFAULT_ENTRY_POINT, Suite, suite_to_data
from docs_over_priors.pool import PoolFunction, pool_of

LEGACY_WORDING_DRAW_BOUND = 3


@dataclass(frozen=True)
class ItemParts:
    """The generated fields of one item. `tests` is a stored suite (see `harness.expectations`).

    With distractor changes, `misapplied_solutions` pass a new argument at a non-default value to a call the task
    makes (each must fail) and `followed_solution` follows every change to such a call (it must pass).
    """

    doc: str
    prompt: list[dict[str, str]]
    shim_source: str
    tests: dict | None
    reference_solution: str
    naive_solution: str
    meta: dict
    misapplied_solutions: tuple[str, ...] = ()
    followed_solution: str = ""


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
    solve: Callable[[Plan, bool], str] | None = None,
) -> GeneratedItem:
    """`solve` renders a solution of a twin's plan (reference or naive), `render_solution` by default."""
    in_place = entry_point is not None
    solution_entry = DEFAULT_ENTRY_POINT if entry_point is None else entry_point
    if solve is None:

        def solve(shown: Plan, naive: bool) -> str:
            return render_solution(shown, naive=naive, entry_point=solution_entry, in_place=in_place)

    def assemble(shown: Plan, control: bool, suite: Suite | None) -> ItemParts:
        content = render(shown, control)
        if suite is not None and entry_point is not None:
            suite = dataclasses.replace(suite, entry_point=entry_point)
        reference = solve(shown, False)
        naive = reference if control else solve(shown, True)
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


def _with_changes(entry: DocEntry, changes: tuple[DistractorChange, ...]) -> DocEntry:
    change = find_change(changes, entry.function)
    if change is None:
        return entry
    return dataclasses.replace(entry, view=change.doc_view(entry.view), notes=(change.note(entry.view.name),))


def _shim_with_changes(entry: ShimEntry, changes: tuple[DistractorChange, ...]) -> ShimEntry:
    change = find_change(changes, entry.function)
    return entry if change is None else change.shim_entry(entry)


def _adjusted(plan: Plan, change: DistractorChange, *, misapplied: bool) -> Plan:
    """The plan whose call of `change`'s function follows the change, or passes its new argument wrongly."""
    steps = []
    for step in plan.steps:
        if step.function.name == change.function.name and change.kind == NEW_KEYWORD:
            value = change.keyword.misapplied if misapplied else repr(change.keyword.param.default)
            step = dataclasses.replace(step, extra_args=(f"{change.keyword.param.name}={value}",))
        elif step.function.name == change.function.name and change.kind == DEPRECATION:
            step = dataclasses.replace(step, alias=change.alias)
        steps.append(step)
    return dataclasses.replace(plan, steps=tuple(steps))


def _change_solutions(
    plan: Plan, changes: tuple[DistractorChange, ...], solve: Callable[[Plan, bool], str]
) -> tuple[tuple[str, ...], str]:
    """The misapplied solutions (one per new argument of a called function) and the solution following every
    change to a called function, empty when no change touches one."""
    used = [change for change in changes if change.used]
    misapplied = tuple(
        solve(_adjusted(plan, change, misapplied=True), False) for change in used if change.kind == NEW_KEYWORD
    )
    followed = plan
    for change in used:
        followed = _adjusted(followed, change, misapplied=False)
    return misapplied, solve(followed, False) if used else ""


def _module_item(
    plan: Plan,
    family: MutationFamily,
    function: PoolFunction,
    seed: int,
    difficulty: int,
    suites: Suites,
    version: str,
    options: ItemOptions = DEFAULT_OPTIONS,
) -> GeneratedItem:
    """A `lib_api` item. Each opt-in feature draws from its own seeded stream, so the plan and layout stay as they
    are without it, and so do the tests unless `multi_step` replaces them."""
    profile = PROFILES[difficulty]
    layout_seed = f"layout-{seed}"
    layout = random.Random(layout_seed)
    band = layout.random() < profile.band
    # Distractor selection depends on consuming this layout draw with the fixed bound.
    layout.randrange(LEGACY_WORDING_DRAW_BOUND)
    distractors = pick_distractors(plan, layout.choice(profile.distractors), layout)
    examples = {other.name: usage_example(other, layout) if profile.examples else "" for other in distractors}
    multi = None
    if options.multi_step:
        multi, suites = plan_multi_step(plan, seed)
    changes = pick_distractor_changes(
        plan, distractors, options.distractor_changes, version, random.Random(f"distractor-changes-{seed}")
    )
    for change in changes:
        if change.kind == DEFAULT_CHANGE and examples[change.function.name]:
            name, _, new = change.default
            example_rng = random.Random(f"distractor-example-{seed}")
            examples[change.function.name] = usage_example(change.function, example_rng, {name: new})
    # Real update docs list the real change beside the others, so distractor changes always come with a changelog;
    # release notes are one.
    band = band or bool(changes) or options.doc_style == RELEASE_NOTES
    meta = _meta(plan, family, function, difficulty, band, distractors, suites.differing)
    doc_style = resolve_doc_style(seed)
    meta["doc_style"] = doc_style
    if multi is None:
        phrasing, example = prepare_phrasing(plan, seed, suites.mutated)
    else:
        phrasing, example = select_phrasing(seed, allow_example=False), None
    meta["task_phrasing"] = phrasing.name
    if not options.is_default:
        meta["features"] = options.meta()
        meta["distractor_changes"] = [change.describe() for change in changes]
        meta["multi_step"] = multi.describe() if multi else None
        if options.doc_style == RELEASE_NOTES:
            meta["doc_style"], meta["entry_style"] = RELEASE_NOTES, doc_style
    task = plan.task if multi is None else multi.task(plan.task)
    params = plan.solve_names if multi is None else multi.params

    def render(shown: Plan, control: bool) -> _ItemContent:
        entries = [_with_changes(_step_entry(step), changes) for step in shown.steps]
        entries += [
            _with_changes(DocEntry(other, original_view(other), example=examples[other.name]), changes)
            for other in distractors
        ]
        random.Random(layout_seed + "-order").shuffle(entries)
        views = {step.function.name: step.mutation.view for step in shown.steps}
        views |= {other.name: original_view(other) for other in distractors}
        if options.doc_style == RELEASE_NOTES:
            notes_rng = random.Random(f"release-notes-{seed}")
            documented = {entry.function.name: entry.view for entry in entries}
            notes = (
                []
                if control
                else [documented_change(step, documented[step.function.name], notes_rng) for step in plan.steps]
            )
            notes += [distractor_change(change, views[change.function.name]) for change in changes]
            notes_rng.shuffle(notes)
            doc = render_release_notes(entries, notes, version, doc_style, notes_rng)
        else:
            changelogs = [step.mutation.changelog for step in plan.steps] if not control else []
            changelogs += [change.changelog(views[change.function.name].name) for change in changes]
            changelogs = changelogs or [NO_CHANGE_BULLET]
            doc = render_doc(entries, changelogs, version, band, random.Random(layout_seed + "-doc"), style=doc_style)
        prompt = build_prompt(params, task, doc, phrasing, example=example)
        shim_entries = [ShimEntry(step.function, step.mutation.view, step.mutation.shim_body) for step in shown.steps]
        shim_entries += [ShimEntry(other, original_view(other)) for other in distractors]
        shim_entries = [_shim_with_changes(entry, changes) for entry in shim_entries]
        return _ItemContent(doc, prompt, render_shim(shim_entries, version))

    def solve(shown: Plan, naive: bool) -> str:
        if multi is None:
            return render_solution(shown, naive=naive)
        return multi.solution(render_solution(shown, naive=naive, entry_point=HELPER))

    item = _build_items(plan, suites, meta, render, solve=solve)
    if not changes:
        return item
    misapplied, followed = _change_solutions(plan, changes, solve)
    mutated = dataclasses.replace(item.mutated, misapplied_solutions=misapplied, followed_solution=followed)
    return dataclasses.replace(item, mutated=mutated)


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
    options: ItemOptions = DEFAULT_OPTIONS,
) -> GeneratedItem:
    """Deterministic in its arguments: the same tuple always yields the same item and twin.

    `allowed` restricts the (family, function) pairs the item may mutate. The twin
    has the same task, inputs and layout over an unmutated API; its reference
    solution is the habitual one. `presentation` is `module` (the `lib_api` module)
    or `in_place` (the real standard library, patched; every step's function must
    have an in-place target, and the primary one raises ValueError otherwise). `options` turns on the opt-in
    features, which only the `module` presentation supports.
    """
    if presentation not in PRESENTATIONS:
        raise ValueError(f"unknown presentation {presentation!r}; expected one of {PRESENTATIONS}")
    in_place = presentation == IN_PLACE
    if in_place and not options.is_default:
        raise ValueError("distractor changes, release notes and multi-step tasks need the module presentation")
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
    return _module_item(plan, family, function, seed, difficulty, suites, version, options)
