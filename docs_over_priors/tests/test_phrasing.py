import ast
import random
import re
from collections import Counter
from dataclasses import replace

import pytest

from docs_over_priors.build.splits import split_functions, split_pairs
from docs_over_priors.catalog import FAMILIES
from docs_over_priors.catalog.hidden_tests import build_suites
from docs_over_priors.catalog.phrasing import (
    IMPORTS_CLAUSE,
    MAX_EXAMPLE_CHARS,
    TASK_PHRASINGS,
    WORKED_EXAMPLE,
    WorkedExample,
    prepare_phrasing,
    select_phrasing,
)
from docs_over_priors.catalog.plan import LIBRARY, Pick, assemble, build_plan, control_plan
from docs_over_priors.catalog.prompts import WORDINGS, build_prompt
from docs_over_priors.catalog.shim import ShimEntry, render_shim
from docs_over_priors.catalog.solutions import render_solution
from docs_over_priors.catalog.stages import STAGE_BY_FUNCTION
from docs_over_priors.harness.expectations import matches
from docs_over_priors.harness.sandbox import RAN, run_in_sandbox
from docs_over_priors.pool import POOL_BY_NAME

EXAMPLE_LINE = re.compile(r"^`solve\((.*)\)(\[0\])?` should (?:return|be) `(.*)`\.$", re.MULTILINE)


@pytest.fixture(scope="module", params=tuple(FAMILIES))
def example_plan(request):
    family = FAMILIES[request.param]
    functions = split_functions(family.name, "eval")
    for seed in range(512):
        if select_phrasing(seed) != WORKED_EXAMPLE:
            continue
        rng = random.Random(seed)
        plan = build_plan(family, rng.choice(functions), rng, rng.choice((1, 2, 3)), split_pairs("eval"))
        try:
            hidden = build_suites(plan, random.Random(f"tests-{seed}")).mutated
        except ValueError:
            continue
        style, example = prepare_phrasing(plan, seed, hidden)
        if style == WORKED_EXAMPLE:
            return plan, seed, hidden, example
    pytest.fail(f"No public example for {family.name}")


@pytest.mark.parametrize("style", TASK_PHRASINGS, ids=lambda style: style.name)
def test_each_style_renders_for_every_family_with_the_answer_contract(example_plan, style):
    plan, _, _, example = example_plan
    doc = "Library documentation"
    prompt = build_prompt(
        plan.solve_names, plan.task, doc, style, example=example if style == WORKED_EXAMPLE else None
    )
    user = prompt[1]["content"]
    request = user.split(f"\n\n{doc}\n\n", 1)[1]
    body, closing = request.rsplit("\n\n", 1)
    assert f"solve({', '.join(plan.solve_names)})" in body
    assert "`lib_api`" in body
    assert all(line in body for line in plan.task.splitlines())
    assert re.search(r"\b(?:one|single) ```python code block\b", closing)
    assert "`solve`" in closing
    assert request.count("```python") == 1
    assert bool(EXAMPLE_LINE.search(body)) == (style == WORKED_EXAMPLE)
    assert len(request) <= len(plan.task) + len(", ".join(plan.solve_names)) + 400 + len(IMPORTS_CLAUSE)


def test_worked_example_is_public_deterministic_and_matches_both_references(example_plan):
    plan, seed, hidden, example = example_plan
    style, repeated = prepare_phrasing(plan, seed, hidden)
    assert (style, repeated) == (WORKED_EXAMPLE, example)
    requests = []
    for shown in (plan, control_plan(plan)):
        doc = f"Library documentation for {shown.steps[0].mutation.view.signature()}"
        request = build_prompt(shown.solve_names, shown.task, doc, style, example=example)[1]["content"]
        requests.append(request.split(f"\n\n{doc}\n\n", 1)[1])
        line = EXAMPLE_LINE.search(request)
        assert line is not None
        assert len(line[0]) <= MAX_EXAMPLE_CHARS
        args = ast.literal_eval(f"({line[1]},)")
        assert repr(args) not in {repr(case.args) for case in hidden.cases}
        expected = ast.literal_eval(line[3])
        entry = [ShimEntry(step.function, step.mutation.view, step.mutation.shim_body) for step in shown.steps]
        shim = render_shim(entry, "2.0.0")
        result = run_in_sandbox(render_solution(shown, naive=False), shim, [list(args)])
        assert result.status == RAN, result
        (outcome,) = result.outcomes
        assert outcome.ok, outcome
        assert matches(outcome.value[0] if line[2] else outcome.value, expected)
    assert requests[0] == requests[1]


def test_seed_selection_is_repeatable_and_distributed():
    seeds = range(700)
    selection = [select_phrasing(seed) for seed in seeds]
    assert selection == [select_phrasing(seed) for seed in seeds]
    counts = Counter(style.name for style in selection)
    assert counts.keys() == {style.name for style in TASK_PHRASINGS}
    assert all(70 <= count <= 130 for count in counts.values()), counts
    assert len({style.closing for style in TASK_PHRASINGS}) == len(TASK_PHRASINGS)


def planned_example(domain, library_family, function, *, pipeline=False):
    library_stage = STAGE_BY_FUNCTION[function] if pipeline else None
    picks = [
        Pick(FAMILIES["rename"], POOL_BY_NAME[domain], STAGE_BY_FUNCTION.get(domain)),
        Pick(FAMILIES[library_family], POOL_BY_NAME[function], library_stage, LIBRARY),
    ]
    rng = random.Random(42)
    plan = assemble(picks, [pick.family.mutate(pick.function, rng) for pick in picks])
    hidden = build_suites(plan, random.Random(43)).mutated
    seed = next(seed for seed in range(100) if select_phrasing(seed) == WORKED_EXAMPLE)
    return plan, seed, hidden


@pytest.mark.parametrize(("library_family", "function"), [("return_shape", "pairwise"), ("index_base", "nth")])
def test_example_falls_back_for_different_results_or_an_invalid_control_input(library_family, function):
    pipeline = function == "pairwise"
    domain = "nsmallest" if pipeline else "comb"
    plan, seed, hidden = planned_example(domain, library_family, function, pipeline=pipeline)
    if function == "nth":
        # The new index is 1, which exhausts the original iterator over one element.
        library = replace(plan.library_step, function=replace(plan.library_step.function, case=lambda rng: ([3], 0)))
        plan = replace(plan, steps=(*plan.domain_steps, library))
    assert prepare_phrasing(plan, seed, hidden) == (select_phrasing(seed, allow_example=False), None)


def test_parallel_worked_example_can_show_the_first_value_when_the_second_changes():
    plan, seed, hidden = planned_example("comb", "return_shape", "pairwise")
    style, example = prepare_phrasing(plan, seed, hidden)
    assert style == WORKED_EXAMPLE
    assert example is not None and example.first_output
    request = build_prompt(plan.solve_names, plan.task, "Library documentation", style, example=example)[1]["content"]
    assert ")[0]` should be " in request


@pytest.mark.parametrize("wording", range(len(WORDINGS)))
def test_legacy_positional_wordings_still_render(wording):
    prompt = build_prompt(("items",), "Return the result.", "Library documentation", wording)
    assert prompt[1]["content"].endswith(WORDINGS[wording].closing)


@pytest.mark.parametrize("style", TASK_PHRASINGS, ids=lambda style: style.name)
def test_every_module_prompt_closes_by_asking_for_the_imports(style):
    example = WorkedExample((1,), 2) if style == WORKED_EXAMPLE else None
    user = build_prompt(("items",), "Return the result.", "Library documentation", style, example=example)[1][
        "content"
    ]
    closing = user.rsplit("\n\n", 1)[1]
    assert closing == style.closing
    assert "include `import lib_api`" in closing and "any other import" in closing
