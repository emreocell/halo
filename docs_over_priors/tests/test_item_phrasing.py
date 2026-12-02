import ast
import random
import re
from collections import Counter

import pytest

from docs_over_priors.build.splits import FAMILY_ORDER, SPLIT_FAMILIES, attempt_seed, split_functions, split_pairs
from docs_over_priors.catalog import FAMILIES, generate, generate_item
from docs_over_priors.catalog.phrasing import TASK_PHRASINGS, WORKED_EXAMPLE
from docs_over_priors.harness.expectations import suite_from_data

PHRASING_BY_NAME = {phrasing.name: phrasing for phrasing in TASK_PHRASINGS}
EXAMPLE_LINE = re.compile(r"^`solve\((.*)\)(?:\[0\])?` should (?:return|be) `.*`\.$", re.MULTILINE)
CODE_BLOCK_REQUEST = re.compile(r"\b(?:one|single) ```python code block\b")

GATE_CASES = (
    ("train", "rename", 2),
    ("train", "arg_order", 3),
    ("train", "default_flip", 4),
    ("train", "return_shape", 2),
    ("train", "index_base", 3),
    ("eval", "rename", 2),
    ("eval", "arg_order", 3),
    ("eval", "default_flip", 4),
    ("eval", "return_shape", 2),
    ("eval", "index_base", 3),
    ("eval", "semantic_tweak", 4),
    ("eval", "new_required_arg", 2),
    ("eval", "deprecate_replace", 3),
)


def item_for(split, family, index, difficulty):
    seed = attempt_seed(split, 0, FAMILY_ORDER.index(family), index)
    function = random.Random(f"select-{seed}").choice(split_functions(family, split))
    return generate_item(FAMILIES[family], function, seed, difficulty, split_pairs(split))


def first_item(split, family, difficulty):
    """The first attempt of the family's seed block that generates; which seeds do depends on the pool."""
    for index in range(32):
        try:
            return item_for(split, family, index, difficulty)
        except ValueError:
            continue
    pytest.fail(f"no {family} item generated for {split}")


def gate_inputs(item):
    return [
        [side.shim_source, side.tests, side.reference_solution, side.naive_solution]
        for side in (item.mutated, item.control)
    ]


def request_of(parts):
    user = parts.prompt[1]["content"]
    return user.split(f"\n\n{parts.doc}\n\n", 1)[1]


@pytest.mark.parametrize(("split", "family", "difficulty"), GATE_CASES)
def test_gate_inputs_do_not_depend_on_the_task_phrasing(monkeypatch, split, family, difficulty):
    item = first_item(split, family, difficulty)
    # An example-free phrasing, so only the prompt text can differ.
    current = item.mutated.meta["task_phrasing"]
    other = next(style for style in TASK_PHRASINGS if style != WORKED_EXAMPLE and style.name != current)
    monkeypatch.setattr(generate, "prepare_phrasing", lambda plan, seed, hidden: (other, None))
    forced = first_item(split, family, difficulty)
    assert forced.mutated.meta["task_phrasing"] == other.name
    assert forced.mutated.prompt != item.mutated.prompt
    assert gate_inputs(forced) == gate_inputs(item)


@pytest.fixture(scope="module")
def items():
    built = []
    for split in ("train", "eval"):
        for family in SPLIT_FAMILIES[split]:
            for index in range(14):
                try:
                    built.append((split, item_for(split, family, index, 2 + index % 3)))
                except ValueError:
                    continue
    return built


def test_twins_share_one_seeded_phrasing_and_example(items):
    for _, item in items:
        assert item.mutated.meta["task_phrasing"] == item.control.meta["task_phrasing"]
        assert request_of(item.mutated) == request_of(item.control)


def test_generation_is_repeatable_and_covers_every_phrasing(items):
    assert item_for("eval", "rename", 3, 2).mutated.prompt == item_for("eval", "rename", 3, 2).mutated.prompt
    seen = Counter(item.mutated.meta["task_phrasing"] for _, item in items)
    assert seen.keys() == PHRASING_BY_NAME.keys(), seen


def test_every_prompt_asks_for_one_python_block_defining_solve(items):
    for _, item in items:
        for parts in (item.mutated, item.control):
            phrasing = PHRASING_BY_NAME[parts.meta["task_phrasing"]]
            user = parts.prompt[1]["content"]
            assert user.endswith(phrasing.closing)
            assert CODE_BLOCK_REQUEST.search(phrasing.closing) and "`solve`" in phrasing.closing
            assert user.count("```python") == 1


def test_public_examples_never_repeat_a_hidden_case(items):
    shown = 0
    for _, item in items:
        if item.mutated.meta["task_phrasing"] != WORKED_EXAMPLE.name:
            continue
        line = EXAMPLE_LINE.search(request_of(item.mutated))
        assert line is not None
        args = ast.literal_eval(f"({line[1]},)")
        hidden = suite_from_data(item.mutated.tests)
        assert repr(args) not in {repr(case.args) for case in hidden.cases}
        shown += 1
    assert shown
