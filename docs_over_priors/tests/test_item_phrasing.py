import ast
import hashlib
import json
import random
import re
from collections import Counter

import pytest

from docs_over_priors.build.splits import FAMILY_ORDER, SPLIT_FAMILIES, attempt_seed, split_functions, split_pairs
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.catalog.phrasing import TASK_PHRASINGS, WORKED_EXAMPLE
from docs_over_priors.harness.expectations import suite_from_data

PHRASING_BY_NAME = {phrasing.name: phrasing for phrasing in TASK_PHRASINGS}
EXAMPLE_LINE = re.compile(r"^`solve\((.*)\)(?:\[0\])?` should (?:return|be) `.*`\.$", re.MULTILINE)
CODE_BLOCK_REQUEST = re.compile(r"\b(?:one|single) ```python code block\b")

# (split, family, attempt index, difficulty) -> digest of the fields the execution gates read. The digests
# were taken before task phrasings entered generation, so any drift here means a gate input changed.
GATE_DIGESTS = {
    ("train", "rename", 0, 2): "cce2774bfd17208a",
    ("train", "arg_order", 1, 3): "1ca8304fd09e2774",
    ("train", "default_flip", 2, 4): "2e5737b358dde21c",
    ("train", "return_shape", 3, 2): "bd1c37ac5ba7c405",
    ("train", "index_base", 4, 3): "f5dc807a23114968",
    ("train", "rename", 5, 4): "186c166d25e11c78",
    ("train", "arg_order", 6, 2): "6aacc0b69a2a115b",
    ("eval", "rename", 0, 2): "29ecd6b47d0bd484",
    ("eval", "arg_order", 1, 3): "7a49f794fdaed1d5",
    ("eval", "default_flip", 2, 4): "16e5acae4d6778dc",
    ("eval", "return_shape", 3, 2): "c94d673c4986904b",
    ("eval", "index_base", 4, 3): "80623cdfa1453c0d",
    ("eval", "semantic_tweak", 5, 4): "58a6cb81a71d38bb",
    ("eval", "new_required_arg", 6, 2): "3eb168082bfd1862",
}


def item_for(split, family, index, difficulty):
    seed = attempt_seed(split, 0, FAMILY_ORDER.index(family), index)
    function = random.Random(f"select-{seed}").choice(split_functions(family, split))
    return generate_item(FAMILIES[family], function, seed, difficulty, split_pairs(split))


def gate_digest(item):
    sides = [
        [side.shim_source, side.tests, side.reference_solution, side.naive_solution]
        for side in (item.mutated, item.control)
    ]
    return hashlib.sha256(json.dumps(sides, sort_keys=True, default=repr).encode()).hexdigest()[:16]


def request_of(parts):
    user = parts.prompt[1]["content"]
    return user.split(f"\n\n{parts.doc}\n\n", 1)[1]


@pytest.mark.parametrize(("split", "family", "index", "difficulty"), GATE_DIGESTS)
def test_gate_inputs_do_not_depend_on_the_task_phrasing(split, family, index, difficulty):
    item = item_for(split, family, index, difficulty)
    assert gate_digest(item) == GATE_DIGESTS[split, family, index, difficulty]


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
