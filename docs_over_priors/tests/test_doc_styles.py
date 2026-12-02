import random
from collections import Counter

import pytest

from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.catalog.doc_styles import STYLES, resolve_doc_style
from docs_over_priors.catalog.documentation import DocEntry, render_doc
from docs_over_priors.catalog.mutation import original_view
from docs_over_priors.pool import POOL, POOL_BY_NAME

STYLE_MARKERS = {
    "api_reference": "\n    Parameters:\n",
    "numpy": "\nParameters\n----------\n",
    "google": "\n    Args:\n",
    "sphinx": "\n.. function:: ",
    "release_notes": " The return value is ",
    "table": "\n| Parameter | Description |\n",
    "man_page": "\nSYNOPSIS\n",
    "faq": "\n**What does it return?** ",
}


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("family_name", FAMILIES)
def test_every_style_carries_the_contract_for_every_family(style, family_name):
    family = FAMILIES[family_name]
    distractor = POOL_BY_NAME["most_common"]
    function = next(function for function in POOL if function != distractor and family.is_eligible(function))
    mutation = family.mutate(function, random.Random(7))
    entries = [
        DocEntry(function, mutation.view, mutation),
        DocEntry(distractor, original_view(distractor), example="lib_api.most_common(['a']) -> [('a', 1)]"),
    ]

    doc = render_doc(entries, [mutation.changelog], "3.2.0", False, random.Random(7), style=style)

    assert doc.count(STYLE_MARKERS[style]) == len(entries)
    signatures = [f"lib_api.{entry.view.name}({entry.view.signature()})" for entry in entries]
    starts = [doc.index(signature) for signature in signatures]
    ends = [*starts[1:], len(doc)]
    for entry, start, end in zip(entries, starts, ends, strict=True):
        block = doc[start:end]
        returns = entry.mutation.return_text if entry.mutation else None
        overrides = entry.mutation.param_text if entry.mutation else {}
        assert (returns or entry.function.returns) in block
        for param in entry.view.params:
            assert param.name in block
            if param.has_default:
                assert f"{param.name}={param.default!r}" in block
            assert overrides.get(param.name, param.description) in block
    assert all(note in doc for note in mutation.doc_notes)
    assert entries[1].example in doc
    assert "equal counts keep the order in which they first appear" in doc
    assert mutation.changelog not in doc


def test_prose_release_notes_include_history_only_with_the_band():
    function = POOL_BY_NAME["linear_regression"]
    mutation = FAMILIES["default_flip"].mutate(function, random.Random(7))
    entry = DocEntry(function, mutation.view, mutation)
    doc = render_doc([entry], [mutation.changelog], "3.2.0", True, random.Random(7), style="release_notes")

    assert "Release notes for 3.2.0" in doc
    assert mutation.changelog in doc
    assert f"  * {mutation.changelog}" not in doc


def test_seeded_styles_are_spread_across_the_registry():
    first = [resolve_doc_style(seed) for seed in range(512)]
    assert first == [resolve_doc_style(seed) for seed in range(512)]
    counts = Counter(first)
    assert set(counts) == set(STYLES)
    assert min(counts.values()) >= len(first) / len(STYLES) / 2


@pytest.mark.parametrize("difficulty", (3, 4))
def test_generated_twins_share_the_selected_style_and_distractors(difficulty):
    family = FAMILIES["rename"]
    function = POOL_BY_NAME["batched"]
    seen = set()
    for seed in range(64):
        try:
            item = generate_item(family, function, seed, difficulty)
        except ValueError as error:
            if "case generators produced fewer than" not in str(error):
                raise
            continue
        assert item == generate_item(family, function, seed, difficulty)
        style = item.mutated.meta["doc_style"]
        seen.add(style)
        assert item.control.meta["doc_style"] == style == resolve_doc_style(seed)
        assert item.control.meta["distractors"] == item.mutated.meta["distractors"]
        count = len(item.mutated.meta["distractors"]) + len(item.mutated.meta["steps"])
        for twin in (item.mutated, item.control):
            assert twin.doc.count(STYLE_MARKERS[style]) == count
            assert twin.doc in twin.prompt[1]["content"]
            assert not twin.meta["band"]
            assert "CHANGES IN" not in twin.doc
            assert "## Changelog" not in twin.doc
            assert "Release notes for" not in twin.doc
        new_name = item.mutated.meta["mutation"]["new_name"]
        assert f"lib_api.{new_name}(" in item.mutated.doc
        assert f"lib_api.{function.name}(" in item.control.doc
    assert seen == set(STYLES)


@pytest.mark.parametrize(
    ("family", "function", "stale", "current"),
    (
        ("semantic_tweak", "batched", "last tuple may be shorter", "Only complete groups are returned"),
        ("semantic_tweak", "unique_ordered", "keeping the first occurrence", "its last occurrence is kept"),
        ("index_base", "fibonacci", "counting from 0", "The sequence is numbered from 1."),
    ),
)
def test_entry_summary_does_not_contradict_the_documented_rule(family, function, stale, current):
    base = POOL_BY_NAME[function]
    mutation = FAMILIES[family].mutate(base, random.Random(7))
    mutated = DocEntry(base, mutation.view, mutation)
    control = DocEntry(base, original_view(base))

    for style in STYLES:
        doc = render_doc([mutated], [], "3.2.0", False, random.Random(7), style=style)
        original = render_doc([control], [], "3.2.0", False, random.Random(7), style=style)
        assert current in doc and stale not in doc
        assert stale in original and current not in original
