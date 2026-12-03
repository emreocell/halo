"""The re-check of kept real-change items against the natural slice and CodeUpdateArena (no network)."""

from docs_over_priors.realchange.overlap import arena_updates
from docs_over_priors.realchange.recheck import classify, shared_runs, split_rows
from docs_over_priors.tests.test_realchange_verification import candidate

SUMPROD = {
    "key": "math.sumprod",
    "module": "math",
    "paths": ["math.sumprod"],
    "text": "Added math.sumprod() computes a sum of products of two iterables, exactly rounded for floats.",
}
FORMAT = {
    "key": "fractions.Fraction.float_format",
    "module": "fractions",
    "paths": ["fractions.Fraction.__format__"],
    "text": "Objects of type Fraction now support float-style formatting with a precision.",
}


def make(api, module, quote, **changes):
    return candidate(api=api, module=module, quote=quote, signatures=(f"{api}(x)",), **changes)


def test_a_function_the_natural_slice_holds_is_a_hit():
    verdict = classify(make("math.sumprod", "math", "Add math.sumprod()."), {}, [SUMPROD])
    assert any("math.sumprod" in hit for hit in verdict.hits)


def test_a_sibling_whose_text_names_a_natural_function_of_its_module_is_a_hit():
    other = make("math.dist", "math", "Add math.dist() and see also sumprod() for products.")
    assert any("'sumprod'" in hit for hit in classify(other, {}, [SUMPROD]).hits)


def test_the_same_name_in_another_module_is_not_a_hit():
    other = make("itertools.pairwise", "itertools", "Add pairwise() beside sumprod() of another library.")
    assert classify(other, {}, [SUMPROD]) == classify(other, {}, [])
    assert classify(other, {}, [SUMPROD]).hits == ()


def test_a_class_that_holds_a_natural_method_is_only_a_near_hit():
    constructor = make("fractions.Fraction", "fractions", "Fraction accepts underscores in strings.")
    verdict = classify(constructor, {}, [FORMAT])
    assert verdict.hits == ()
    assert verdict.near == ("natural_slice: fractions.Fraction is the class of fractions.Fraction.float_format",)


def test_shared_word_runs_with_a_natural_quote_or_an_arena_update_are_hits():
    reworded = make(
        "fractions.Fraction.limit_denominator",
        "fractions",
        "Objects of type Fraction now support float-style formatting with a precision.",
    )
    assert any("word runs shared" in hit for hit in classify(reworded, {}, [FORMAT]).hits)
    arena = arena_updates([{"update": {"api_path": "math.nextafter", "description": SUMPROD["text"]}}])
    copied = make("math.cbrt", "math", SUMPROD["text"], new_behavior="")
    assert any(hit.startswith("code_update_arena") for hit in classify(copied, arena, []).hits)


def test_unrelated_text_has_no_runs_in_common():
    assert shared_runs("one two three", "one two three four five six seven") == 0.0
    assert shared_runs(SUMPROD["text"], SUMPROD["text"]) == 1.0


def test_split_rows_drops_every_item_of_an_overlapping_change():
    hit, clear = make("math.sumprod", "math", "Add math.sumprod()."), make("math.cbrt", "math", "Add cbrt of x.")
    verdicts = {c.id: classify(c, {}, [SUMPROD]) for c in (hit, clear)}
    rows = [{"id": "a", "meta": {"change": hit.id}}, {"id": "b", "meta": {"change": clear.id}}]
    rows.append({"id": "a2", "meta": {"change": hit.id}})
    kept, dropped = split_rows(rows, verdicts)
    assert [row["id"] for row in kept] == ["b"]
    assert [row["id"] for row in dropped] == ["a", "a2"]
