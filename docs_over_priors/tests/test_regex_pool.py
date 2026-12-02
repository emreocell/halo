import random

import pytest

from docs_over_priors.pool import POOL, POOL_BY_NAME
from docs_over_priors.pool.regex_ops import REGEX_FUNCTIONS

SEEDS = range(60)
REAL_RE_NAMES = {"sub", "subn", "split", "findall", "finditer", "match", "search", "fullmatch", "escape", "compile"}
MIN_SENSITIVITY = 0.3


def call(name: str, *args, **kwargs):
    return POOL_BY_NAME[name].load()(*args, **kwargs)


def test_functions_are_registered_in_the_pool_once():
    names = [function.name for function in REGEX_FUNCTIONS]
    assert len(names) == len(set(names))
    assert 15 <= len(names) <= 25
    assert all(POOL_BY_NAME[name] in POOL for name in names)
    assert {function.library for function in REGEX_FUNCTIONS} == {"re"}


@pytest.mark.parametrize("function", REGEX_FUNCTIONS, ids=lambda function: function.name)
def test_aliases_are_plenty_and_do_not_shadow_the_stdlib(function):
    assert len(function.aliases) >= 3
    assert not set(function.aliases) & REAL_RE_NAMES


@pytest.mark.parametrize("function", REGEX_FUNCTIONS, ids=lambda function: function.name)
def test_every_documented_field_is_filled(function):
    assert function.summary and function.returns and function.task
    assert all(param.description for param in function.params)
    assert function.name in function.source


@pytest.mark.parametrize("function", REGEX_FUNCTIONS, ids=lambda function: function.name)
def test_cases_vary(function):
    original = function.load()
    results = {repr(original(*function.case(random.Random(seed)))) for seed in SEEDS}
    assert len(results) >= (2 if function.returns.startswith("bool") else 5)


@pytest.mark.parametrize(
    ("function", "param"),
    [(function, param) for function in REGEX_FUNCTIONS for param in function.default_params],
    ids=lambda value: getattr(value, "name", None),
)
def test_a_flipped_default_changes_the_result_often_enough_to_be_caught(function, param):
    original = function.load()
    changed = 0
    for seed in SEEDS:
        args = function.case(random.Random(seed))
        changed += original(*args) != original(*args, **{param.name: param.flipped_default})
    assert changed / len(SEEDS) >= MIN_SENSITIVITY


def test_subn_counts_replacements_and_honours_the_limit():
    assert call("subn", r"\d+", "#", "a1 b22 c333") == ("a# b# c#", 3)
    assert call("subn", r"\d+", "#", "a1 b22 c333", count=2) == ("a# b# c333", 2)
    assert call("subn", r"\d", r"\g<0>\1", "a1") == (r"a\g<0>\1", 1)


def test_split_capturing_keeps_delimiters_and_empty_edge_pieces():
    assert call("split_capturing", r"([,;])", "a,b;c") == ["a", ",", "b", ";", "c"]
    assert call("split_capturing", r"([,;])", ";a,b") == ["", ";", "a", ",", "b"]
    assert call("split_capturing", r"([,;])", "a,b;c", maxsplit=1) == ["a", ",", "b;c"]


def test_findall_pairs_and_match_spans():
    assert call("findall_pairs", r"(\w+)=(\d+)", "x=1 y=22 z") == [("x", "1"), ("y", "22")]
    assert call("findall_pairs", r"(\w+)=(\d+)", "nothing") == []
    assert call("match_spans", r"\d+", "a1 b22") == [(1, 2), (4, 6)]


def test_group_extraction_rules():
    assert call("fullmatch_groups", r"(\d+)-(\d+)", "12-34") == ("12", "34")
    assert call("fullmatch_groups", r"(\d+)-(\d+)", "12-34!") is None
    assert call("search_groups", r"(\d+)(\.\d+)?", "total 12") == ("12", None)
    assert call("search_groups", r"(\d+)(\.\d+)?", "total 12") != call(
        "search_groups", r"(\d+)(\.\d+)?", "total 12", anchored=True
    )
    assert call("search_groups", r"(\d+)(\.\d+)?", "12.5 total", anchored=True) == ("12", ".5")
    named = r"(?P<year>\d{4})-(?P<month>\d{2})(?:-(?P<day>\d{2}))?"
    assert call("match_groupdict", named, "on 2021-03") == {"year": "2021", "month": "03", "day": None}
    assert call("match_groupdict", named, "never") == {}


def test_escape_escapes_exactly_the_documented_characters():
    special = "()[]{}?*+-|^$\\.&~# \t\n\r\v\f"
    assert call("escape", special) == "".join("\\" + char for char in special)
    assert call("escape", "a_b,c:d@e/f!g%h=i<j>k'l\"m;n`") == "a_b,c:d@e/f!g%h=i<j>k'l\"m;n`"
    assert call("escape", "a b-c", escape_spaces=False) == "a b\\-c"
    assert call("escape", "\\ ", escape_spaces=False) == "\\\\ "


def test_flag_dependent_functions():
    assert call("count_matches", r"^[a-z]+", "ab\nAb\ncd") == 1
    assert call("count_matches", r"^[a-z]+", "ab\nAb\ncd", multiline=True) == 2
    assert call("count_matches", r"^[a-z]+", "ab\nAb\ncd", ignore_case=True, multiline=True) == 3
    assert call("between_all", "[", "]", "x [a\nb] y [c]") == ["c"]
    assert call("between_all", "[", "]", "x [a\nb] y [c]", dotall=True) == ["a\nb", "c"]
    assert call("between_all", "BEGIN", "END", "BEGINxEND BEGINdangling") == ["x"]
    lines = "Apple\nbanana\n12\n"
    assert call("matching_lines", r"^[a-b]", lines) == ["banana"]
    assert call("matching_lines", r"^[a-b]", lines, ignore_case=True) == ["Apple", "banana"]
    assert call("matching_lines", r"^[a-b]", lines, invert=True) == ["Apple", "12", ""]
    assert call("matches_entirely", "[a-z]+", "Abc") is False
    assert call("matches_entirely", "[a-z]+", "Abc", ignore_case=True) is True
    assert call("matches_entirely", "[a-z]+", "abc1") is False


def test_lookaround_helpers_use_the_documented_boundaries():
    assert call("words_before", "amber: basin, cedar:x", ":") == ["amber", "cedar"]
    assert call("words_before", "a=>b a=c", "=>") == ["a"]
    assert call("numbers_after", "paid $15 for 3 then $7 or $", "$") == ["15", "7"]
    assert call("numbers_after", "id=12 id=x id=345 99", "id=") == ["12", "345"]


def test_tokenize_splits_names_numbers_and_symbols():
    assert call("tokenize", "x1 = 3+foo(42)") == ["x1", "=", "3", "+", "foo", "(", "42", ")"]
    assert call("tokenize", "12ab -_c", keep_whitespace=True) == ["12", "ab", " ", "-", "_c"]


def test_text_rewriting_functions():
    assert call("mask_matches", r"\d+", "a12 b3") == "a** b*"
    assert call("mask_matches", r"\d+", "a12 b3", mask_char="#") == "a## b#"
    assert call("reformat_dates", "due 2021-03-07, 2020-12-31.") == "due 07/03/2021, 31/12/2020."
    assert call("reformat_dates", "2021-03-07", sep=".") == "07.03.2021"
    assert call("squeeze_repeats", "aabccc  d") == "abc d"
    assert call("squeeze_repeats", "aabccc  d", min_run=3) == "aabc  d"
    assert call("camel_to_snake", "parseHTTPResponse2Fast") == "parse_httpresponse2_fast"
    assert call("camel_to_snake", "amberBasin", sep="-") == "amber-basin"
    assert call("sub_nth", r"\d+", "#", "a1 b2 c3", 2) == "a1 b# c3"
    assert call("sub_nth", r"\d+", "#", "a1 b2 c3", 4) == "a1 b2 c3"


def test_counting_and_extraction_functions():
    assert call("word_counts", "Ab ab, AB. cd9ef") == {"ab": 3, "cd": 1, "ef": 1}
    assert call("word_counts", "Ab ab, AB", lowercase=False) == {"Ab": 1, "ab": 1, "AB": 1}
    assert call("numbers_in", "t -4 and a-5, 7") == [-4, -5, 7]
    assert call("numbers_in", "t -4 and a-5, 7", allow_negative=False) == [4, 5, 7]
    assert call("index_of_match", r"[aeiou]", "bcad") == 2
    assert call("index_of_match", r"[aeiou]", "abcdeio", start=3) == 4
    assert call("index_of_match", r"[aeiou]", "bcd") == -1
