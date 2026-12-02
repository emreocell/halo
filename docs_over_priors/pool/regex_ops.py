"""Pool functions built on `re`: substitution, splitting, group extraction, flags and lookaround helpers."""

import random

from docs_over_priors.pool.samples import WORDS, iso_date, mixed_text
from docs_over_priors.pool.spec import Param, PoolFunction

_REPLACEMENTS = ("#", "<>", "_", "@@")
_MASKED_PATTERNS = (r"\d+", r"[aeiou]", r"[A-Z]\w*", r"\b\w{5}\b")
_FRAGMENTS = (
    "a.b", "(x)", "1+1", "[ok]", "$5", "50%", "C:\\dir", "a|b", "x*y", "wow!", "q?", "~tilde", "&and", "#tag",
    "e-mail", "{id}", "^caret", "name@host", "a/b", "plain",
)  # fmt: skip
_DELIMITERS = (("[", "]"), ("<<", ">>"), ("(", ")"), ("{", "}"), ("BEGIN", "END"))
_MARKERS = (":", "=", "::", "=>", "->", ";")
_NUMBER_PREFIXES = ("$", "#", "id=", "qty:", "no.")


def _word(rng: random.Random, capitalized: float = 0.0) -> str:
    word = rng.choice(WORDS)
    return word.capitalize() if rng.random() < capitalized else word


def _scatter(rng: random.Random, items: list[str], filler: tuple[int, int] = (2, 5)) -> str:
    """Plain words with `items` inserted at random positions, joined by spaces."""
    tokens = [_word(rng) for _ in range(rng.randint(*filler))]
    for item in items:
        tokens.insert(rng.randint(0, len(tokens)), item)
    return " ".join(tokens)


def _lines(rng: random.Random, low: int, high: int, capitalized: float) -> str:
    return "\n".join(
        " ".join(_word(rng, capitalized) for _ in range(rng.randint(1, 3))) for _ in range(rng.randint(low, high))
    )


def _subn_case(rng: random.Random) -> tuple[str, str, str]:
    return rng.choice((r"\d+", r"[aeiou]", r"[A-Z]\w*", r"\s+")), rng.choice(_REPLACEMENTS), mixed_text(rng)


def _split_capturing_case(rng: random.Random) -> tuple[str, str]:
    kind = rng.randrange(3)
    if kind == 0:
        return r"(\d+)", mixed_text(rng)
    if kind == 1:
        parts = [_word(rng) for _ in range(rng.randint(3, 5))]
        text = parts[0]
        for part in parts[1:]:
            text += rng.choice((",", ";", ", ", "; ")) + part
        return r"([,;])", rng.choice(("", ";")) + text
    numbers = [str(rng.randint(1, 99)) for _ in range(rng.randint(3, 5))]
    text = numbers[0]
    for number in numbers[1:]:
        text += rng.choice((" + ", " - ", "+", "-")) + number
    return r"(\s*[-+]\s*)", text


def _findall_pairs_case(rng: random.Random) -> tuple[str, str]:
    kind = rng.randrange(3)
    count = rng.choice((0, 1, 2, 2, 3, 3))
    if kind == 0:
        return r"(\w+)=(\d+)", _scatter(rng, [f"{_word(rng)}={rng.randint(1, 99)}" for _ in range(count)])
    if kind == 1:
        return r"(\d+)x(\d+)", _scatter(rng, [f"{rng.randint(1, 40)}x{rng.randint(1, 40)}" for _ in range(count)])
    return r"([a-z]+)@([a-z]+)", _scatter(rng, [f"{_word(rng)}@{_word(rng)}" for _ in range(count)])


def _match_spans_case(rng: random.Random) -> tuple[str, str]:
    return rng.choice((r"\d+", r"[A-Z]\w*", r"[aeiou]{2}", r"\b\w{5}\b")), mixed_text(rng)


def _fullmatch_case(rng: random.Random) -> tuple[str, str]:
    kind = rng.randrange(3)
    if kind == 0:
        pattern, text = r"(\d{4})-(\d{2})-(\d{2})", iso_date(rng)
    elif kind == 1:
        pattern, text = r"([a-z]+)@([a-z]+)\.com", f"{_word(rng)}@{_word(rng)}.com"
    else:
        pattern, text = r"([A-Za-z]+):(\d+)", f"{_word(rng, 0.3)}:{rng.randint(1, 9999)}"
    roll = rng.random()
    if roll < 0.15:
        text = " " + text
    elif roll < 0.3:
        text += "!"
    elif roll < 0.4:
        text += " "
    return pattern, text


def _search_groups_case(rng: random.Random) -> tuple[str, str]:
    prefix = [_word(rng) for _ in range(rng.choice((0, 0, 0, 1, 1, 2)))]
    suffix = [_word(rng) for _ in range(rng.randint(0, 2))]
    if rng.random() < 0.5:
        pattern = r"(\d+)(\.\d+)?"
        item = str(rng.randint(1, 99)) + (f".{rng.randint(1, 9)}" if rng.random() < 0.5 else "")
    else:
        pattern = r"([A-Z][a-z]+)(\d+)?"
        item = _word(rng).capitalize() + (str(rng.randint(1, 99)) if rng.random() < 0.5 else "")
    if rng.random() < 0.1:
        item = _word(rng)
    return pattern, " ".join([*prefix, item, *suffix])


def _groupdict_case(rng: random.Random) -> tuple[str, str]:
    kind = rng.randrange(3)
    absent = rng.random() < 0.1
    if kind == 0:
        pattern = r"(?P<key>[a-z]+)=(?P<value>\d+)"
        item = _word(rng) + ("=" if absent else f"={rng.randint(1, 99)}")
    elif kind == 1:
        pattern = r"(?P<year>\d{4})-(?P<month>\d{2})(?:-(?P<day>\d{2}))?"
        item = iso_date(rng)[: rng.choice((7, 10))]
        if absent:
            item = item[:4]
    else:
        pattern = r"(?P<user>[a-z]+)@(?P<host>[a-z]+)"
        item = _word(rng) + ("" if absent else f"@{_word(rng)}")
    return pattern, _scatter(rng, [item], (0, 3))


def _escape_case(rng: random.Random) -> tuple[str]:
    return (" ".join(rng.choice(_FRAGMENTS) for _ in range(rng.randint(2, 4))),)


def _count_matches_case(rng: random.Random) -> tuple[str, str]:
    pattern = rng.choice((r"\b[a-z]+\b", r"^[a-z]+", r"\b[a-z]+$", r"^[a-f]\w*", r"^\w"))
    return pattern, _lines(rng, 2, 4, 0.5)


def _between_case(rng: random.Random) -> tuple[str, str, str]:
    opener, closer = rng.choice(_DELIMITERS)
    pieces = [_word(rng)]
    for _ in range(rng.randint(2, 4)):
        inner = _word(rng) + rng.choice(("\n", "\n", " ")) + _word(rng) if rng.random() < 0.6 else _word(rng)
        pieces.append(f"{opener}{inner}{closer}")
        pieces.append(_word(rng))
    if rng.random() < 0.15:
        pieces.append(f"{opener}{_word(rng)}")
    return opener, closer, " ".join(pieces)


def _matching_lines_case(rng: random.Random) -> tuple[str, str]:
    lines = _lines(rng, 3, 6, 0.5).split("\n")
    lines = [f"{line} {rng.randint(1, 99)}" if rng.random() < 0.3 else line for line in lines]
    return rng.choice((r"^[a-f]", r"^[m-z]", r"^[A-Z]", r"r", r"\d")), "\n".join(lines)


def _words_before_case(rng: random.Random) -> tuple[str, str]:
    marker = rng.choice(_MARKERS)
    tokens = [_word(rng) + (marker if rng.random() < 0.5 else "") for _ in range(rng.randint(4, 7))]
    text = tokens[0]
    for token in tokens[1:]:
        text += rng.choice((" ", " ", ", ")) + token
    return text, marker


def _numbers_after_case(rng: random.Random) -> tuple[str, str]:
    prefix = rng.choice(_NUMBER_PREFIXES)
    tokens = [
        prefix + str(rng.randint(1, 500)) if rng.random() < 0.5 else _word(rng) for _ in range(rng.randint(4, 7))
    ]
    tokens.insert(rng.randint(0, len(tokens)), prefix + str(rng.randint(1, 500)))
    tokens.insert(rng.randint(0, len(tokens)), str(rng.randint(1, 500)))
    return " ".join(tokens), prefix


def _tokenize_case(rng: random.Random) -> tuple[str]:
    pieces: list[str] = []
    for _ in range(rng.randint(4, 7)):
        pieces.append(rng.choice((_word(rng), _word(rng) + str(rng.randint(1, 9)), str(rng.randint(1, 99)))))
        pieces.append(rng.choice("+-*/=(),"))
    pieces.pop()
    text = pieces[0]
    for piece in pieces[1:]:
        text += rng.choice(("", " ", " ", "  ")) + piece
    return (text,)


def _mask_case(rng: random.Random) -> tuple[str, str]:
    return rng.choice(_MASKED_PATTERNS), mixed_text(rng)


def _reformat_dates_case(rng: random.Random) -> tuple[str]:
    return (_scatter(rng, [iso_date(rng) + rng.choice(("", "", ",", ".")) for _ in range(rng.randint(1, 3))]),)


def _word_counts_case(rng: random.Random) -> tuple[str]:
    vocabulary = [_word(rng) for _ in range(rng.randint(3, 4))]
    text = ""
    for _ in range(rng.randint(8, 12)):
        word = rng.choice(vocabulary)
        text += (word.capitalize() if rng.random() < 0.35 else word) + rng.choice((" ", " ", ", ", ". "))
    return (text.rstrip(),)


def _matches_entirely_case(rng: random.Random) -> tuple[str, str]:
    kind = rng.randrange(3)
    if kind == 0:
        pattern, text = r"[a-z]+", _word(rng)
    elif kind == 1:
        pattern, text = r"[a-z]+-[a-z]+", f"{_word(rng)}-{_word(rng)}"
    else:
        pattern, text = r"[a-z]{6}", _word(rng)
    roll = rng.random()
    if roll < 0.4:
        text = text.capitalize()
    elif roll < 0.5:
        text += "1"
    return pattern, text


def _index_of_match_case(rng: random.Random) -> tuple[str, str]:
    return rng.choice((r"[aeiou]", r"[A-Z]\w*", r"\d+", r"[a-m]\w")), mixed_text(rng)


def _squeeze_case(rng: random.Random) -> tuple[str]:
    text, previous = "", ""
    for _ in range(rng.randint(5, 8)):
        letter = rng.choice([char for char in "abcdefg " if char != previous])
        text += letter * rng.choice((1, 1, 2, 2, 3, 4))
        previous = letter
    return (text,)


def _camel_case(rng: random.Random) -> tuple[str]:
    parts = [_word(rng)]
    for _ in range(rng.randint(1, 3)):
        part = rng.choice((_word(rng).capitalize(), _word(rng).capitalize(), "HTTP", "Id"))
        parts.append(part + rng.choice(("", "", str(rng.randint(1, 9)))))
    return ("".join(parts),)


def _numbers_in_case(rng: random.Random) -> tuple[str]:
    text = ""
    for _ in range(rng.randint(3, 5)):
        sign = "-" if rng.random() < 0.5 else ""
        text += f"{_word(rng)}{rng.choice(('', ' '))}{sign}{rng.randint(1, 60)}{rng.choice((' ', ', '))}"
    return (text.rstrip(", "),)


def _sub_nth_case(rng: random.Random) -> tuple[str, str, str, int]:
    return (
        rng.choice((r"\d+", r"[aeiou]", r"[A-Z]\w*", r"\s+")),
        rng.choice(_REPLACEMENTS),
        mixed_text(rng),
        rng.choice((1, 2, 2, 3, 4)),
    )


REGEX_FUNCTIONS = (
    PoolFunction(
        name="subn",
        library="re",
        summary="Replace matches of a regular expression and report how many replacements were made.",
        returns="tuple (new text, number of replacements made)",
        params=(
            Param("pattern", "regular expression that never matches the empty string"),
            Param("repl", "replacement text, inserted literally (a backslash in it has no special meaning)"),
            Param("string", "text to search"),
            Param(
                "count",
                "maximum number of replacements, counted from the left, or 0 for no limit",
                default=0,
                flipped_default=1,
                default_behavior="Every match is replaced.",
            ),
        ),
        task="Replace the matches of the regular expression `pattern` in `string` with the literal text `repl` and "
        "return a tuple of the new text and the number of replacements made.",
        aliases=("replace_with_count", "count_replacements", "sub_counted"),
        source="""
import re as _re


def subn(pattern, repl, string, count=0):
    return _re.subn(pattern, lambda match: repl, string, count=count)
""",
        case=_subn_case,
    ),
    PoolFunction(
        name="split_capturing",
        library="re",
        summary="Split a string at the matches of a regular expression and keep what the capturing group matched.",
        returns="list of str alternating piece, captured text, piece, ..., ending with a piece; a match at the very "
        "start or end of the string produces an empty piece next to it",
        params=(
            Param("pattern", "regular expression with exactly one capturing group; it never matches the empty string"),
            Param("string", "text to split"),
            Param(
                "maxsplit",
                "maximum number of splits, counted from the left, or 0 for no limit; the text after the last split "
                "stays in one piece",
                default=0,
                flipped_default=1,
                default_behavior="The string is split at every match.",
            ),
        ),
        task="Split `string` at the matches of the regular expression `pattern`, which has one capturing group, and "
        "return the list of pieces with the text each match captured placed between the pieces it separates.",
        aliases=("split_keep_separators", "split_with_delimiters", "interleave_split"),
        source="""
import re as _re


def split_capturing(pattern, string, maxsplit=0):
    return _re.split(pattern, string, maxsplit=maxsplit)
""",
        case=_split_capturing_case,
    ),
    PoolFunction(
        name="findall_pairs",
        library="re",
        summary="The two capturing groups of every non-overlapping match of a regular expression.",
        returns="list of tuples (first group, second group) of str, in order of appearance; an empty list when "
        "nothing matches",
        params=(
            Param("pattern", "regular expression with exactly two capturing groups, both taking part in every match"),
            Param("string", "text to search"),
        ),
        task="Return a list with one tuple per non-overlapping match of the regular expression `pattern` in "
        "`string`, holding the texts of its first and second capturing group, in order of appearance.",
        aliases=("extract_pairs", "capture_pairs", "paired_matches"),
        source="""
import re as _re


def findall_pairs(pattern, string):
    return _re.findall(pattern, string)
""",
        case=_findall_pairs_case,
    ),
    PoolFunction(
        name="match_spans",
        library="re",
        summary="Start and end offsets of every non-overlapping match of a regular expression.",
        returns="list of tuples (start, end) with 0-based offsets and an exclusive end, in order of appearance; an "
        "empty list when nothing matches",
        params=(
            Param("pattern", "regular expression that never matches the empty string"),
            Param("string", "text to search"),
        ),
        task="Return the (start, end) offsets of every non-overlapping match of the regular expression `pattern` in "
        "`string` as a list of tuples, with 0-based offsets and an exclusive end.",
        aliases=("match_ranges", "hit_ranges", "locate_matches"),
        source="""
import re as _re


def match_spans(pattern, string):
    return [(match.start(), match.end()) for match in _re.finditer(pattern, string)]
""",
        case=_match_spans_case,
    ),
    PoolFunction(
        name="fullmatch_groups",
        library="re",
        summary="The capturing groups of a regular expression that must match the entire string.",
        returns="tuple of str, one per capturing group in order, or None when the pattern does not match the whole "
        "string (a match of only part of it does not count)",
        params=(
            Param("pattern", "regular expression with at least one capturing group, all taking part in a match"),
            Param("string", "text that has to match as a whole"),
        ),
        task="Return a tuple with the text of every capturing group of the regular expression `pattern` if it "
        "matches the whole of `string`, otherwise None.",
        aliases=("entire_match_groups", "whole_string_groups", "strict_match_groups"),
        source="""
import re as _re


def fullmatch_groups(pattern, string):
    found = _re.fullmatch(pattern, string)
    return None if found is None else found.groups()
""",
        case=_fullmatch_case,
    ),
    PoolFunction(
        name="search_groups",
        library="re",
        summary="The capturing groups of the leftmost match of a regular expression.",
        returns="tuple with one entry per capturing group in order, each a str or None when that group took no part "
        "in the match, or None when there is no match",
        params=(
            Param("pattern", "regular expression with at least one capturing group"),
            Param("string", "text to search"),
            Param(
                "anchored",
                "True accepts only a match that begins at index 0, False accepts the leftmost match anywhere",
                default=False,
                flipped_default=True,
                default_behavior="The leftmost match anywhere in the string counts, not only one at the start.",
            ),
        ),
        task="Return a tuple with the text of every capturing group of the leftmost match of the regular expression "
        "`pattern` in `string`, using None for a group that took no part in the match, or None when there is no "
        "match.",
        aliases=("first_match_groups", "capture_first", "extract_groups"),
        source="""
import re as _re


def search_groups(pattern, string, anchored=False):
    found = _re.match(pattern, string) if anchored else _re.search(pattern, string)
    return None if found is None else found.groups()
""",
        case=_search_groups_case,
    ),
    PoolFunction(
        name="match_groupdict",
        library="re",
        summary="The named groups of the leftmost match of a regular expression, as a dict.",
        returns="dict from group name to str, or to None for a named group that took no part in the match; an empty "
        "dict when there is no match",
        params=(
            Param("pattern", "regular expression whose capturing groups are all named, as in (?P<name>...)"),
            Param("string", "text to search"),
        ),
        task="Return a dict that maps each group name of the regular expression `pattern` to the text that group "
        "matched in the leftmost match in `string` (None for a group that took no part in the match), or an empty "
        "dict when there is no match.",
        aliases=("named_captures", "extract_fields", "capture_fields"),
        source="""
import re as _re


def match_groupdict(pattern, string):
    found = _re.search(pattern, string)
    return {} if found is None else found.groupdict()
""",
        case=_groupdict_case,
    ),
    PoolFunction(
        name="escape",
        library="re",
        summary="Make a text usable as a literal inside a regular expression.",
        returns="str; a backslash is put in front of each escaped character and every other character is kept as is",
        params=(
            Param(
                "text",
                "text to escape; the escaped characters are ( ) [ ] { } ? * + - | ^ $ \\ . & ~ # and the whitespace "
                "characters space, tab, newline, carriage return, vertical tab and form feed",
            ),
            Param(
                "escape_spaces",
                "False leaves space characters unescaped, True escapes them like the other listed characters",
                default=True,
                flipped_default=False,
                default_behavior="Space characters are escaped with a backslash like the other special characters.",
            ),
        ),
        task="Return `text` with a backslash put in front of each of the characters ( ) [ ] { } ? * + - | ^ $ \\ . "
        "& ~ # and of each whitespace character (space, tab, newline, carriage return, vertical tab, form feed); "
        "all other characters stay as they are.",
        aliases=("quote_literal", "escape_pattern", "literal_pattern"),
        source="""
import re as _re


def escape(text, escape_spaces=True):
    return "".join(char if char == " " and not escape_spaces else _re.escape(char) for char in text)
""",
        case=_escape_case,
    ),
    PoolFunction(
        name="count_matches",
        library="re",
        summary="Number of non-overlapping matches of a regular expression.",
        returns="int",
        params=(
            Param("pattern", "regular expression that never matches the empty string"),
            Param("string", "text to search, possibly with several lines separated by newline characters"),
            Param(
                "ignore_case",
                "True makes letters match regardless of case",
                default=False,
                flipped_default=True,
                default_behavior="Letters match only with the same case.",
            ),
            Param(
                "multiline",
                "True makes ^ and $ also match at the start and end of every line, False only at the start and end "
                "of the whole string",
                default=False,
                flipped_default=True,
                default_behavior="`^` and `$` match only at the start and the end of the whole string.",
            ),
        ),
        task="Count the non-overlapping matches of the regular expression `pattern` in `string`.",
        aliases=("tally_matches", "number_of_matches", "match_count"),
        source="""
import re as _re


def count_matches(pattern, string, ignore_case=False, multiline=False):
    flags = (_re.IGNORECASE if ignore_case else 0) | (_re.MULTILINE if multiline else 0)
    return len(_re.findall(pattern, string, flags))
""",
        case=_count_matches_case,
    ),
    PoolFunction(
        name="between_all",
        library="re",
        summary="The texts enclosed between an opening and a closing delimiter.",
        returns="list of str in order of appearance, without the delimiters; each match runs from an opener to the "
        "nearest closer after it, matches do not overlap, an opener without a closer is ignored, and the enclosed "
        "text may be empty",
        params=(
            Param("opener", "non-empty literal text that opens a section (not a regular expression)"),
            Param("closer", "non-empty literal text that closes a section (not a regular expression)"),
            Param("text", "text to scan"),
            Param(
                "dotall",
                "True lets the enclosed text contain newline characters; False requires opener, enclosed text and "
                "closer to lie on one line, so an opener whose closer is on a later line is skipped",
                default=False,
                flipped_default=True,
                default_behavior="The enclosed text may not contain a newline: an opener whose closer lies on a "
                "later line is skipped.",
            ),
        ),
        task="Return the list of texts enclosed between `opener` and `closer` in `text`, each from an opener to the "
        "nearest closer after it, without the delimiters, in order of appearance.",
        aliases=("extract_between", "enclosed_texts", "delimited_parts"),
        source="""
import re as _re


def between_all(opener, closer, text, dotall=False):
    pattern = _re.escape(opener) + "(.*?)" + _re.escape(closer)
    return _re.findall(pattern, text, _re.DOTALL if dotall else 0)
""",
        case=_between_case,
    ),
    PoolFunction(
        name="matching_lines",
        library="re",
        summary="Select the lines of a text in which a regular expression occurs, like a simple grep.",
        returns="list of str, the selected lines in their original order and without their newline characters",
        params=(
            Param("pattern", "regular expression; a line is selected when it occurs anywhere inside the line"),
            Param(
                "text",
                "text whose lines are separated by single newline characters (a trailing newline yields a "
                "final empty line)",
            ),
            Param(
                "ignore_case",
                "True makes letters match regardless of case",
                default=False,
                flipped_default=True,
                default_behavior="Letters match only with the same case.",
            ),
            Param(
                "invert",
                "True selects the lines in which the pattern does not occur",
                default=False,
                flipped_default=True,
                default_behavior="Lines in which the pattern occurs are selected.",
            ),
        ),
        task="Split `text` at newline characters and return the lines in which the regular expression `pattern` "
        "occurs, in their original order.",
        aliases=("grep_lines", "filter_lines", "select_lines"),
        source="""
import re as _re


def matching_lines(pattern, text, ignore_case=False, invert=False):
    compiled = _re.compile(pattern, _re.IGNORECASE if ignore_case else 0)
    return [line for line in text.split("\\n") if (compiled.search(line) is not None) != invert]
""",
        case=_matching_lines_case,
    ),
    PoolFunction(
        name="words_before",
        library="re",
        summary="The words that are immediately followed by a given marker (a lookahead).",
        returns="list of str in order of appearance, without the marker; a word is a maximal run of letters, digits "
        "and underscores",
        params=(
            Param("text", "ASCII text to scan"),
            Param(
                "marker", "non-empty literal text made only of characters that are not letters, digits or underscores"
            ),
        ),
        task="Return the words of `text` that are directly followed by the literal text `marker` (with nothing in "
        "between), in order of appearance and without the marker. A word is a maximal run of letters, digits and "
        "underscores.",
        aliases=("words_preceding", "words_ahead_of", "lead_words"),
        source="""
import re as _re


def words_before(text, marker):
    return _re.findall(r"\\w+(?=" + _re.escape(marker) + ")", text)
""",
        case=_words_before_case,
    ),
    PoolFunction(
        name="numbers_after",
        library="re",
        summary="The digit runs that directly follow a given prefix (a lookbehind).",
        returns="list of str in order of appearance; each is the maximal run of digits starting right after an "
        "occurrence of the prefix, without the prefix",
        params=(
            Param("text", "text to scan"),
            Param("prefix", "non-empty literal text that contains no digits"),
        ),
        task="Return the runs of digits in `text` that start directly after an occurrence of the literal text "
        "`prefix`, as strings in order of appearance and without the prefix. Digit runs that follow anything else "
        "are ignored.",
        aliases=("numbers_following", "values_after", "digits_after"),
        source="""
import re as _re


def numbers_after(text, prefix):
    return _re.findall("(?<=" + _re.escape(prefix) + r")\\d+", text)
""",
        case=_numbers_after_case,
    ),
    PoolFunction(
        name="tokenize",
        library="re",
        summary="Split an expression into integers, names and single symbols with a scanner regular expression.",
        returns="list of str in order of appearance; an integer is a maximal run of digits, a name is a letter or "
        "underscore followed by letters, digits and underscores, a whitespace run is one token, and every other "
        "character is a token of its own",
        params=(
            Param("text", "ASCII text to scan"),
            Param(
                "keep_whitespace",
                "True returns whitespace runs as tokens, False leaves them out",
                default=False,
                flipped_default=True,
                default_behavior="Whitespace is not part of the result.",
            ),
        ),
        task="Split `text` into tokens: a maximal run of digits, a name (a letter or underscore followed by letters, "
        "digits and underscores), or any other single character. Return the tokens in order as a list of strings.",
        aliases=("lex_expression", "scan_tokens", "split_tokens"),
        source="""
import re as _re


def tokenize(text, keep_whitespace=False):
    scanner = _re.compile(r"(?P<space>\\s+)|\\d+|[A-Za-z_]\\w*|.", _re.DOTALL)
    return [
        match.group()
        for match in scanner.finditer(text)
        if keep_whitespace or match.lastgroup != "space"
    ]
""",
        case=_tokenize_case,
    ),
    PoolFunction(
        name="mask_matches",
        library="re",
        summary="Overwrite every character of each match of a regular expression with a mask character.",
        returns="str of the same length as `string`; each matched character is replaced by the mask character and "
        "everything else is unchanged",
        params=(
            Param("pattern", "regular expression that never matches the empty string"),
            Param("string", "text to search"),
            Param(
                "mask_char",
                "the single character that replaces each matched character",
                default="*",
                flipped_default="#",
                default_behavior="Matched characters are replaced by `*`.",
            ),
        ),
        task="Return `string` with every character that belongs to a match of the regular expression `pattern` "
        "replaced by a mask character, so the result has the same length as `string`.",
        aliases=("redact_matches", "censor_matches", "blank_out_matches"),
        source="""
import re as _re


def mask_matches(pattern, string, mask_char="*"):
    return _re.sub(pattern, lambda match: mask_char * len(match.group()), string)
""",
        case=_mask_case,
    ),
    PoolFunction(
        name="reformat_dates",
        library="re",
        summary="Rewrite every ISO date YYYY-MM-DD inside a text as DD, MM and YYYY joined by a separator.",
        returns="str; each date is replaced by day, month and year in that order joined by the separator, all other "
        "text is unchanged",
        params=(
            Param(
                "text",
                "text in which every date is written as four digits, two digits and two digits separated by hyphens",
            ),
            Param(
                "sep",
                "text placed between day, month and year",
                default="/",
                flipped_default=".",
                default_behavior="Day, month and year are joined by `/`.",
            ),
        ),
        task="Rewrite every ISO date (YYYY-MM-DD) in `text` as DD, MM and YYYY, in that order, joined by a "
        "separator, and leave the rest of the text unchanged.",
        aliases=("convert_iso_dates", "rewrite_dates", "localize_dates"),
        source="""
import re as _re


def reformat_dates(text, sep="/"):
    return _re.sub(
        r"(\\d{4})-(\\d{2})-(\\d{2})", lambda match: sep.join((match.group(3), match.group(2), match.group(1))), text
    )
""",
        case=_reformat_dates_case,
    ),
    PoolFunction(
        name="word_counts",
        library="re",
        summary="How often each word occurs in a text.",
        returns="dict from word to its number of occurrences; a word is a maximal run of ASCII letters, so digits, "
        "apostrophes and punctuation separate words",
        params=(
            Param("text", "text to count words in"),
            Param(
                "lowercase",
                "True counts words that differ only in case as one word, stored in lower case; False counts them "
                "separately, as written",
                default=True,
                flipped_default=False,
                default_behavior="Words that differ only in case count as the same word, stored in lower case.",
            ),
        ),
        task="Return a dict that maps each word of `text` to the number of times it occurs. A word is a maximal run "
        "of ASCII letters.",
        aliases=("count_words", "word_frequencies", "tally_words"),
        source="""
import re as _re


def word_counts(text, lowercase=True):
    counts = {}
    for word in _re.findall(r"[A-Za-z]+", text):
        key = word.lower() if lowercase else word
        counts[key] = counts.get(key, 0) + 1
    return counts
""",
        case=_word_counts_case,
    ),
    PoolFunction(
        name="matches_entirely",
        library="re",
        summary="Whether a regular expression matches a whole string and not just a part of it.",
        returns="bool; True only when a match covers the string from its first to its last character",
        params=(
            Param("pattern", "regular expression"),
            Param("string", "text to test"),
            Param(
                "ignore_case",
                "True makes letters match regardless of case",
                default=False,
                flipped_default=True,
                default_behavior="Letters match only with the same case.",
            ),
        ),
        task="Return True if the regular expression `pattern` matches the whole of `string`, from its first to its "
        "last character, and False otherwise.",
        aliases=("is_whole_match", "matches_whole_string", "fits_pattern"),
        source="""
import re as _re


def matches_entirely(pattern, string, ignore_case=False):
    return _re.fullmatch(pattern, string, _re.IGNORECASE if ignore_case else 0) is not None
""",
        case=_matches_entirely_case,
    ),
    PoolFunction(
        name="index_of_match",
        library="re",
        summary="Offset of the first match of a regular expression that begins at or after a given offset.",
        returns="int; the 0-based offset at which that match begins, or -1 when there is none",
        params=(
            Param("pattern", "regular expression without anchors or lookbehind"),
            Param("string", "text to search"),
            Param(
                "start",
                "0-based offset from which the search begins; a match must begin at this offset or later",
                default=0,
                flipped_default=3,
                default_behavior="The search begins at offset 0, the first character.",
            ),
        ),
        task="Return the 0-based offset at which the first match of the regular expression `pattern` in `string` "
        "begins, or -1 when there is none.",
        aliases=("find_match_index", "first_match_index", "locate_first_match"),
        source="""
import re as _re


def index_of_match(pattern, string, start=0):
    found = _re.compile(pattern).search(string, start)
    return -1 if found is None else found.start()
""",
        case=_index_of_match_case,
    ),
    PoolFunction(
        name="squeeze_repeats",
        library="re",
        summary="Collapse runs of the same repeated character into a single character (a backreference).",
        returns="str; every run of at least `min_run` identical characters, newline excluded, is replaced by one "
        "copy of that character and shorter runs are kept",
        params=(
            Param("text", "text without newline characters"),
            Param(
                "min_run",
                "length, at least 2, from which a run of identical characters is collapsed",
                default=2,
                flipped_default=3,
                default_behavior="Every run of two or more identical characters is collapsed to one character.",
            ),
        ),
        task="Replace every run of identical consecutive characters in `text` by a single copy of that character "
        "and return the new text.",
        aliases=("collapse_repeats", "dedupe_runs", "merge_repeated_chars"),
        source="""
import re as _re


def squeeze_repeats(text, min_run=2):
    return _re.sub(r"(.)\\1{%d,}" % (min_run - 1), r"\\1", text)
""",
        case=_squeeze_case,
    ),
    PoolFunction(
        name="camel_to_snake",
        library="re",
        summary="Convert a camelCase identifier to a lower-case, separator-joined form.",
        returns="str; the separator is inserted at every position between a lowercase letter or digit and an "
        "immediately following uppercase letter, then the whole text is lowercased (consecutive uppercase letters "
        "get no separator between them)",
        params=(
            Param("text", "identifier made of ASCII letters and digits"),
            Param(
                "sep",
                "text inserted at each word boundary",
                default="_",
                flipped_default="-",
                default_behavior="Words are joined by an underscore.",
            ),
        ),
        task="Insert a separator between a lowercase letter or digit and an uppercase letter that directly follows "
        "it in `text`, then lowercase the whole text and return it.",
        aliases=("to_snake_case", "snake_from_camel", "underscore_camel"),
        source="""
import re as _re


def camel_to_snake(text, sep="_"):
    return _re.sub(r"(?<=[a-z0-9])(?=[A-Z])", lambda match: sep, text).lower()
""",
        case=_camel_case,
    ),
    PoolFunction(
        name="numbers_in",
        library="re",
        summary="The integers written in a text.",
        returns="list of int in order of appearance; an integer is a maximal run of digits, and with "
        "`allow_negative` a hyphen-minus directly in front of a run belongs to the number",
        params=(
            Param("text", "text to scan"),
            Param(
                "allow_negative",
                "True reads a hyphen directly before digits as a minus sign, False ignores every hyphen",
                default=True,
                flipped_default=False,
                default_behavior="A hyphen directly before a run of digits is a minus sign, so the number is "
                "negative.",
            ),
        ),
        task="Return the integers written in `text` as a list of ints, in order of appearance. An integer is a "
        "maximal run of digits.",
        aliases=("extract_integers", "integers_in", "find_integers"),
        source="""
import re as _re


def numbers_in(text, allow_negative=True):
    pattern = r"-?\\d+" if allow_negative else r"\\d+"
    return [int(found) for found in _re.findall(pattern, text)]
""",
        case=_numbers_in_case,
    ),
    PoolFunction(
        name="sub_nth",
        library="re",
        summary="Replace only one chosen match of a regular expression.",
        returns="str; the text with the n-th match replaced, unchanged when there are fewer than n matches",
        params=(
            Param("pattern", "regular expression that never matches the empty string"),
            Param("repl", "replacement text, inserted literally (a backslash in it has no special meaning)"),
            Param("string", "text to search"),
            Param("n", "which non-overlapping match to replace, counting from the left; the first match is 1"),
        ),
        task="Replace only the n-th non-overlapping match (the first match is number 1) of the regular expression "
        "`pattern` in `string` with the literal text `repl`; return `string` unchanged if there are fewer than `n` "
        "matches.",
        aliases=("replace_nth_match", "replace_occurrence", "swap_nth"),
        source="""
import re as _re


def sub_nth(pattern, repl, string, n):
    seen = 0

    def replace(match):
        nonlocal seen
        seen += 1
        return repl if seen == n else match.group()

    return _re.sub(pattern, replace, string)
""",
        case=_sub_nth_case,
    ),
)
