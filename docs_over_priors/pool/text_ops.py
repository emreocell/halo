"""Pool functions built on textwrap, string and re."""

import random

from docs_over_priors.pool.samples import WORDS, mixed_text, sentence
from docs_over_priors.pool.spec import Param, PoolFunction

_PREFIXES = ("> ", "    ", "# ", "- ")
_TEMPLATES = (
    ("Dear $name, your order $order ships on $day.", ("name", "order", "day")),
    ("$user logged in from $city at $hour.", ("user", "city", "hour")),
    ("Package $item moves from $origin to $target.", ("item", "origin", "target")),
)
_REPLACEMENTS = ("#", "_", "-")
_SUB_PATTERNS = (r"\d+", r"[aeiou]", r"\s+", r"[A-Z]")
_SPLIT_PATTERNS = (r"\s+", r"\d+")
_FIND_PATTERNS = (r"\d+", r"[A-Z]\w*")


def _shorten_case(rng: random.Random) -> tuple[str, int]:
    return sentence(rng, 14, 22), rng.randint(30, 55)


def _indent_case(rng: random.Random) -> tuple[str, str]:
    lines = [sentence(rng, 2, 4) for _ in range(rng.randint(2, 4))]
    return "\n".join(lines), rng.choice(_PREFIXES)


def _template_case(rng: random.Random) -> tuple[str, dict[str, str]]:
    template, names = rng.choice(_TEMPLATES)
    return template, {name: rng.choice(WORDS) for name in names}


def _sub_case(rng: random.Random) -> tuple[str, str, str]:
    return rng.choice(_SUB_PATTERNS), rng.choice(_REPLACEMENTS), mixed_text(rng)


def _split_case(rng: random.Random) -> tuple[str, str]:
    return rng.choice(_SPLIT_PATTERNS), mixed_text(rng)


def _findall_case(rng: random.Random) -> tuple[str, str]:
    return rng.choice(_FIND_PATTERNS), mixed_text(rng)


TEXT_FUNCTIONS = (
    PoolFunction(
        name="shorten",
        library="textwrap",
        summary="Collapse whitespace and truncate text to fit a width, cutting at a word boundary.",
        returns="str",
        params=(
            Param("text", "text to shorten"),
            Param("width", "maximum length of the result, placeholder included"),
            Param(
                "placeholder",
                "marker appended when words were dropped",
                default=" [...]",
                flipped_default="...",
                default_behavior="A cut-off result ends with the marker ` [...]` (a space, then [...]).",
            ),
        ),
        task="Collapse whitespace in `text`, then shorten it so the result is at most `width` characters, cutting "
        "at a word boundary.",
        aliases=("truncate_words", "ellipsize"),
        source="""
import textwrap as _textwrap


def shorten(text, width, placeholder=" [...]"):
    return _textwrap.shorten(text, width, placeholder=placeholder)
""",
        case=_shorten_case,
    ),
    PoolFunction(
        name="wrap",
        library="textwrap",
        summary="Break text into lines of limited width, filling each line greedily with as many words as fit.",
        returns="list of str",
        params=(
            Param("text", "text to break up"),
            Param(
                "width",
                "maximum line length",
                default=70,
                flipped_default=30,
                default_behavior="Lines are at most 70 characters wide.",
            ),
        ),
        task="Split `text` into lines and return them as a list of strings.",
        aliases=("split_lines", "wrap_lines"),
        source="""
import textwrap as _textwrap


def wrap(text, width=70):
    return _textwrap.wrap(text, width)
""",
        case=lambda rng: (sentence(rng, 40, 55),),
    ),
    PoolFunction(
        name="indent",
        library="textwrap",
        summary="Add a prefix to the start of every non-blank line.",
        returns="str",
        params=(Param("text", "text, possibly with several lines"), Param("prefix", "string added to each line")),
        task="Add `prefix` at the start of every non-blank line of `text` and return the new text.",
        aliases=("prefix_lines", "indent_lines"),
        source="""
import textwrap as _textwrap


def indent(text, prefix):
    return _textwrap.indent(text, prefix)
""",
        case=_indent_case,
    ),
    PoolFunction(
        name="capwords",
        library="string",
        summary="Capitalize the first letter of each word of a string and lowercase the rest.",
        returns="str",
        params=(
            Param("text", "text to capitalize"),
            Param(
                "sep",
                "word separator, used to split and to join; None splits on runs of whitespace and joins with single "
                "spaces",
                default=None,
                flipped_default="-",
                default_behavior="Words are separated by runs of whitespace.",
            ),
        ),
        task="Capitalize the first letter of each word in `text` and lowercase the rest, joining the words with "
        "single spaces.",
        aliases=("title_words", "capitalize_each"),
        source="""
import string as _string


def capwords(text, sep=None):
    return _string.capwords(text, sep)
""",
        case=lambda rng: (sentence(rng, 3, 6),),
    ),
    PoolFunction(
        name="substitute",
        library="string",
        summary="Fill `$name` placeholders of a template from a mapping.",
        returns="str",
        params=(
            Param("template", "text containing $name placeholders"),
            Param("mapping", "dict from placeholder name to replacement text"),
        ),
        task="Replace each `$name` placeholder in `template` with the value of that key in `mapping`.",
        aliases=("fill_template", "expand_template"),
        source="""
import string as _string


def substitute(template, mapping):
    return _string.Template(template).substitute(mapping)
""",
        case=_template_case,
    ),
    PoolFunction(
        name="sub",
        library="re",
        summary="Replace matches of a regular expression.",
        returns="str",
        params=(
            Param("pattern", "regular expression"),
            Param("repl", "replacement text"),
            Param("string", "text to search"),
            Param(
                "count",
                "maximum number of replacements, or 0 for no limit",
                default=0,
                flipped_default=1,
                default_behavior="Every match is replaced.",
            ),
        ),
        task="Replace matches of the regular expression `pattern` in `string` with `repl`.",
        aliases=("replace_matches", "regex_replace"),
        source="""
import re as _re


def sub(pattern, repl, string, count=0):
    return _re.sub(pattern, repl, string, count)
""",
        case=_sub_case,
    ),
    PoolFunction(
        name="findall",
        library="re",
        summary="All non-overlapping matches of a regular expression.",
        returns="list of str, in order of appearance",
        params=(Param("pattern", "regular expression without groups"), Param("string", "text to search")),
        task="Return all non-overlapping matches of the regular expression `pattern` in `string` as a list of "
        "strings.",
        aliases=("all_matches", "find_matches"),
        source="""
import re as _re


def findall(pattern, string):
    return _re.findall(pattern, string)
""",
        case=_findall_case,
    ),
    PoolFunction(
        name="split",
        library="re",
        summary="Split a string at the matches of a regular expression.",
        returns="list of str",
        params=(
            Param("pattern", "regular expression marking the split points"),
            Param("string", "text to split"),
            Param(
                "maxsplit",
                "maximum number of splits, or 0 for no limit",
                default=0,
                flipped_default=1,
                default_behavior="The string is split at every match, without limit.",
            ),
        ),
        task="Split `string` at the matches of the regular expression `pattern` and return the pieces as a list.",
        aliases=("split_on", "regex_split"),
        source="""
import re as _re


def split(pattern, string, maxsplit=0):
    return _re.split(pattern, string, maxsplit)
""",
        case=_split_case,
    ),
)
