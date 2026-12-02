"""Pool functions built on textwrap and string."""

import random

from docs_over_priors.pool.samples import WORDS, sentence
from docs_over_priors.pool.spec import Param, PoolFunction

_PREFIXES = ("> ", "    ", "# ", "- ")
_TEMPLATES = (
    ("Dear $name, your order $order ships on $day.", ("name", "order", "day")),
    ("$user logged in from $city at $hour.", ("user", "city", "hour")),
    ("Package $item moves from $origin to $target.", ("item", "origin", "target")),
)


def _shorten_case(rng: random.Random) -> tuple[str, int]:
    return sentence(rng, 14, 22), rng.randint(30, 55)


def _indent_case(rng: random.Random) -> tuple[str, str]:
    lines = [sentence(rng, 2, 4) for _ in range(rng.randint(2, 4))]
    return "\n".join(lines), rng.choice(_PREFIXES)


def _template_case(rng: random.Random) -> tuple[str, dict[str, str]]:
    template, names = rng.choice(_TEMPLATES)
    return template, {name: rng.choice(WORDS) for name in names}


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
        supports_list_mutations=True,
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
)
