"""Cut the pages into spans the helper reads: What's New sections, library entries with a version note, changelog bullets.

Every span keeps its page URL, the permalink of its first heading or definition and the plain text; the helper's quotes
must occur verbatim in that text.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from docs_over_priors.realchange.pages import (
    CHANGELOG,
    LIBRARY,
    MODULES,
    VERSIONS,
    WHATS_NEW,
    Page,
    anchor_url,
    plain_text,
)

SPAN_CHARS = 7000
CHANGELOG_BATCH_CHARS = 8000
CONTEXT_BLOCKS = 2
MODULE_NAMES = "|".join(sorted(MODULES - {"builtins"}))
MENTIONS_MODULE = re.compile(rf"library/(?:{MODULE_NAMES})\.html|^#+\s+(?:{MODULE_NAMES})\b", re.MULTILINE)
VERSION_NOTE = re.compile(
    rf"(?:Changed|Added|New|Deprecated|Removed) (?:in|since) version (?:{'|'.join(map(re.escape, VERSIONS))})\b"
)
CHANGELOG_HEADING = re.compile(r"^## ", re.MULTILINE)
CHANGELOG_SECTION = re.compile(r"^## Python (3\.\d+)\.0 (?:alpha|beta|release candidate|final)", re.MULTILINE)
CHANGELOG_TOPICS = ("Library", "Core and Builtins")
BEHAVIOUR_WORDS = re.compile(
    r"\b(?:add(?:ed|s)?|new|now|no longer|remov\w+|deprecat\w+|renam\w+|parameter|argument|keyword|default|support\w*)\b",
    re.IGNORECASE,
)
FIX_WORDS = re.compile(
    r"\b(?:fix\w*|rais\w+|return\w*|correct\w*|allow\w*|accept\w*|handl\w+|preserv\w+|round\w*|incorrect\w*|wrong\w*)\b",
    re.IGNORECASE,
)
FIX_NOISE = re.compile(
    r"\b(?:crash\w*|segfault\w*|leak\w*|deadlock\w*|refcount\w*|thread\w*|windows|macos|posix|doctest|typo\w*|"
    r"pickl\w*|memory|overflow|test\w*|docstring\w*|documentation)\b",
    re.IGNORECASE,
)
# Older changelog bullets name a module in backticks without a link, so a dotted name or a quoted module counts too.
BUILTIN_NAMES = (
    "bool|bytearray|bytes|complex|dict|float|frozenset|int|list|range|set|slice|str|tuple|"
    "abs|all|any|divmod|enumerate|filter|format|isinstance|len|map|max|min|pow|print|reversed|round|sorted|sum|zip"
)
CHANGELOG_MODULE = re.compile(
    rf"\b(?:{MODULE_NAMES})\.[A-Za-z_]\w+|`(?:{MODULE_NAMES})`|(?<![\w.])(?:{BUILTIN_NAMES})(?:\.[A-Za-z_]\w+|\(\))"
)


@dataclass(frozen=True)
class Span:
    """`version` is the release a What's New or changelog span belongs to, empty for a library span."""

    id: str
    page_url: str
    url: str
    kind: str
    version: str
    text: str


def _blocks(markdown: str) -> list[str]:
    """Paragraph blocks; Firecrawl marks a hard break with a trailing backslash and a blank line with a lone one."""
    parts = re.split(r"\n(?:[ \t]*\\?[ \t]*\n)+", markdown)
    return [part.strip().removesuffix("\\").strip() for part in parts if part.strip().strip("\\")]


def _grouped(blocks: list[str], limit: int) -> list[list[str]]:
    groups: list[list[str]] = []
    size = 0
    for block in blocks:
        if not groups or size + len(block) > limit:
            groups.append([])
            size = 0
        groups[-1].append(block)
        size += len(block)
    return groups


def whats_new_spans(page: Page) -> list[Span]:
    """Sections of one What's New page that name a module of the allow-list, split to at most SPAN_CHARS."""
    sections: list[list[str]] = []
    for block in _blocks(page.markdown):
        if block.lstrip().startswith("#") or not sections:
            sections.append([])
        sections[-1].append(block)
    spans = []
    for section in sections:
        if not MENTIONS_MODULE.search("\n\n".join(section)):
            continue
        for group in _grouped(section, SPAN_CHARS):
            raw = "\n\n".join(group)
            spans.append(
                Span(
                    f"{page.source.version}-whatsnew-{len(spans):03d}",
                    page.source.url,
                    anchor_url(section[0], page.source.url),
                    WHATS_NEW,
                    page.source.version,
                    plain_text(raw),
                )
            )
    return spans


def library_spans(page: Page) -> list[Span]:
    """Each version note of 3.10 to 3.12 with the CONTEXT_BLOCKS blocks before it (the definition it belongs to)."""
    blocks = _blocks(page.markdown)
    name = page.source.url.rsplit("/", 1)[1].removesuffix(".html")
    spans = []
    last_end = -1
    for index, block in enumerate(blocks):
        if not VERSION_NOTE.search(plain_text(block)):
            continue
        start = max(index - CONTEXT_BLOCKS, last_end + 1)
        raw = "\n\n".join(blocks[start : index + 1])
        # A definition heading in the context carries the permalink; a note under a class belongs to that class.
        definition = next((b for b in reversed(blocks[: index + 1]) if "[¶]" in b), blocks[start])
        spans.append(
            Span(
                f"library-{name}-{len(spans):03d}",
                page.source.url,
                anchor_url(definition, page.source.url),
                LIBRARY,
                "",
                plain_text(raw),
            )
        )
        last_end = index
    return spans


def _changelog_bullets(page: Page, keep: Callable[[str], bool]) -> list[str]:
    """Library and Core bullets of the page's own X.0 development cycle whose plain text satisfies `keep`."""
    version = page.source.version
    headings = [match.start() for match in CHANGELOG_HEADING.finditer(page.markdown)] + [len(page.markdown)]
    bullets: list[str] = []
    for section in CHANGELOG_SECTION.finditer(page.markdown):
        if section.group(1) != version:
            continue
        end = next(start for start in headings if start > section.start())
        topic = ""
        for block in _blocks(page.markdown[section.end() : end]):
            if block.startswith("### "):
                topic = block[4:].split(" [")[0].strip()
            elif block.startswith("- [") and topic in CHANGELOG_TOPICS and keep(plain_text(block)):
                bullets.append(block)
    return bullets


def _changelog_spans(page: Page, bullets: list[str], prefix: str) -> list[Span]:
    return [
        Span(
            f"{page.source.version}-{prefix}-{number:03d}",
            page.source.url,
            page.source.url,
            CHANGELOG,
            page.source.version,
            plain_text("\n\n".join(group)),
        )
        for number, group in enumerate(_grouped(bullets, CHANGELOG_BATCH_CHARS))
    ]


def changelog_spans(page: Page) -> list[Span]:
    """Bullets that name an allow-list module and read as a behaviour change (one of BEHAVIOUR_WORDS)."""
    bullets = _changelog_bullets(
        page, lambda text: bool(CHANGELOG_MODULE.search(text) and BEHAVIOUR_WORDS.search(text))
    )
    return _changelog_spans(page, bullets, "changelog2")


def changelog_fix_spans(page: Page) -> list[Span]:
    """Bug-fix bullets (`Fix`, `Raise`, `Return`...) that name an allow-list module and are not about crashes or platforms.

    A fix is a behaviour change when it alters a result; the bullets BEHAVIOUR_WORDS already took are not repeated.
    """

    def keep(text: str) -> bool:
        return bool(
            CHANGELOG_MODULE.search(text)
            and FIX_WORDS.search(text)
            and not BEHAVIOUR_WORDS.search(text)
            and not FIX_NOISE.search(text)
        )

    return _changelog_spans(page, _changelog_bullets(page, keep), "changelog3")


def build_spans(pages: list[Page]) -> list[Span]:
    cutters = {
        WHATS_NEW: [whats_new_spans],
        LIBRARY: [library_spans],
        CHANGELOG: [changelog_spans, changelog_fix_spans],
    }
    return [span for page in pages for cut in cutters[page.source.kind] for span in cut(page)]
