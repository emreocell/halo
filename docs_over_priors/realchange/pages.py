"""The official pages the pool is mined from and their text as the helper reads it.

The pages come from `docs_over_priors.natural.fetch` (Firecrawl markdown). `plain_text` drops link and emphasis syntax,
so a quote the helper copies reads as the page does; every quote is checked against that text.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.harness.screening import ALLOWED_IMPORTS

WHATS_NEW = "whatsnew"
LIBRARY = "library"
CHANGELOG = "changelog"
RECORD_FILE = "fetch_record.json"  # what `natural.fetch` writes next to the pages
# The releases a change may come from. TRAIN_VERSIONS are the standard-library scale-up's range (3.12 and later belong
# to the evaluation slice); the pilot also drew on 3.12.
TRAIN_VERSIONS = ("3.7", "3.8", "3.9", "3.10", "3.11")
VERSIONS = (*TRAIN_VERSIONS, "3.12")
PREVIOUS = {"3.7": "3.6", "3.8": "3.7", "3.9": "3.8", "3.10": "3.9", "3.11": "3.10", "3.12": "3.11"}
BUILTINS = "builtins"
# What a drafted task may import (the sandbox allow-list) plus the builtin functions and types.
MODULES = frozenset(ALLOWED_IMPORTS - {"__future__", "lib_api"}) | {BUILTINS}
LIBRARY_PAGE_MODULES = (
    "array",
    "bisect",
    "calendar",
    "collections",
    "copy",
    "dataclasses",
    "datetime",
    "decimal",
    "enum",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "json",
    "math",
    "numbers",
    "operator",
    "re",
    "statistics",
    "string",
    "textwrap",
    "unicodedata",
)
# `functions` and `stdtypes` document the builtin functions and the str, int, list and dict methods.
BUILTIN_PAGE_MODULES = ("functions", "stdtypes")
LIBRARY_ROOT = "https://docs.python.org/3.12/library"
SCOPE_PILOT = "pilot"
SCOPE_STDLIB = "stdlib"

LINK = re.compile(r"\[((?:[^\[\]]|\[[^\]]*\])*)\]\((?:[^()\s]|\([^)]*\))*(?:\s+\"[^\"]*\")?\)")
PILCROW = re.compile(r"\s*\[¶\]\([^)]*\)")
EMPHASIS = re.compile(r"(?<![\w\\])_([^_\n]+)_(?!\w)")
ESCAPED = re.compile(r"\\([_*#\[\]()<>.!+\-`|~])")
ANCHOR = re.compile(r"\]\((https://docs\.python\.org/[^\s)\\]+?)\\?(#[^\s)\"]+)")


@dataclass(frozen=True)
class PageSource:
    url: str
    kind: str
    version: str


@dataclass(frozen=True)
class Page:
    """`sha256` is the digest of the markdown Firecrawl returned; `markdown` is that text, `text` its plain form."""

    source: PageSource
    markdown: str
    sha256: str
    fetched_on: str

    @property
    def text(self) -> str:
        return plain_text(self.markdown)


def page_sources(scope: str = SCOPE_PILOT) -> tuple[PageSource, ...]:
    """The pages of a scope: the pilot's (3.10 to 3.12) or the standard-library scale-up's (3.7 to 3.11, builtins too)."""
    versions = VERSIONS[3:] if scope == SCOPE_PILOT else TRAIN_VERSIONS
    modules = LIBRARY_PAGE_MODULES if scope == SCOPE_PILOT else (*LIBRARY_PAGE_MODULES, *BUILTIN_PAGE_MODULES)
    return (
        *(
            PageSource(f"https://docs.python.org/3.12/whatsnew/{version}.html", WHATS_NEW, version)
            for version in versions
        ),
        *(
            PageSource(f"https://docs.python.org/{version}/whatsnew/changelog.html", CHANGELOG, version)
            for version in versions
        ),
        *(PageSource(f"{LIBRARY_ROOT}/{name}.html", LIBRARY, "") for name in modules),
    )


def fetch_arguments(directory: Path, scope: str = SCOPE_PILOT) -> list[str]:
    """The `natural.fetch` command line that downloads every page of a scope into `directory`, one credit per page."""
    return ["--out-dir", str(directory), *(f"--page={source.url}" for source in page_sources(scope))]


def plain_text(markdown: str) -> str:
    """Markdown as read prose: link targets, the permalink pilcrow, emphasis marks and escapes removed."""
    text = PILCROW.sub("", markdown)
    text = LINK.sub(r"\1", text)
    text = EMPHASIS.sub(r"\1", text)
    return ESCAPED.sub(r"\1", text).replace("\\\n", "\n")


def squash(text: str) -> str:
    """Whitespace-collapsed text, the form a verbatim check compares in."""
    return " ".join(text.split())


def anchor_url(markdown: str, page_url: str) -> str:
    """The permalink of the first heading or definition in `markdown`, else the page URL."""
    found = ANCHOR.search(markdown)
    return f"{found.group(1)}{found.group(2)}" if found else page_url


def load_pages(directory: Path, scope: str = SCOPE_PILOT) -> list[Page]:
    """The fetched pages of a scope with their fetch records.

    A page is found by the SHA-256 its record names, so a file that differs from its record is missing, not misread;
    raises FileNotFoundError for it.
    """
    records = {record["url"]: record for record in json.loads((directory / RECORD_FILE).read_text(encoding="utf-8"))}
    files = {hashlib.sha256(path.read_bytes()).hexdigest(): path for path in directory.glob("*.md")}
    pages = []
    for source in page_sources(scope):
        record = records[source.url]
        if record["sha256"] not in files:
            raise FileNotFoundError(f"{source.url}: no page in {directory} matches the digest of its fetch record")
        pages.append(
            Page(source, files[record["sha256"]].read_text(encoding="utf-8"), record["sha256"], record["fetched_on"])
        )
    return pages
