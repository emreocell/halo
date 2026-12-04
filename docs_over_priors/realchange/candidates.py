"""Extract candidate changes from the spans with the helper and gate each one mechanically.

The helper only proposes: a candidate survives when its quote occurs verbatim in the span it was read from, its
module, release and kind are in the allowed sets, and it names a call signature.
"""

import hashlib
import re
from collections import Counter
from dataclasses import asdict, dataclass

from docs_over_priors.realchange.helper import parse_json_reply
from docs_over_priors.realchange.pages import LIBRARY, MODULES, VERSIONS, Page, squash
from docs_over_priors.realchange.spans import Span

KINDS = (
    "new function",
    "new parameter",
    "changed default",
    "changed return",
    "renamed",
    "removed or deprecated with replacement",
    "changed behavior",
)
MAX_QUOTE_CHARS = 700
CONTEXT_CHARS = 1500
SYSTEM_MESSAGE = (
    "You extract documented behaviour changes of the Python standard library from official release documentation. "
    "Reply with one JSON object and nothing else."
)
REFERENCE = re.compile(r"(?:bpo|gh|GH)-\d+|GH-\d+", re.IGNORECASE)
INSTRUCTIONS = """Read the documentation excerpt below and list the changes of Python standard-library functions or classes that a program can observe through plain data (numbers, strings, lists, tuples, dicts). For each change give:
- "module": one of {modules} (use "builtins" for a builtin function or type).
- "api": the dotted name of the function, class or method (for example "itertools.pairwise", "bisect.bisect_left", "int.bit_count").
- "version": the Python release that introduced the change, one of {versions}.
- "kind": one of {kinds}.
- "quote": one or two sentences copied VERBATIM from the excerpt that state the change (at most {MAX_QUOTE_CHARS} characters, no rewording, no ellipsis).
- "signatures": the call signature(s) after the change, as written in the excerpt or the usual documented form, such as "itertools.pairwise(iterable)".
- "reference": an optional second verbatim excerpt (at most {MAX_QUOTE_CHARS} characters) from the documentation of that function, or "".
- "old_behavior": one sentence on what the release before it did (for a new function: that it does not exist).
- "new_behavior": one sentence on what the release does.
Skip changes that only affect performance, typing annotations, error-message text, documentation, the C API, platform-specific behaviour, files, the network, the clock, randomness or threads, and changes to modules not in the list above. Include a change only when you are sure which release introduced it. Reply with {{"changes": [...]}}; use an empty list when the excerpt has none."""


@dataclass(frozen=True)
class Candidate:
    """A gated change; `url` is the permalink of the section the quote comes from, `page_sha256` the page's digest."""

    id: str
    module: str
    api: str
    version: str
    kind: str
    quote: str
    reference: str
    signatures: tuple[str, ...]
    old_behavior: str
    new_behavior: str
    context: str
    span_id: str
    source_kind: str
    url: str
    page_url: str
    page_sha256: str
    fetched_on: str
    refs: tuple[str, ...] = ()

    def to_json(self) -> dict:
        return {**asdict(self), "signatures": list(self.signatures), "refs": list(self.refs)}

    @classmethod
    def from_json(cls, data: dict) -> "Candidate":
        return cls(**{**data, "signatures": tuple(data["signatures"]), "refs": tuple(data.get("refs", ()))})


def extraction_prompt(span: Span, versions: tuple[str, ...] = VERSIONS) -> list[dict[str, str]]:
    instructions = INSTRUCTIONS.format(
        modules=sorted(MODULES), versions=list(versions), kinds=list(KINDS), MAX_QUOTE_CHARS=MAX_QUOTE_CHARS
    )
    user = f"{instructions}\n\nExcerpt ({span.url}):\n\n{span.text}"
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]


def candidate_id(api: str, version: str, kind: str) -> str:
    digest = hashlib.sha256(f"{api}|{version}|{kind}".encode()).hexdigest()[:8]
    return f"rc-{api.replace('.', '_').lower()}-{version.replace('.', '')}-{digest}"


def context_before(text: str, quote: str) -> str:
    """The paragraphs of `text` up to the end of `quote` (at most CONTEXT_CHARS), or the quote itself when not found."""
    words = [re.escape(word) for word in quote.split()]
    found = re.search(r"\s+".join(words), text)
    if found is None:
        return quote
    window = text[max(0, found.end() - CONTEXT_CHARS) : found.end()]
    if found.end() > CONTEXT_CHARS and "\n\n" in window:
        window = window.split("\n\n", 1)[1]
    return window


def find_refs(text: str, quote: str) -> tuple[str, ...]:
    """The issue or pull request numbers (`bpo-123`, `gh-45`) named in the paragraph that holds `quote`, lowercased."""
    words = [re.escape(word) for word in quote.split()]
    found = re.search(r"\s+".join(words), text)
    if found is None:
        return ()
    start = text.rfind("\n\n", 0, found.start()) + 1
    end = text.find("\n\n", found.end())
    paragraph = text[start : len(text) if end < 0 else end]
    return tuple(dict.fromkeys(match.group(0).lower() for match in REFERENCE.finditer(paragraph)))


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def gate_entry(
    entry: object, span: Span, pages: dict[str, Page], versions: tuple[str, ...] = VERSIONS
) -> tuple[Candidate | None, str]:
    """The candidate an extracted entry makes, or None and the reason it was refused."""
    if not isinstance(entry, dict):
        return None, "malformed"
    module, api, version, kind = (_text(entry.get(name)) for name in ("module", "api", "version", "kind"))
    quote, reference = _text(entry.get("quote")), _text(entry.get("reference"))
    signatures = entry.get("signatures")
    if isinstance(signatures, str):
        signatures = [signatures]
    if module not in MODULES:
        return None, "module_not_allowed"
    if version not in versions:
        return None, "version_out_of_range"
    if kind not in KINDS:
        return None, "unknown_kind"
    if (
        not api
        or not isinstance(signatures, list)
        or not signatures
        or not all(isinstance(item, str) and item for item in signatures)
    ):
        return None, "no_signature"
    if not quote or len(quote) > MAX_QUOTE_CHARS or squash(quote) not in squash(span.text):
        return None, "quote_not_verbatim"
    if reference and (len(reference) > MAX_QUOTE_CHARS or squash(reference) not in squash(span.text)):
        reference = ""
    if span.kind == LIBRARY:
        if f"version {version}" not in span.text:
            return None, "version_not_in_span"
    elif version != span.version:
        return None, "version_differs_from_page"
    old, new = _text(entry.get("old_behavior")), _text(entry.get("new_behavior"))
    if not old or not new:
        return None, "no_behavior_summary"
    page = pages[span.page_url]
    candidate = Candidate(
        candidate_id(api, version, kind),
        module,
        api,
        version,
        kind,
        quote,
        reference,
        tuple(signatures),
        old,
        new,
        context_before(span.text, quote),
        span.id,
        span.kind,
        span.url,
        span.page_url,
        page.sha256,
        page.fetched_on,
        find_refs(span.text, quote),
    )
    return candidate, "ok"


def gate_reply(
    text: str, span: Span, pages: dict[str, Page], versions: tuple[str, ...] = VERSIONS
) -> tuple[list[Candidate], Counter[str]]:
    """Every gated candidate of one reply and a count per outcome; an unparsable reply counts as `unparsable`."""
    try:
        entries = parse_json_reply(text)
    except ValueError:
        return [], Counter(unparsable=1)
    if not isinstance(entries, dict) or not isinstance(entries.get("changes"), list):
        return [], Counter(unparsable=1)
    found, outcomes = [], Counter()
    for entry in entries["changes"]:
        candidate, reason = gate_entry(entry, span, pages, versions)
        outcomes[reason] += 1
        if candidate is not None:
            found.append(candidate)
    return found, outcomes


def merge_candidates(candidates: list[Candidate]) -> tuple[list[Candidate], int]:
    """One candidate per (api, version, kind), the first seen; also the number of duplicates dropped."""
    unique: dict[str, Candidate] = {}
    for candidate in candidates:
        unique.setdefault(candidate.id, candidate)
    return list(unique.values()), len(candidates) - len(unique)
