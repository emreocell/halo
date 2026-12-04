"""Stage 3d: why a change was made, quoted from the CPython issue or pull request its documentation cites.

A candidate's `refs` (`bpo-123`, `gh-45`) name the discussion. The discussion is fetched from public GitHub data (a
`bpo` number resolves through the tracker's redirect to its migrated issue), the helper quotes one or two sentences that
state the reason, and the quote is kept only when it occurs verbatim in the fetched text. A change whose discussion states
no reason keeps no reason; nothing is invented.
"""

import datetime
import hashlib
import json
import re
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace

from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.helper import parse_json_reply
from docs_over_priors.realchange.pages import squash

GITHUB_ISSUE = "https://github.com/python/cpython/issues/{number}"
BPO_REDIRECT = "https://bugs.python.org/issue?@action=redirect&bpo={number}"
ISSUE_NUMBER = re.compile(r"github\.com/python/cpython/issues/(\d+)$")
CPYTHON_THREAD = re.compile(r"^https://github\.com/python/cpython/(?:issues|pull)/(\d+)(?:[/?#].*)?$")
BPO_THREAD = re.compile(r"^https://bugs\.python\.org/issue(\d+)(?:[/?#].*)?$")
REF = re.compile(r"^(bpo|gh)-(\d+)$")
DOCUMENTATION = "documentation"  # the reference came from the change's own documentation entry
SEARCH = "search"  # the reference came from a web search for the change
MIGRATION_DETAILS = re.compile(r"<details>.*?</details>", re.DOTALL)  # the tracker fields of a migrated bpo issue
MAX_REFS = 2
MAX_BODY_CHARS = 3000
MAX_COMMENT_CHARS = 700
MAX_COMMENTS = 6
MAX_QUOTE_CHARS = 450
FETCH_WORKERS = 8
SYSTEM_MESSAGE = (
    "You read a CPython issue or pull request discussion and quote why a standard-library change was made. "
    "Reply with one JSON object and nothing else."
)


@dataclass(frozen=True)
class Discussion:
    """The text of one issue (or pull request) as fetched; `sha256` is the digest of `text`."""

    ref: str
    url: str
    title: str
    text: str
    fetched_on: str
    sha256: str
    via: str = DOCUMENTATION

    def to_json(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Reason:
    candidate: str
    ref: str
    url: str
    quote: str
    fetched_on: str
    sha256: str
    via: str = DOCUMENTATION

    def to_json(self) -> dict:
        return asdict(self)


Fetch = Callable[[str], "Discussion | None"]


def parse_ref(ref: str) -> tuple[str, int] | None:
    found = REF.match(ref)
    return (found.group(1), int(found.group(2))) if found else None


def resolve_bpo(number: int, opener: Callable = urllib.request.urlopen) -> int | None:
    """The GitHub issue number the tracker's redirect names for a bpo number, or None."""
    try:
        with opener(BPO_REDIRECT.format(number=number), timeout=30) as response:
            found = ISSUE_NUMBER.search(response.geturl())
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None
    return int(found.group(1)) if found else None


def gh_json(path: str) -> object:
    """The JSON of one GitHub REST call made through the logged-in `gh`, public data only; raises on failure."""
    done = subprocess.run(
        ["gh", "api", path], capture_output=True, text=True, encoding="utf-8", check=True, timeout=60
    )
    return json.loads(done.stdout)


def assemble_text(title: str, body: str, comments: list[str]) -> str:
    body = MIGRATION_DETAILS.sub("", body)
    parts = [title, body[:MAX_BODY_CHARS], *(comment[:MAX_COMMENT_CHARS] for comment in comments[:MAX_COMMENTS])]
    return "\n\n".join(part.strip() for part in parts if part and part.strip())


def fetch_discussion(
    ref: str,
    today: datetime.date,
    call: Callable[[str], object] = gh_json,
    resolve: Callable[[int], int | None] = resolve_bpo,
) -> Discussion | None:
    """The discussion a `bpo-`/`gh-` reference points to, or None when it cannot be fetched."""
    parsed = parse_ref(ref)
    if parsed is None:
        return None
    kind, number = parsed
    if kind == "bpo":
        number = resolve(number)
        if number is None:
            return None
    try:
        issue = call(f"repos/python/cpython/issues/{number}")
        comments = call(f"repos/python/cpython/issues/{number}/comments?per_page={MAX_COMMENTS}")
    except (subprocess.SubprocessError, ValueError, OSError):
        return None
    if not isinstance(issue, dict) or not isinstance(comments, list):
        return None
    title = str(issue.get("title") or "")
    text = assemble_text(
        title,
        str(issue.get("body") or ""),
        [str(comment.get("body") or "") for comment in comments if isinstance(comment, dict)],
    )
    if not text:
        return None
    return Discussion(
        ref,
        GITHUB_ISSUE.format(number=number),
        title,
        text,
        today.isoformat(),
        hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def refs_of_urls(urls: list[str]) -> tuple[str, ...]:
    """`gh-N` / `bpo-N` references for the CPython issue and pull request pages among `urls`, in order, without repeats."""
    refs = []
    for url in urls:
        if found := CPYTHON_THREAD.match(url):
            refs.append(f"gh-{found.group(1)}")
        elif found := BPO_THREAD.match(url):
            refs.append(f"bpo-{found.group(1)}")
    return tuple(dict.fromkeys(refs))


def fetch_all(
    candidates: list[Candidate],
    fetch: Fetch,
    searched: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, list[Discussion]]:
    """Up to MAX_REFS discussions per candidate id, fetched concurrently, once per distinct reference.

    A candidate with no reference of its own uses `searched` (references a web search found for its id); those
    discussions are marked `via` search.
    """
    searched = searched or {}
    wanted = {
        candidate.id: (candidate.refs[:MAX_REFS], DOCUMENTATION)
        if candidate.refs
        else (searched.get(candidate.id, ())[:MAX_REFS], SEARCH)
        for candidate in candidates
    }
    refs = sorted({ref for found, _ in wanted.values() for ref in found})
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        fetched = dict(zip(refs, pool.map(fetch, refs), strict=True))
    return {
        key: [replace(fetched[ref], via=via) for ref in found if fetched[ref] is not None]
        for key, (found, via) in wanted.items()
    }


def reason_prompt(candidate: Candidate, discussion: Discussion) -> list[dict[str, str]]:
    user = (
        f"Change of Python {candidate.version}: {candidate.api}\n"
        f"Documented as: {candidate.quote}\n\n"
        f"Discussion ({discussion.url}):\n\n{discussion.text}\n\n"
        "Quote ONE or TWO consecutive sentences, copied VERBATIM from the discussion above "
        f"(at most {MAX_QUOTE_CHARS} characters, no rewording, no ellipsis), that state WHY this change was made or "
        "what problem it solves. If the discussion is about something else or states no reason for this change, "
        "quote nothing. "
        'Reply with {"reason_quote": "<the quote, or an empty string>"}.'
    )
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]


def gate_reason(reply: str, candidate: Candidate, discussion: Discussion) -> Reason | None:
    """The reason a reply quotes, or None when it is empty, too long or not verbatim in the discussion."""
    try:
        data = parse_json_reply(reply)
    except ValueError:
        return None
    quote = data.get("reason_quote") if isinstance(data, dict) else None
    if not isinstance(quote, str) or not quote.strip():
        return None
    quote = quote.strip()
    if len(quote) > MAX_QUOTE_CHARS or squash(quote) not in squash(discussion.text):
        return None
    if discussion.via == SEARCH and candidate.api.rsplit(".", 1)[-1].lower() not in discussion.text.lower():
        return None
    return Reason(
        candidate.id, discussion.ref, discussion.url, quote, discussion.fetched_on, discussion.sha256, discussion.via
    )


def find_reasons(
    candidates: list[Candidate],
    discussions: dict[str, list[Discussion]],
    ask: Callable[[list[dict]], dict[str, str]],
    searched_for: frozenset[str] = frozenset(),
) -> tuple[list[Reason], dict]:
    """One reason per candidate at most (the first discussion whose quote passes) and a count of each outcome."""
    prompts = [
        {"id": f"{candidate.id}|{discussion.ref}", "prompt": reason_prompt(candidate, discussion)}
        for candidate in candidates
        for discussion in discussions.get(candidate.id, [])
    ]
    replies = ask(prompts)
    reasons: list[Reason] = []
    outcomes = {"no_reference": 0, "not_fetched": 0, "no_reason_stated": 0, "reason": 0}
    for candidate in candidates:
        found = discussions.get(candidate.id, [])
        if not found:
            outcomes["not_fetched" if candidate.refs or candidate.id in searched_for else "no_reference"] += 1
            continue
        reason = None
        for discussion in found:
            reply = replies.get(f"{candidate.id}|{discussion.ref}")
            reason = gate_reason(reply, candidate, discussion) if reply is not None else None
            if reason is not None:
                break
        outcomes["reason" if reason else "no_reason_stated"] += 1
        if reason is not None:
            reasons.append(reason)
    return reasons, outcomes
