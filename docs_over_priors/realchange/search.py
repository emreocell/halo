"""Find the CPython issue or pull request behind a change whose documentation entry cites none, with Tavily search.

The search is restricted to the CPython repository and the old bug tracker; what it returns is only a lead. The
discussion is fetched and quoted by `reasons`, whose gates (the function's name in the text, a verbatim quote) decide.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.reasons import refs_of_urls

KEY_VARIABLE = "TAVILY_API_KEY"
ENDPOINT = "https://api.tavily.com/search"
DOMAINS = ["github.com", "bugs.python.org"]
MAX_RESULTS = 8
WORKERS = 8
TIMEOUT_SECONDS = 60


def query_of(candidate: Candidate) -> str:
    return f'"{candidate.api}" Python {candidate.version} cpython {candidate.kind}'


def tavily_urls(query: str, key: str, send: Callable = urllib.request.urlopen) -> list[str]:
    """The result URLs of one basic search (one credit); an empty list when the request fails."""
    body = {"query": query, "search_depth": "basic", "max_results": MAX_RESULTS, "include_domains": DOMAINS}
    request = urllib.request.Request(ENDPOINT, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    request.add_unredirected_header("Authorization", f"Bearer {key}")
    try:
        with send(request, timeout=TIMEOUT_SECONDS) as response:
            data = json.load(response)
    except (urllib.error.URLError, TimeoutError, ValueError):
        return []
    results = data.get("results") if isinstance(data, dict) else None
    return [item["url"] for item in results or [] if isinstance(item, dict) and isinstance(item.get("url"), str)]


def search_refs(
    candidates: list[Candidate], key: str, send: Callable = urllib.request.urlopen
) -> dict[str, tuple[str, ...]]:
    """Per candidate id the issue and pull request references its search found (an id with none is left out)."""
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        found = pool.map(lambda c: refs_of_urls(tavily_urls(query_of(c), key, send)), candidates)
        return {candidate.id: refs for candidate, refs in zip(candidates, found, strict=True) if refs}
