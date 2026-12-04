"""Fetch the source pages of the natural slice through Firecrawl and print their provenance record.

    python -m docs_over_priors.natural.fetch --out-dir <directory outside the repository>

The API key is read from `FIRECRAWL_API_KEY` in this process's environment and only
ever placed in the Authorization header: no message, file or exception text this
module produces carries it. Each page's markdown is written to `--out-dir`; stdout
gets one JSON record per page (URL, fetch date, SHA-256 of the markdown, credits) and
the credit balance read before and after the run.
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

API_ROOT = "https://api.firecrawl.dev/v2"
KEY_VARIABLE = "FIRECRAWL_API_KEY"
TIMEOUT_SECONDS = 120
HTTP_TOO_MANY_REQUESTS = 429
RATE_LIMIT_RETRIES = 4
RATE_LIMIT_WAIT_SECONDS = 20
RECORD_FILE = "fetch_record.json"
DOCS_ROOT = "https://docs.python.org/3.14"
WHATS_NEW_PAGES = tuple(f"{DOCS_ROOT}/whatsnew/{version}.html" for version in ("3.12", "3.13", "3.14"))
LIBRARY_MODULES = (
    "bisect",
    "calendar",
    "collections",
    "copy",
    "datetime",
    "decimal",
    "enum",
    "fractions",
    "functions",
    "functools",
    "heapq",
    "itertools",
    "json",
    "math",
    "operator",
    "re",
    "statistics",
    "string",
    "textwrap",
    "typing",
)
DEFAULT_PAGES = (*WHATS_NEW_PAGES, *(f"{DOCS_ROOT}/library/{name}.html" for name in LIBRARY_MODULES))

# `post(url, body)` and `get(url)` return the decoded JSON response; injectable so tests never reach the network.
Transport = tuple[Callable[[str, dict], dict], Callable[[str], dict]]


class FetchError(RuntimeError):
    """A Firecrawl request failed; the message names the endpoint and the HTTP status, never a header."""


def require_key(environment: dict[str, str]) -> str:
    key = environment.get(KEY_VARIABLE, "")
    if not key:
        raise FetchError(f"{KEY_VARIABLE} is not set; run this module through the key wrapper")
    return key


def build_transport(key: str) -> Transport:
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def call(url: str, body: dict | None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=headers, method="GET" if body is None else "POST")
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                if error.code != HTTP_TOO_MANY_REQUESTS or attempt == RATE_LIMIT_RETRIES:
                    # `from None`: the chained HTTPError holds the request, and with it the Authorization header.
                    raise FetchError(f"{url}: HTTP {error.code}") from None
                time.sleep(RATE_LIMIT_WAIT_SECONDS * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                raise FetchError(f"{url}: {type(error).__name__}") from None
        raise AssertionError("unreachable: the last attempt returns or raises")

    return call, lambda url: call(url, None)


def remaining_credits(get: Callable[[str], dict]) -> int | None:
    data = get(f"{API_ROOT}/team/credit-usage").get("data") or {}
    value = data.get("remainingCredits", data.get("remaining_credits"))
    return value if isinstance(value, int) else None


def page_file_name(url: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", url.removeprefix("https://")).strip("_") + ".md"


def scrape(post: Callable[[str, dict], dict], url: str) -> tuple[str, int | None]:
    """The page's main content as markdown and the credits Firecrawl reports for the request."""
    response = post(f"{API_ROOT}/scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True})
    data = response.get("data") or {}
    markdown = data.get("markdown")
    if not response.get("success") or not isinstance(markdown, str) or not markdown:
        raise FetchError(f"{url}: Firecrawl returned no markdown")
    credits = (data.get("metadata") or {}).get("creditsUsed")
    return markdown, credits if isinstance(credits, int) else None


def fetch_pages(pages: tuple[str, ...], out_dir: Path, transport: Transport, today: datetime.date) -> dict:
    post, get = transport
    out_dir.mkdir(parents=True, exist_ok=True)
    before = remaining_credits(get)
    records = []
    for url in pages:
        markdown, credits = scrape(post, url)
        (out_dir / page_file_name(url)).write_text(markdown, encoding="utf-8", newline="\n")
        records.append(
            {
                "url": url,
                "fetched_on": today.isoformat(),
                "sha256": hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
                "characters": len(markdown),
                "credits_used": credits,
            }
        )
        # Kept current page by page, so a run cut short by an error still accounts for what it spent.
        (out_dir / RECORD_FILE).write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    after = remaining_credits(get)
    spent = before - after if before is not None and after is not None else None
    return {"pages": records, "credits_before": before, "credits_after": after, "credits_spent": spent}


def main(argv: list[str] | None = None, environment: dict[str, str] | None = None, transport=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.natural.fetch", description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="where the fetched markdown goes")
    parser.add_argument("--page", action="append", default=None, help="fetch only this URL (repeatable)")
    args = parser.parse_args(argv)
    try:
        if transport is None:
            transport = build_transport(require_key(os.environ if environment is None else environment))
        record = fetch_pages(tuple(args.page or DEFAULT_PAGES), args.out_dir, transport, datetime.date.today())
    except FetchError as error:
        sys.stderr.write(f"fetch failed: {error}\n")
        return 1
    sys.stdout.write(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
