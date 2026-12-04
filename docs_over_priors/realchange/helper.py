"""The open-weight helper model: Baseten Model APIs through the journaled, spend-capped teacher client."""

import json
import re
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.distill.teachers import (
    BASETEN_ENDPOINT,
    NEBIUS_ENDPOINT,
    Teacher,
    latest_requests,
    query_teacher,
)

KEY_VARIABLE = "BASETEN_API_KEY"
# USD per million tokens from the Baseten Model APIs price list (GET /v1/models).
HELPERS = {
    helper.model: helper
    for helper in (
        Teacher("deepseek-ai/DeepSeek-V4.1-Flash-1017", BASETEN_ENDPOINT, KEY_VARIABLE, 0.3, 1.2, "Api-Key"),
        Teacher("moonshotai/Kimi-K3.1-Pro", BASETEN_ENDPOINT, KEY_VARIABLE, 2.0, 10.0, "Api-Key"),
    )
}
DEFAULT_HELPER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
NEBIUS_KEY_VARIABLE = "NEBIUS_API_KEY"
# Nebius lists no prices for the Flash model: the spend meter charges twice Baseten's rate, an upper bound.
NEBIUS_HELPERS = {
    helper.model: helper
    for helper in (
        Teacher("deepseek-ai/DeepSeek-V4.1-Flash-1017", NEBIUS_ENDPOINT, NEBIUS_KEY_VARIABLE, 0.6, 2.4),
        Teacher("moonshotai/Kimi-K3.1-Pro", NEBIUS_ENDPOINT, NEBIUS_KEY_VARIABLE, 2.0, 10.0),
    )
}
PROVIDERS = {"baseten": HELPERS, "nebius": NEBIUS_HELPERS}
PROVIDER_KEYS = {"baseten": KEY_VARIABLE, "nebius": NEBIUS_KEY_VARIABLE}
# Baseten answers 429 well below the 32 workers the other teachers take.
WORKERS = 6
FENCED_JSON = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


def parse_json_reply(text: str) -> object:
    """The JSON value of a reply: a fenced block, else the outermost object or array; raises ValueError."""
    candidates = [match.group(1) for match in FENCED_JSON.finditer(text)]
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if 0 <= start < end:
            candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except ValueError:
            continue
    raise ValueError("the reply holds no JSON value")


def reopen_truncated(journal: Path) -> int:
    """Mark every journaled reply cut off at the token limit as failed, so the next run sends it again.

    The cost stays counted. Returns the number of requests reopened.
    """
    rows = read_jsonl(journal)
    reopened = 0
    for row in rows:
        if not row["error"] and row.get("finish_reason") == "length":
            row["error"] = "truncated: sent again with a higher token limit"
            reopened += 1
    write_jsonl(journal, rows)
    return reopened


def ask_helper(
    prompts: list[dict],
    journal: Path,
    *,
    model: str,
    budget: float,
    key: str,
    max_tokens: int,
    temperature: float = 0.2,
    workers: int = WORKERS,
    provider: str = "baseten",
    send=None,
    pause=None,
) -> tuple[dict[str, str], dict]:
    """One reply text per prompt id (empty when the request failed) and the client's summary; `send` and `pause` are for tests."""
    options = {name: value for name, value in (("send", send), ("pause", pause)) if value is not None}
    summary = query_teacher(
        PROVIDERS[provider][model],
        prompts,
        journal,
        samples=1,
        temperature=temperature,
        max_tokens=max_tokens,
        budget=budget,
        key=key,
        workers=workers,
        **options,
    )
    replies = {prompt_id: row["text"] for (prompt_id, _), row in latest_requests(journal).items() if not row["error"]}
    return replies, summary
