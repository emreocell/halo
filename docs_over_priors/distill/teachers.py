"""Query hosted chat-completion teachers with a spend cap and keep only each reply's final text."""

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl

NEBIUS_ENDPOINT = "https://api.tokenfactory.nebius.com/v1"
BASETEN_ENDPOINT = "https://inference.baseten.co/v1"
MISTRAL_ENDPOINT = "https://api.mistral.ai/v1"
REQUEST_TIMEOUT_SECONDS = 900
ATTEMPTS = 6
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 520, 522, 524, 529})
# Hosted APIs allow high concurrency; 429s back off and retry.
WORKERS = 32
# Upper estimate of tokens per prompt byte, for the spend reservation made before a request is sent.
TOKENS_PER_BYTE = 0.5
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
OPEN_THINK = re.compile(r"<think>.*\Z", re.DOTALL)


@dataclass(frozen=True)
class Teacher:
    model: str
    endpoint: str
    key_env: str
    input_usd_per_million: float
    output_usd_per_million: float
    auth_scheme: str = "Bearer"

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input_usd_per_million + completion_tokens * self.output_usd_per_million) / 1e6


# USD per million tokens from the providers' price lists (Nebius /v1/models, docs.mistral.ai).
TEACHERS = {
    teacher.model: teacher
    for teacher in (
        Teacher("openai/gpt-oss-120b", NEBIUS_ENDPOINT, "NEBIUS_API_KEY", 0.15, 0.6),
        Teacher("deepseek-ai/DeepSeek-V4-Pro-0813", NEBIUS_ENDPOINT, "NEBIUS_API_KEY", 1.32, 3.96),
        Teacher("zai-org/GLM-5.3", NEBIUS_ENDPOINT, "NEBIUS_API_KEY", 1.4, 4.4),
        Teacher("moonshotai/Kimi-K3.1-Pro", NEBIUS_ENDPOINT, "NEBIUS_API_KEY", 2.0, 10.0),
        Teacher("mistral-large-4-0", MISTRAL_ENDPOINT, "MISTRAL_API_KEY", 0.7, 2.1),
    )
}
# Baseten shows its Model APIs prices only to keyed clients (GET /v1/models); until read there, the meter charges
# GLM-5.3 at 2.0 / 8.0 USD per million tokens, above every listed GLM-5.3 price, so a spend cap stops early, not late.
BASETEN_TEACHERS = {
    teacher.model: teacher
    for teacher in (Teacher("zai-org/GLM-5.3", BASETEN_ENDPOINT, "BASETEN_API_KEY", 2.0, 8.0, "Api-Key"),)
}


def request_cost(teacher: Teacher, messages: list[dict], completion_tokens: int) -> float:
    """USD of one request: its prompt at the upper tokens-per-byte estimate plus `completion_tokens` of reply."""
    prompt_bytes = sum(len(message["content"].encode("utf-8")) for message in messages)
    return teacher.cost(int(prompt_bytes * TOKENS_PER_BYTE), completion_tokens)


class BudgetExhausted(RuntimeError):
    pass


def final_text(content: object) -> str:
    """The answer text of a reply without reasoning: only `text` chunks, no `<think>` block, no unfinished think."""
    if isinstance(content, list):
        parts = [
            chunk if isinstance(chunk, str) else chunk.get("text", "")
            for chunk in content
            if isinstance(chunk, str) or (isinstance(chunk, dict) and chunk.get("type") == "text")
        ]
        content = "".join(part for part in parts if isinstance(part, str))
    if not isinstance(content, str):
        return ""
    if "</think>" in content and "<think>" not in content:
        content = content.rsplit("</think>", 1)[1]
    return OPEN_THINK.sub("", THINK_BLOCK.sub("", content)).strip()


def _send(teacher: Teacher, key: str, body: dict, send: Callable, pause: Callable[[float], None], row: dict) -> dict:
    request = urllib.request.Request(
        f"{teacher.endpoint}/chat/completions", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
    )
    request.add_unredirected_header("Authorization", f"{teacher.auth_scheme} {key}")
    for attempt in range(ATTEMPTS):
        try:
            with send(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            status = error.code
            error.close()
            if status == 429:
                row["rate_limits"] += 1
            if status not in RETRY_STATUSES or attempt + 1 == ATTEMPTS:
                raise RuntimeError(f"HTTP {status}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt + 1 == ATTEMPTS:
                raise RuntimeError(f"transport {type(error).__name__}") from None
        pause(min(60, 2 ** (attempt + 1)))
    raise AssertionError("unreachable")


class Spend:
    """Thread-safe spend meter: a request reserves its worst-case cost first and settles to the actual one."""

    def __init__(self, budget: float, spent: float = 0.0) -> None:
        self.budget = budget
        self.spent = spent
        self.reserved = 0.0
        self.lock = Lock()

    def reserve(self, amount: float) -> None:
        with self.lock:
            if self.spent + self.reserved + amount > self.budget:
                raise BudgetExhausted(f"spend {self.spent:.4f} USD plus a request would pass {self.budget} USD")
            self.reserved += amount

    def settle(self, reserved: float, actual: float) -> None:
        with self.lock:
            self.reserved -= reserved
            self.spent += actual


def query_teacher(
    teacher: Teacher,
    prompts: list[dict],
    journal_path: Path,
    *,
    samples: int,
    temperature: float,
    max_tokens: int,
    budget: float,
    key: str,
    workers: int = WORKERS,
    extra_body: dict | None = None,
    send: Callable = urllib.request.urlopen,
    pause: Callable[[float], None] = time.sleep,
) -> dict:
    """Sample every prompt `samples` times, sample-major so a spend stop leaves even coverage.

    Each finished request is appended to `journal_path`; a rerun skips journaled successes and counts all recorded
    charges against `budget`. A failed request is journaled with its error and no text, and a rerun sends it again.
    `extra_body` adds provider fields to every request (for example `reasoning_effort`).
    """
    history = read_jsonl(journal_path) if journal_path.exists() else []
    done = _index_requests(history)
    spend = Spend(budget, sum(row["cost"] for row in history))
    lock = Lock()
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    stopped = []

    def one(prompt: dict, sample: int) -> None:
        if stopped:
            return
        body = {
            "model": teacher.model,
            "messages": prompt["prompt"],
            "temperature": temperature,
            "max_tokens": max_tokens,
            **(extra_body or {}),
        }
        reservation = request_cost(teacher, prompt["prompt"], max_tokens)
        try:
            spend.reserve(reservation)
        except BudgetExhausted:
            stopped.append(True)
            return
        row = {"id": prompt["id"], "sample": sample, "text": "", "error": "", "cost": 0.0, "rate_limits": 0}
        actual = 0.0
        try:
            reply = _send(teacher, key, body, send, pause, row)
            choice = reply["choices"][0]
            usage = reply["usage"]
            actual = teacher.cost(usage["prompt_tokens"], usage["completion_tokens"])
            row.update(
                text=final_text(choice["message"].get("content")),
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                finish_reason=choice.get("finish_reason"),
                cost=actual,
            )
        except (RuntimeError, KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
            row["error"] = f"{type(error).__name__}: {error}"[:200]
        finally:
            spend.settle(reservation, actual)
        with lock, journal_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
            done[(row["id"], sample)] = row

    todo = [
        (prompt, sample)
        for sample in range(samples)
        for prompt in prompts
        if (prompt["id"], sample) not in done or done[(prompt["id"], sample)]["error"]
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda task: one(*task), todo))
    return {
        "model": teacher.model,
        "requests": len(done),
        "missing": len(prompts) * samples - sum(1 for row in done.values() if not row["error"]),
        "errors": sum(1 for row in done.values() if row["error"]),
        "rate_limits": sum(row.get("rate_limits", 0) for row in done.values()),
        "empty": sum(1 for row in done.values() if not row["error"] and not row["text"]),
        "truncated": sum(1 for row in done.values() if row.get("finish_reason") == "length"),
        "prompt_tokens": sum(row.get("prompt_tokens", 0) for row in done.values()),
        "completion_tokens": sum(row.get("completion_tokens", 0) for row in done.values()),
        "cost_usd": round(spend.spent, 6),
        "budget_stop": bool(stopped),
    }


def _index_requests(rows: list[dict]) -> dict[tuple[str, int], dict]:
    return {(row["id"], row["sample"]): row for row in rows}


def latest_requests(journal_path: Path) -> dict[tuple[str, int], dict]:
    """The last journal row of each (prompt id, sample): a resent request supersedes its earlier failure."""
    return _index_requests(read_jsonl(journal_path))


def write_answers(journal_path: Path, prompts: list[dict], samples: int, out: Path) -> None:
    """Journal to a samples file (`id`, `completions`) that `data_pipeline score-input` reads.

    A request with no text (error, empty or budget stop) keeps its slot as an empty string, so indices stay aligned.
    """
    done = {key: row["text"] for key, row in latest_requests(journal_path).items()}
    write_jsonl(
        out,
        ({"id": p["id"], "completions": [done.get((p["id"], s), "") for s in range(samples)]} for p in prompts),
    )
