"""Generate unscored evaluation completions from an OpenAI-compatible API."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from docs_over_priors.build.splits import pool_label
from docs_over_priors.catalog.in_place import MODULE
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval.run_eval import check_system_message
from docs_over_priors.eval.settings import DEFAULT_MAX_NEW_TOKENS, DEFAULT_TEMPERATURE

DEFAULT_WORKERS = 8
MAX_WORKERS = 32
MAX_ATTEMPTS = 4
BASETEN_ENDPOINT = "https://inference.baseten.co/v1"
CORE_FIELDS = frozenset({"model", "messages", "temperature", "max_tokens", "max_completion_tokens", "store"})


@dataclass(frozen=True)
class Prompt:
    messages: list[dict]
    tokens: int
    row: dict

    @property
    def input_bound(self) -> int:
        # Byte-level upper estimate with headroom for the provider's chat template.
        return 256 + sum(len(message["content"].encode("utf-8")) for message in self.messages)


@dataclass(frozen=True)
class Prices:
    input: float
    cached: float
    output: float

    def cost(self, prompt: int, completion: int, cached: int = 0) -> float:
        return ((prompt - cached) * self.input + cached * self.cached + completion * self.output) / 1_000_000


def cua_prompts(data: Path, reference: Path, max_tokens: int) -> list[Prompt]:
    historic = {
        row["id"]: row["reference_upass"]
        for row in read_jsonl(reference)
        if row.get("benchmark") == "code_update_arena" and row["condition"] == "documented" and row["sample"] == 0
    }
    rows, _ = cua.load_rows(cua.Options(data, data.parent, 0, max_tokens, 1))
    selected = [row for row in cua.select_rows(rows, 0) if row["prog_syn_id"] in historic]
    if not selected or len(selected) != len(historic):
        raise ValueError("the CUA dataset must contain every scorable ID from the reference run")
    prompts = []
    for condition in ("documented", "undocumented"):
        for row in selected:
            item_id, update = row["prog_syn_id"], row["update"]
            metadata = {
                "benchmark": "code_update_arena",
                "id": item_id,
                **{field: update[field] for field in ("package", "update_type", "api_path", "signature")},
                "condition": condition,
                "sample": 0,
                "status": "pending",
                "error": "",
                "new_all": None,
                "old_all": None,
                "stale_unrun": None,
                "upass": None,
                "reference_upass": historic[item_id],
            }
            prompts.append(Prompt(cua.build_messages(row, condition == "documented"), max_tokens, metadata))
    return prompts


def own_prompts(path: Path, max_tokens: int, seed: int = 0) -> list[Prompt]:
    prompts = []
    for row in read_jsonl(path):
        check_system_message(row)
        meta = row["meta"]
        metadata = {
            **{field: row[field] for field in ("id", "family", "function", "control")},
            "seed": seed,
            **{field: meta[field] for field in ("difficulty", "family_seen", "primary_family_seen")},
            "presentation": meta.get("presentation", MODULE),
            "pool": pool_label(row["tests"].get("imports", ())),
            "outcomes": [],
            "status": "pending",
            "detail": "",
        }
        prompts.append(Prompt(row["prompt"], max_tokens, metadata))
    return prompts


def fresh_prompts(path: Path, max_tokens: int) -> list[Prompt]:
    """The frozen fresh-item prompts (`prompts.jsonl` rows of `id` and `prompt`), sent exactly as stored."""
    prompts, seen = [], set()
    for row in read_jsonl(path):
        if row["id"] in seen:
            raise ValueError(f"fresh prompt id {row['id']!r} repeats")
        seen.add(row["id"])
        prompts.append(Prompt(row["prompt"], max_tokens, {"benchmark": "fresh", "id": row["id"]}))
    return prompts


class Journal:
    """Persist spend reservations before each attempt and reusable responses after success."""

    def __init__(self, path: Path, fingerprint: str, budget: float):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.budget = budget
        self.reserved = {}
        self.completed = {}
        self.output = {}
        self.cost = 0.0
        records = read_jsonl(path) if path.exists() else []
        if not records:
            self._append({"fingerprint": fingerprint})
        elif records[0] != {"fingerprint": fingerprint}:
            raise ValueError("existing journal belongs to a different generation configuration")
        for entry in records[1:]:
            self._apply(entry)

    def debit(self, index: int, amount: float) -> None:
        with self.lock:
            if self.cost + amount > self.budget:
                raise RuntimeError("budget exhausted before the next HTTP attempt")
            entry = {"index": index, "reserve": amount}
            self._append(entry)
            self._apply(entry)

    def settle(self, index: int, usage: tuple[int, int, int], cost: float, row: dict) -> None:
        with self.lock:
            entry = {"index": index, "usage": usage, "cost": cost, "row": row}
            self._append(entry)
            self._apply(entry)

    def summary(self) -> dict:
        return {
            "requests": len(self.output),
            "prompt_tokens": sum(entry["usage"][0] for entry in self.completed.values()),
            "completion_tokens": sum(entry["usage"][1] for entry in self.completed.values()),
            "cached_tokens": sum(entry["usage"][2] for entry in self.completed.values()),
            "token_cost_usd": round(sum(entry["cost"] for entry in self.completed.values()), 8),
            "cost_with_unsettled_reservations_usd": round(self.cost, 8),
        }

    def _append(self, entry: dict) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _apply(self, entry: dict) -> None:
        index = entry["index"]
        if "reserve" in entry:
            self.reserved[index] = entry["reserve"]
            self.cost += entry["reserve"]
        else:
            self.cost += entry["cost"] - self.reserved.pop(index)
            self.completed[index] = entry
            self.output[index] = entry["row"]


class MalformedReply(Exception):
    """A decoded reply without a string answer or integer usage counts."""


def read_reply(reply: dict) -> tuple[dict, str, tuple[int, int, int]]:
    """The first choice, its answer text (empty when null) and (prompt, completion, cached) token counts."""
    try:
        choice = reply["choices"][0]
        message = choice["message"]
        text = message.get("content")
        text = "" if text is None else text
        usage = reply["usage"]
        input_tokens, output_tokens = usage["prompt_tokens"], usage["completion_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        counts = (input_tokens, output_tokens, cached)
        if not isinstance(text, str) or any(type(value) is not int or value < 0 for value in counts):
            raise ValueError
        if cached > input_tokens:
            raise ValueError
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise MalformedReply from None
    return choice, text, counts


def generate(
    prompts: list[Prompt],
    args: argparse.Namespace,
    prices: Prices,
    key: str,
    journal: Journal,
    *,
    request: Callable = urlopen,
    pause: Callable[[float], None] = time.sleep,
) -> list[dict]:
    baseten = getattr(args, "provider", "openai") == "baseten"
    authorization_scheme = "Api-Key" if baseten else "Bearer"
    token_field = "max_tokens" if baseten else "max_completion_tokens"
    requests_per_minute = getattr(args, "requests_per_minute", None)
    request_lock = Lock()
    next_request = 0.0

    def complete(index: int) -> None:
        nonlocal next_request
        prompt = prompts[index]
        payload = {
            "model": args.model,
            "messages": prompt.messages,
            "temperature": args.temperature,
            token_field: prompt.tokens,
        }
        if args.no_store:
            payload["store"] = False
        payload.update(getattr(args, "extra_body", None) or {})
        http = Request(
            args.endpoint.rstrip("/") + "/chat/completions",
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        http.add_unredirected_header("Authorization", f"{authorization_scheme} {key}")
        for attempt in range(MAX_ATTEMPTS):
            if requests_per_minute is not None:
                with request_lock:
                    delay = next_request - time.monotonic()
                    if delay > 0:
                        pause(delay)
                    next_request = time.monotonic() + 60 / requests_per_minute
            journal.debit(index, prices.cost(prompt.input_bound, prompt.tokens))
            try:
                with request(http, timeout=180) as response:
                    reply = json.load(response)
                choice, text, (input_tokens, output_tokens, cached) = read_reply(reply)
                break
            except MalformedReply:
                # Some providers answer 200 with an error body under load; the attempt stays reserved in the journal.
                if attempt + 1 == MAX_ATTEMPTS:
                    raise RuntimeError(
                        f"chat completion lacked final text or valid usage at request {index}"
                    ) from None
                pause(min(60, 2 ** (attempt + 1)))
            except HTTPError as error:
                status = error.code
                retry_after = error.headers.get("Retry-After", "") if error.headers else ""
                error.close()
                if attempt + 1 == MAX_ATTEMPTS or (status != 429 and not 500 <= status < 600):
                    raise RuntimeError(f"chat completion failed with HTTP {status} at request {index}") from None
                delay = 2 ** (attempt + 1)
                if retry_after.isascii() and retry_after.isdecimal():
                    delay = max(delay, int(retry_after))
                pause(min(60, delay))
            except (URLError, TimeoutError):
                if attempt + 1 == MAX_ATTEMPTS:
                    raise RuntimeError(f"chat completion transport failed at request {index}") from None
                pause(min(60, 2 ** (attempt + 1)))
            except ValueError:
                raise RuntimeError(f"chat completion could not be decoded at request {index}") from None
        row = {**prompt.row, "text": text}
        if row.get("benchmark") == "code_update_arena":
            row["code"] = cua.extract_solution(text)
        else:
            row.update(
                empty=not text.strip(), new_tokens=output_tokens, truncated=choice.get("finish_reason") == "length"
            )
        journal.settle(
            index, (input_tokens, output_tokens, cached), prices.cost(input_tokens, output_tokens, cached), row
        )

    remaining = iter([index for index in range(len(prompts)) if index not in journal.output])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(complete, index) for index in islice(remaining, args.workers)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            pending.update(pool.submit(complete, index) for index in islice(remaining, len(done)))
    return [journal.output[index] for index in range(len(prompts))]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("estimate", "generate"))
    parser.add_argument("--provider", choices=("openai", "baseten"), default="openai")
    parser.add_argument("--endpoint", help="base URL for the OpenAI-compatible provider")
    parser.add_argument("--model", required=True)
    parser.add_argument("--key-env", help="override the provider's default API key variable")
    parser.add_argument("--cua-data", type=Path)
    parser.add_argument("--cua-reference", type=Path, help="scored JSONL supplying the previously scorable CUA IDs")
    parser.add_argument("--own-items", type=Path)
    parser.add_argument(
        "--own-seed", type=int, default=0, help="evaluation seed label for the selected own-eval slice"
    )
    parser.add_argument(
        "--fresh-prompts", type=Path, help="frozen fresh-item prompts.jsonl, one sample each at the own-eval cap"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=DEFAULT_WORKERS)
    parser.add_argument("--requests-per-minute", type=int, help="pace request starts to a provider's quota")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--reasoning-tokens", type=int, default=0, help="extra output budget for hosted reasoning")
    parser.add_argument("--prices", nargs=3, type=float, metavar=("INPUT", "CACHED", "OUTPUT"), required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--no-store", action="store_true", help="send store=false when supported by the endpoint")
    parser.add_argument(
        "--allow-over-estimate",
        action="store_true",
        help="skip the worst-case preflight check; the journal still refuses any attempt that would exceed --budget",
    )
    parser.add_argument(
        "--extra-body",
        type=json.loads,
        help="JSON object merged into every request body, e.g. chat_template_kwargs to turn thinking off",
    )
    args = parser.parse_args(argv)
    if args.extra_body is not None and (not isinstance(args.extra_body, dict) or CORE_FIELDS & args.extra_body.keys()):
        parser.error(f"--extra-body must be a JSON object that leaves {sorted(CORE_FIELDS)} alone")
    if args.requests_per_minute is not None and args.requests_per_minute <= 0:
        parser.error("--requests-per-minute must be positive")
    if args.provider == "baseten":
        if args.endpoint and args.endpoint.rstrip("/") != BASETEN_ENDPOINT:
            parser.error("Baseten requests must use the Baseten Model APIs endpoint")
        args.endpoint = BASETEN_ENDPOINT
        args.key_env = args.key_env or "BASETEN_API_KEY"
    else:
        if not args.endpoint:
            parser.error("--endpoint is required for the OpenAI-compatible provider")
        args.key_env = args.key_env or "OPENAI_API_KEY"
    if bool(args.cua_data) != bool(args.cua_reference) or not (args.cua_data or args.own_items or args.fresh_prompts):
        parser.error("provide --cua-data and --cua-reference together, --own-items, --fresh-prompts, or any of them")
    if not all(math.isfinite(value) and value >= 0 for value in (*args.prices, args.temperature, args.budget)):
        parser.error("prices, temperature and budget must be nonnegative and finite")
    if args.prices[1] > args.prices[0] or args.reasoning_tokens < 0 or not args.budget:
        parser.error(
            "cached price must not exceed input price, reasoning tokens must be nonnegative and budget positive"
        )
    prices = Prices(*args.prices)
    prompts = []
    if args.cua_data:
        prompts.extend(
            cua_prompts(args.cua_data, args.cua_reference, cua.DEFAULT_MAX_NEW_TOKENS + args.reasoning_tokens)
        )
    if args.own_items:
        prompts.extend(own_prompts(args.own_items, DEFAULT_MAX_NEW_TOKENS + args.reasoning_tokens, args.own_seed))
    if args.fresh_prompts:
        prompts.extend(fresh_prompts(args.fresh_prompts, DEFAULT_MAX_NEW_TOKENS + args.reasoning_tokens))
    estimate = sum(prices.cost(prompt.input_bound, prompt.tokens) for prompt in prompts)
    sys.stdout.write(
        json.dumps({"model": args.model, "requests": len(prompts), "cap_estimate_usd": round(estimate, 8)}) + "\n"
    )
    sys.stdout.flush()
    if not prompts or (estimate > args.budget and not args.allow_over_estimate):
        parser.error("empty workload or preflight estimate exceeds --budget")
    if args.action == "estimate":
        return 0
    key = os.environ.get(args.key_env)
    if not key or args.out is None:
        parser.error("generate requires a populated --key-env and --out")
    configuration = [
        args.endpoint,
        args.model,
        args.temperature,
        args.no_store,
        args.prices,
        [vars(p) for p in prompts],
    ]
    if args.provider != "openai":
        configuration.append(args.provider)
    if args.extra_body:
        configuration.append(args.extra_body)
    fingerprint = hashlib.sha256(json.dumps(configuration).encode("utf-8")).hexdigest()
    journal = Journal(args.out.with_suffix(".journal.jsonl"), fingerprint, args.budget)
    try:
        rows = generate(prompts, args, prices, key, journal)
        partial = args.out.with_suffix(".partial.jsonl")
        write_jsonl(partial, rows)
        partial.replace(args.out)
    except RuntimeError as error:
        sys.stderr.write(f"{error}\n")
        return 2
    finally:
        sys.stdout.write(json.dumps(journal.summary()) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
