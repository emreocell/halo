"""Difficulty calibration: sample a hosted chat model on generated items and score the answers in the sandbox.

    python -m docs_over_priors.eval.calibration --items items.jsonl --temperature 0.7 --samples 4 --results res.jsonl

Talks to any OpenAI-compatible `/chat/completions` endpoint (default: the Mistral
API). The API key is read from the environment variable named by `--key-env` and
is never printed or written. Hosted models serve calibration only; reported
results come from served weights.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docs_over_priors.eval.breakdown import format_breakdown
from docs_over_priors.eval.run_eval import DEFAULT_MAX_NEW_TOKENS
from docs_over_priors.harness.scoring import score_response

DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "ministral-8b-2512"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 6
REQUEST_TIMEOUT_SECONDS = 180
MAX_ERROR_SHARE = 0.5


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.eval.calibration", description=__doc__)
    parser.add_argument("--items", type=Path, required=True, help="JSONL written by docs_over_priors.build")
    parser.add_argument("--results", type=Path, required=True, help="JSONL of per-item outcomes and answers")
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--samples", type=int, default=1, help="answers per item")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--key-env", default="MISTRAL_API_KEY", help="environment variable holding the API key")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--usd-per-million-tokens", type=float, default=0.15, help="for the printed cost estimate")
    return parser.parse_args(argv)


class ChatClient:
    def __init__(self, base_url: str, model: str, key: str, max_tokens: int):
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model, self._key, self._max_tokens = model, key, max_tokens

    def complete(self, messages: list[dict], temperature: float, samples: int) -> tuple[list[str], int, str]:
        """Return (answers, total tokens, error); the error is empty on success."""
        body = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self._max_tokens,
            "n": samples,
        }
        error = ""
        for attempt in range(MAX_ATTEMPTS):
            request = urllib.request.Request(
                self._url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                    payload = json.load(response)
                answers = [choice["message"]["content"] or "" for choice in payload["choices"]]
                return answers, int(payload.get("usage", {}).get("total_tokens", 0)), ""
            except urllib.error.HTTPError as failure:
                error = f"http {failure.code}"
                if failure.code not in RETRY_STATUSES:
                    break
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as failure:
                error = type(failure).__name__
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(2**attempt)
        return [], 0, error


def evaluate(client: ChatClient, item: dict, temperature: float, samples: int) -> dict:
    answers, tokens, error = client.complete(item["prompt"], temperature, samples)
    if not error and len(answers) != samples:
        # A short or long answer list would silently change the number of samples behind this item's rate.
        error = f"{len(answers)} answers for {samples} samples"
        answers = []
    results = [score_response(answer, item["shim_source"], item["tests"]) for answer in answers]
    meta = item["meta"]
    return {
        "id": item["id"],
        "family": item["family"],
        "difficulty": meta["difficulty"],
        "control": item["control"],
        "family_seen": meta["family_seen"],
        "layout": meta["layout"],
        "band": meta["band"],
        "outcomes": [result.passed for result in results],
        "statuses": [result.status for result in results],
        "details": [result.detail for result in results],
        "tokens": tokens,
        "error": error,
        "answers": answers,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    key = os.environ.get(args.key_env)
    if not key:
        sys.stderr.write(f"environment variable {args.key_env} is not set\n")
        return 2
    client = ChatClient(args.base_url, args.model, key, args.max_tokens)
    items = [json.loads(line) for line in args.items.read_text(encoding="utf-8").splitlines() if line.strip()]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(lambda item: evaluate(client, item, args.temperature, args.samples), items))
    args.results.parent.mkdir(parents=True, exist_ok=True)
    with args.results.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    scored = [row for row in rows if not row["error"]]
    tokens = sum(row["tokens"] for row in rows)
    sys.stdout.write(
        f"model={args.model} temperature={args.temperature} max_tokens={args.max_tokens} samples={args.samples} "
        f"items={len(items)} api_errors={len(rows) - len(scored)} tokens={tokens} "
        f"est_usd={tokens * args.usd_per_million_tokens / 1_000_000:.4f}\n{format_breakdown(scored)}\n"
    )
    failed = len(rows) - len(scored)
    if not scored or failed > MAX_ERROR_SHARE * len(rows):
        sys.stderr.write(f"calibration failed: {failed} of {len(rows)} items have no scored answers\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
