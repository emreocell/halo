"""Completions from any OpenAI-compatible chat endpoint, through the hosted evaluation's resumable client."""

import hashlib
import json
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen

from docs_over_priors.eval.hf_generation import Completion
from docs_over_priors.eval.hosted import MAX_WORKERS, Journal, Prices, Prompt, generate

FREE = Prices(0.0, 0.0, 0.0)
NO_BUDGET = float("inf")


class EndpointGenerator:
    """Generator protocol over a chat endpoint.

    Every call is journalled under `journal_dir` by a fingerprint of its configuration, so a run that dies resumes
    with the answers it already holds. The endpoint chooses its own sampling noise: `seed` only labels the call.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float,
        max_new_tokens: int,
        reasoning_tokens: int,
        key: str,
        workers: int,
        journal_dir: Path,
        *,
        request: Callable = urlopen,
    ):
        self._args = Namespace(
            endpoint=base_url, model=model, temperature=temperature, no_store=False, workers=min(workers, MAX_WORKERS)
        )
        self._max_new_tokens, self._reasoning_tokens = max_new_tokens, reasoning_tokens
        self._key, self._journal_dir, self._request = key, journal_dir, request
        self._summary = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def __call__(self, prompts: list[list[dict]], seed: int, max_new_tokens: int | None = None) -> list[Completion]:
        tokens = (max_new_tokens or self._max_new_tokens) + self._reasoning_tokens
        batch = [Prompt(messages, tokens, {"seed": seed, "index": index}) for index, messages in enumerate(prompts)]
        args = self._args
        fingerprint = hashlib.sha256(
            json.dumps([args.endpoint, args.model, args.temperature, tokens, seed, prompts]).encode("utf-8")
        ).hexdigest()
        journal = Journal(self._journal_dir / f"{fingerprint[:20]}.journal.jsonl", fingerprint, NO_BUDGET)
        rows = generate(batch, args, FREE, self._key, journal, request=self._request)
        summary = journal.summary()
        for name in self._summary:
            self._summary[name] += summary[name]
        return [Completion(row["text"], row["new_tokens"], row["truncated"]) for row in rows]

    def describe(self) -> dict:
        args = self._args
        return {
            "endpoint": args.endpoint,
            "model": args.model,
            "max_completion_tokens": self._max_new_tokens + self._reasoning_tokens,
            **self._summary,
        }
