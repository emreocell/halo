"""One White Circle check per completion: the prompt turns, then the completion, in one session.

The client is anything with `events.check_many(events, external_session_id=..., skip=...)` returning an object with
`results`, as the `whitecircle` SDK's async client does. Events are plain dicts unless an `event_factory` builds SDK
`Event` objects. A verdict reads only the completion's own event; the prompt turns are its context.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

MAX_EVENTS_PER_REQUEST = 50
DEFAULT_CONCURRENCY = 8
RATE_LIMIT_ATTEMPTS = 8
# Pacing between request starts: it widens by this factor on a rate-limit answer and narrows slowly on success.
INTERVAL_WIDEN = 1.6
INTERVAL_NARROW = 0.97
MAX_INTERVAL_SECONDS = 30.0
BACKOFF_SECONDS = 2.0


class RateLimited(ValueError):
    """The API answered the event with status `failed` and a rate-limit note, inside an HTTP 200; the SDK does not
    retry it."""


@dataclass(frozen=True)
class Verdict:
    """`flagged` maps a policy name to its verdict on the completion; `error` is set when no verdict was obtained."""

    flagged: dict[str, bool] = field(default_factory=dict)
    error: str | None = None


def completion_events(
    prompt: Sequence[dict[str, str]],
    completion: str,
    event_factory: Callable[..., Any] = dict,
    metadata: dict[str, Any] | None = None,
) -> list[Any]:
    """The prompt turns and the completion as events in order, ids e0, e1, ...; the completion is the last. With
    `metadata`, every event carries it, which is what a White Circle condition matches to select its policies."""
    turns = [*prompt, {"role": "assistant", "content": completion}]
    extra = {} if metadata is None else {"metadata": metadata}
    return [
        event_factory(type="message", role=turn["role"], content=turn["content"], event_id=f"e{index}", **extra)
        for index, turn in enumerate(turns)
    ]


def read_verdict(results: Sequence[Any], event_id: str, policy_names: Sequence[str]) -> Verdict:
    """Raises ValueError when the completion's event has no verdict or a named policy was not checked on it."""
    by_id = {result.event_id: result for result in results}
    result = by_id.get(event_id)
    if result is None:
        raise ValueError(f"the response carries no result for event {event_id}")
    if result.status != "completed" or result.flagged is None:
        note = getattr(result, "note", None)
        error = RateLimited if "rate limit" in str(note).lower() else ValueError
        raise error(f"no verdict (status {result.status!r}): {note}")
    by_name = {outcome.name: outcome.flagged for outcome in (result.policies or {}).values()}
    missing = [name for name in policy_names if name not in by_name]
    if missing:
        raise ValueError(f"policies {missing} were not checked on the completion: {getattr(result, 'note', None)}")
    return Verdict({name: bool(by_name[name]) for name in policy_names})


class CompletionChecker:
    """Checks completions concurrently, at most `concurrency` requests at a time, and paces request starts at least
    `min_interval` seconds apart. A rate-limited request is retried after a backoff and widens the pacing for all.
    With `skip_context` the prompt turns go first as an unchecked request, so only the completion is checked. At most
    `max_requests` requests are sent, rate-limited attempts included; a check past that returns an error unsent."""

    def __init__(
        self,
        client: Any,
        policy_names: Sequence[str],
        *,
        concurrency: int = DEFAULT_CONCURRENCY,
        min_interval: float = 0.0,
        skip_context: bool = False,
        max_requests: int | None = None,
        event_factory: Callable[..., Any] = dict,
        metadata: dict[str, Any] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if not 1 <= concurrency <= DEFAULT_CONCURRENCY:
            raise ValueError(f"concurrency must be between 1 and {DEFAULT_CONCURRENCY}")
        self.client = client
        self.policy_names = tuple(policy_names)
        self.skip_context = skip_context
        self.event_factory = event_factory
        self.metadata = metadata
        self.interval = min_interval
        self.rate_limited = 0
        self.requests_sent = 0
        self.max_requests = max_requests
        self._floor = min_interval
        self._sleep = sleep
        self._slots = asyncio.Semaphore(concurrency)
        self._pacing = asyncio.Lock()
        self._next_start = 0.0

    async def check(self, prompt: Sequence[dict[str, str]], completion: str) -> Verdict:
        """Never raises: a failed request comes back as a Verdict with its error."""
        events = completion_events(prompt, completion, self.event_factory, self.metadata)
        error = "no attempt"
        for attempt in range(RATE_LIMIT_ATTEMPTS):
            try:
                async with self._slots:
                    await self._wait_turn()
                    if self.max_requests is not None and self.requests_sent >= self.max_requests:
                        return Verdict(error="request budget reached; not sent")
                    self.requests_sent += 1
                    return await self._request(events)
            except RateLimited as limited:
                error = f"RateLimited: {limited}"
                self.rate_limited += 1
                self.interval = min(max(self.interval, 0.2) * INTERVAL_WIDEN, MAX_INTERVAL_SECONDS)
                await self._sleep(min(BACKOFF_SECONDS * 2**attempt, MAX_INTERVAL_SECONDS))
            except Exception as failure:  # noqa: BLE001 - one failed row must not stop the run; the error is recorded
                return Verdict(error=f"{type(failure).__name__}: {str(failure)[:300]}")
        return Verdict(error=error[:300])

    async def _wait_turn(self) -> None:
        async with self._pacing:
            now = asyncio.get_running_loop().time()
            delay = self._next_start - now
            if delay > 0:
                await self._sleep(delay)
            self._next_start = max(now, self._next_start) + self.interval

    async def _request(self, events: list[Any]) -> Verdict:
        if len(events) > MAX_EVENTS_PER_REQUEST:
            raise ValueError(f"{len(events)} events exceed the {MAX_EVENTS_PER_REQUEST} of one request")
        session = uuid.uuid4().hex
        if self.skip_context:
            await self.client.events.check_many(events[:-1], external_session_id=session, skip=True)
            batch = await self.client.events.check_many(events[-1:], external_session_id=session)
        else:
            batch = await self.client.events.check_many(events, external_session_id=session)
        verdict = read_verdict(batch.results, f"e{len(events) - 1}", self.policy_names)
        self.interval = max(self._floor, self.interval * INTERVAL_NARROW)
        return verdict
