"""Retry transient Hugging Face Hub network failures while a submitted job keeps running."""

import sys
from collections.abc import Callable
from time import monotonic, sleep

import httpx2
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError, OfflineModeIsEnabled

TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
# httpx2 errors do not derive from OSError, so a connection reset surfaces as httpx2.ConnectError or ReadError.
TRANSIENT_TRANSPORT_ERRORS = (httpx2.TimeoutException, httpx2.NetworkError, httpx2.RemoteProtocolError)
RETRY_BUDGET_SECONDS = 600
FIRST_DELAY_SECONDS = 5
MAX_DELAY_SECONDS = 60


class HubUnreachableError(Exception):
    """The Hub stayed unreachable for the whole retry budget."""


def is_transient(error: BaseException) -> bool:
    """Whether a retry can succeed: a network failure, a timeout or a 408/429/5xx from the Hub."""
    if isinstance(error, HfHubHTTPError):
        return error.response is not None and error.response.status_code in TRANSIENT_STATUS_CODES
    if isinstance(error, OfflineModeIsEnabled):
        return False
    if isinstance(error, (*TRANSIENT_TRANSPORT_ERRORS, ConnectionError, TimeoutError)):
        return True
    # hf_hub_download reports a failed lookup as LocalEntryNotFoundError and chains the real cause.
    return isinstance(error, LocalEntryNotFoundError) and error.__cause__ is not None and is_transient(error.__cause__)


def retry_transient[T](operation: Callable[[], T], *, action: str, stage: str, job_id: str) -> T:
    """Call `operation`, retrying transient failures with exponential backoff for up to RETRY_BUDGET_SECONDS.

    Raises HubUnreachableError once the budget is spent and re-raises any other error unchanged.
    """
    started = monotonic()
    delay = FIRST_DELAY_SECONDS
    attempt = 0
    while True:
        try:
            return operation()
        except Exception as error:
            if not is_transient(error):
                raise
            attempt += 1
            elapsed = monotonic() - started
            reattach = f"python -m docs_over_priors.hf_jobs {stage} --job-id {job_id}"
            if elapsed + delay > RETRY_BUDGET_SECONDS:
                raise HubUnreachableError(
                    f"Hugging Face Hub unreachable for {elapsed:.0f}s while {action} ({type(error).__name__}: {error}). "
                    f"Job {job_id} is unaffected; reattach later with `{reattach}`"
                ) from error
            sys.stderr.write(
                f"Transient Hub failure while {action} for job {job_id} ({type(error).__name__}: {error}); "
                f"retry {attempt} in {delay}s. Reattach later with `{reattach}`\n"
            )
            sleep(delay)
            delay = min(2 * delay, MAX_DELAY_SECONDS)
