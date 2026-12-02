"""Peak memory telemetry from nvidia-smi."""

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Thread

MEMORY_QUERY = ("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
QUERY_TIMEOUT_SECONDS = 15


def _poll_memory(stop: Event, interval: float, check: bool, peaks: list[int], errors: list[str]) -> None:
    while not stop.is_set():
        try:
            result = subprocess.run(
                MEMORY_QUERY, capture_output=True, text=True, check=check, timeout=QUERY_TIMEOUT_SECONDS
            )
            values = result.stdout.split()
            if values or check:
                peaks.append(max(int(value) for value in values))
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            errors.append(f"{type(error).__name__}: {error}")
            return
        stop.wait(interval)


@contextmanager
def measure_gpu_memory(interval: float, *, check: bool = False) -> Iterator[tuple[list[int], list[str]]]:
    """Collect the maximum across GPUs per poll in MiB, plus any query error."""
    peaks: list[int] = []
    errors: list[str] = []
    stop = Event()
    sampler = Thread(target=_poll_memory, args=(stop, interval, check, peaks, errors), daemon=True)
    sampler.start()
    try:
        yield peaks, errors
    finally:
        stop.set()
        sampler.join()
