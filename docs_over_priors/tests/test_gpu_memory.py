import subprocess
from threading import Event

import pytest

from docs_over_priors.modal import gpu_memory


def test_sampler_stops_and_collects_peaks_when_the_work_raises(monkeypatch):
    polled = Event()
    worker_finished = Event()

    def run(query, *, capture_output, text, check, timeout):
        assert query == ("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
        assert capture_output and text and check and timeout == 15
        polled.set()
        assert worker_finished.wait(5)
        return subprocess.CompletedProcess(query, 0, "12\n34\n")

    monkeypatch.setattr(gpu_memory.subprocess, "run", run)
    with (
        pytest.raises(RuntimeError, match="work failed"),
        gpu_memory.measure_gpu_memory(60, check=True) as (
            peaks,
            errors,
        ),
    ):
        assert polled.wait(5)
        worker_finished.set()
        raise RuntimeError("work failed")
    assert peaks == [34]
    assert errors == []


def test_sampler_records_a_query_failure(monkeypatch):
    polled = Event()

    def run(*args, **kwargs):
        polled.set()
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(gpu_memory.subprocess, "run", run)
    with gpu_memory.measure_gpu_memory(60) as (peaks, errors):
        assert polled.wait(5)
    assert peaks == []
    assert errors == ["FileNotFoundError: nvidia-smi"]
