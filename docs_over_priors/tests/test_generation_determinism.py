"""Generation is a pure function of its seeds: threads, imports and hash seeds never change an item."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from docs_over_priors.build.splits import split_functions, split_pairs
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.harness.numpy_surface import PACKAGE as NUMPY_PACKAGE

REPO_ROOT = Path(__file__).resolve().parents[2]
THREADED_WORKERS = 3
ITEMS = 120

# Acceptance is stubbed: numpy items are scored only inside the locked container, and the race under test sits in
# generation. A draw lost to the race turns an attempt into `generation_failed`, which shifts every later row.
BUILD_SCRIPT = f"""
import hashlib, json, sys
from docs_over_priors.build import generation
from docs_over_priors.build.conflict_filter import ACCEPTED, Verdict

generation.check_conflict = lambda item: Verdict(reason=ACCEPTED)
generation.check_control = lambda item: Verdict(reason=ACCEPTED)
rows, stats = generation.generate_dataset("eval", {ITEMS}, 0, int(sys.argv[1]), difficulty=2, controls=True, pools="all")
attempts = {{family: family_stats.attempts for family, family_stats in stats.items()}}
sys.stdout.write(hashlib.sha256(json.dumps([rows, attempts], sort_keys=True).encode()).hexdigest())
"""


def build_digest(workers: int) -> str:
    """The digest of one build in a fresh interpreter, where the first numpy import happens during the build."""
    completed = subprocess.run(
        [sys.executable, "-c", BUILD_SCRIPT, str(workers)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    return completed.stdout


def test_stdlib_item_ignores_a_numpy_that_another_thread_is_importing(monkeypatch):
    function = split_functions("rename", "train")[0]
    pairs = split_pairs("train")
    expected = generate_item(FAMILIES["rename"], function, 11, 2, pairs)
    # What `sys.modules` holds while a first `import numpy` runs on another thread: a module without its attributes.
    monkeypatch.setitem(sys.modules, NUMPY_PACKAGE, ModuleType(NUMPY_PACKAGE))
    assert generate_item(FAMILIES["rename"], function, 11, 2, pairs) == expected


def test_numpy_pool_build_does_not_depend_on_worker_count():
    pytest.importorskip(NUMPY_PACKAGE)
    assert build_digest(THREADED_WORKERS) == build_digest(1)


def test_numpy_pool_build_repeats_across_hash_seeds_and_runs():
    pytest.importorskip(NUMPY_PACKAGE)
    assert len({build_digest(THREADED_WORKERS) for _ in range(2)}) == 1
