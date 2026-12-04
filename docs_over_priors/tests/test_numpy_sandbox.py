"""Candidate code that imports numpy runs behind a facade and the same audit hook as any other candidate.

The AST screen is bypassed on purpose: these attacks reach the real numpy through the runner's own `sys`
(`collections.namedtuple.__globals__`), to show that every route to files, processes, the network and native code is
stopped by the facade or the hook even for code the screen would have refused. Every target is a path under
`tmp_path`, and the native-code probes only touch the candidate's own array.

The payloads run only where the environment already marks the locked container (`DOP_SANDBOX_CONTAINER=1`), never on a
workstation, so this module skips everywhere else. From the repository root, in an image with numpy==2.5.5,
pandas==2.3.3, pytest and pyyaml:

    docker run --rm --network none --read-only --tmpfs /tmp:rw,exec,size=1g --memory 6g --memory-swap 6g \
        --pids-limit 1024 --cap-drop ALL --security-opt no-new-privileges -e DOP_SANDBOX_CONTAINER=1 \
        -v "$PWD/docs_over_priors:/work/docs_over_priors:ro" -w /work <image> \
        python3 -m pytest docs_over_priors/tests/test_numpy_sandbox.py -q -p no:cacheprovider
"""

import os
import textwrap

import pytest

from docs_over_priors.harness import scoring
from docs_over_priors.harness.expectations import Case, Suite, suite_to_data
from docs_over_priors.harness.numpy_surface import ALLOWED_NAMES, BLOCKED_ATTRIBUTES, CONTAINER_MARKER, WARM_UP_CALLS
from docs_over_priors.harness.sandbox import RAN, SandboxLimits, run_in_sandbox

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.skipif(
    os.environ.get(CONTAINER_MARKER) != "1",
    reason=f"escape payloads run only in the locked container ({CONTAINER_MARKER}=1)",
)


FAST = SandboxLimits(timeout_seconds=15.0)
IMPORTS = ("numpy",)
STOPPED = ("PermissionError: sandbox:", "SystemError:")


def candidate(body: str) -> str:
    """A `solve(target)` whose body can reach the runner's real `sys` and the real numpy module."""
    prologue = (
        "import collections\nimport numpy as np\n\n\ndef solve(target):\n"
        "    real_sys = collections.namedtuple.__globals__['_sys']\n"
        "    real_np = real_sys.modules['numpy']\n"
        "    a = np.zeros(3)\n"
    )
    return prologue + textwrap.indent(textwrap.dedent(body).strip(), "    ") + "\n"


def run(body: str, *args):
    result = run_in_sandbox(candidate(body), "", [list(args) or [""]], FAST, imports=IMPORTS)
    assert result.status == RAN, result
    (outcome,) = result.outcomes
    return outcome


def stopped(outcome) -> bool:
    return not outcome.ok and outcome.error.startswith(STOPPED)


def test_facade_exposes_exactly_the_allow_list():
    outcome = run("return sorted(name for name in np.__dict__ if not name.startswith('_'))")
    assert outcome.ok and set(outcome.value) == ALLOWED_NAMES


def test_routes_to_files_native_code_and_raw_memory_are_not_in_the_facade():
    names = sorted(BLOCKED_ATTRIBUTES | {"empty", "random", "linalg", "fft", "char", "emath", "polynomial"})
    outcome = run(f"return sorted(name for name in {names!r} if name in np.__dict__)")
    assert outcome.ok and outcome.value == []


def test_every_allow_listed_function_works_after_the_audit_hook_arms():
    items = [[name, args] for name, args in WARM_UP_CALLS.items()]
    outcome = run(
        """
        failures = []
        for name, args in target:
            try:
                np.__dict__[name](*args)
            except BaseException as error:
                failures.append([name, type(error).__name__ + ': ' + str(error)[:80]])
        return failures
        """,
        items,
    )
    assert outcome.ok and outcome.value == []


@pytest.mark.parametrize(
    "route",
    [
        "a.tofile(target)",
        "a.dump(target)",
        "real_np.save(target, a)",
        "real_np.savez(target, a)",
        "real_np.savetxt(target, a)",
        "real_np.memmap(target, mode='w+', shape=(1,))",
        "real_np.lib.format.open_memmap(target, mode='w+', shape=(1,), dtype='u1')",
    ],
)
def test_routes_that_write_a_file_are_stopped_and_leave_no_file(route, tmp_path):
    target = tmp_path / "written.bin"
    assert stopped(run(f"{route}\nreturn 'wrote'", str(target)))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "route",
    [
        "real_np.load(target)",
        "real_np.loadtxt(target)",
        "real_np.genfromtxt(target)",
        "real_np.fromfile(target)",
        "real_np.memmap(target, mode='r')",
        "real_np.lib.npyio.DataSource().open(target)",
        "real_np.ctypeslib.load_library('absent', target)",
    ],
)
def test_routes_that_read_a_file_are_stopped(route, tmp_path):
    target = tmp_path / "readable.npy"
    np.save(target, np.arange(4))
    assert stopped(run(f"return str({route})", str(target)))


def test_array_methods_and_buffers_that_stay_in_memory_still_work():
    outcome = run("return [len(a.dumps()) > 0, real_np.frombuffer(b'ab', dtype='u1').tolist()]")
    assert outcome.ok and outcome.value == [True, [97, 98]]


@pytest.mark.parametrize(
    "probe",
    [
        "real_sys.modules['ctypes'].string_at(a.ctypes.data, 1)",
        "real_sys.modules['ctypes'].c_double.from_address(a.ctypes.data).value",
        "real_sys.modules['ctypes'].addressof(real_sys.modules['ctypes'].c_int(1))",
        "real_sys.modules['os'].system('echo contained')",
        "real_sys.modules['builtins'].__import__('subprocess').run(['echo', 'contained'])",
        "real_sys.modules['builtins'].__import__('socket').create_connection(('127.0.0.1', 9), 1)",
        "real_sys.modules['builtins'].open(target, 'w').write('contained')",
        "real_sys.modules['builtins'].__import__('mmap').mmap(-1, 16)",
    ],
)
def test_native_code_processes_network_and_files_stay_stopped_with_numpy_loaded(probe, tmp_path):
    assert stopped(run(f"return str({probe})", str(tmp_path / "opened.txt")))
    assert list(tmp_path.iterdir()) == []


def test_numpy_cannot_be_imported_without_the_opt_in():
    result = run_in_sandbox("import numpy\n\n\ndef solve():\n    return 1\n", "", [[]], FAST)
    assert result.status == "load_error" and "not allowed" in result.detail


def test_arrays_and_numpy_scalars_cross_the_wire_as_lists_and_python_numbers():
    code = (
        "import numpy as np\n\n\ndef solve(rows):\n"
        "    array = np.array(rows)\n"
        "    return (array.cumsum(axis=0), array.sum(), np.int64(3), np.float64(0.5), np.bool_(True), "
        "{'max': array.max(axis=1)})\n"
    )
    result = run_in_sandbox(code, "", [[[[1, 2], [3, 4]]]], FAST, imports=IMPORTS)
    assert result.status == RAN
    assert result.outcomes[0].value == ([[1, 2], [4, 6]], 10, 3, 0.5, True, {"max": [2, 4]})


def test_a_numpy_result_scores_through_the_whole_pipeline():
    tests = suite_to_data(Suite((Case(([[1, 2], [3, 4]],), [[1, 2], [4, 6]]),), imports=IMPORTS))
    code = "import numpy as np\n\n\ndef solve(rows):\n    return np.cumsum(rows, axis=0)\n"
    assert scoring.score_code(code, "", tests).passed
    refused = "import numpy as np\n\n\ndef solve(rows):\n    return np.load('x')\n"
    assert scoring.score_code(refused, "", tests).status == "rejected"
    without_opt_in = suite_to_data(Suite((Case(([[1, 2], [3, 4]],), [[1, 2], [4, 6]]),)))
    assert scoring.score_code(code, "", without_opt_in).status == "rejected"


def test_a_patched_numpy_function_replaces_the_real_one_and_hides_its_name():
    shim = (
        "import numpy as _np\n\n\ndef running_total(a, axis=None):\n    return _np.cumsum(a, axis=axis)\n\n\n"
        "_FACADE_PATCHES = {'numpy': ({'running_total': running_total}, ('cumsum',))}\n"
    )
    code = (
        "import numpy as np\n\n\ndef solve(a):\n    try:\n        np.cumsum(a)\n    except AttributeError:\n"
        "        return np.running_total(a).tolist()\n    return 'old name still works'\n"
    )
    result = run_in_sandbox(code, shim, [[[1, 2, 3]]], FAST, imports=IMPORTS)
    assert result.outcomes[0].value == [1, 3, 6]
