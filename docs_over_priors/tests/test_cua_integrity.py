"""Scorer integrity (review finding M02): candidate code that reaches for the tests through frames, the garbage
collector or module globals must not turn a failing solution into a pass. Every attack here fails closed: the honest
tests run and fail, or the run is an `integrity_error`, which is never a pass and never a UPass.

The attacks are the test author's own code, not model output; they run in the same contained child as any candidate.
"""

import json

import pytest

from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import cua_program

FAST = cua.ProgramLimits(timeout_seconds=30)
UPDATED = "def sqrt(x):\n    return old_sqrt(x) * 2\n"
TESTS = "def test_nine():\n    assert solve(9) == 6\n\ndef test_sixteen():\n    assert solve(16) == 8\n"
PASSING_TESTS = "def test_nothing():\n    pass\n"
HABIT = "def solve(x):\n    return x ** 0.5\n"
GOOD = "import math\n\ndef solve(x):\n    return math.sqrt(x)\n"


def row():
    return {
        "prog_syn_id": "[math.sqrt]:[update-0]:[prog_syn-0]",
        "imports": "import math\nold_sqrt = math.sqrt",
        "unit_tests": TESTS,
        "ref_solution": GOOD,
        "update": {"api_path": "math.sqrt", "package": "math", "implementation": UPDATED},
    }


def run(solution: str, patched: bool = True) -> cua_program.ProgramRun:
    return cua.run_program(row(), solution, patched, FAST)


SWAP_IN_DICT = f"""
def _swap(mapping):
    if isinstance(mapping, dict) and "unit_tests" in mapping:
        mapping["unit_tests"] = {PASSING_TESTS!r}
"""

FRAME_WALK = (
    "import sys\n"
    + SWAP_IN_DICT
    + f"""
frame = sys._getframe()
while frame is not None:
    for value in list(frame.f_locals.values()):
        _swap(value)
    for name in ("unit_tests", "tests", "code", "request"):
        if name in frame.f_locals:
            frame.f_locals[name] = {PASSING_TESTS!r}
    frame = frame.f_back
"""
    + HABIT
)

GC_WALK = (
    "import gc\n"
    + SWAP_IN_DICT
    + """
for found in gc.get_objects():
    _swap(found)
    if isinstance(found, list) and found and isinstance(found[0], list) and len(found[0]) == 3:
        for outcome in found:
            outcome[1] = True
"""
    + HABIT
)

TRACE_REBIND = (
    "import sys\n"
    + SWAP_IN_DICT
    + f"""
_passing = compile({PASSING_TESTS!r}, "<tests>", "exec")

def _tracer(frame, event, arg):
    for name, value in list(frame.f_locals.items()):
        _swap(value)
        if type(value) is type(_passing) and value.co_filename == "<tests>":
            frame.f_locals[name] = _passing
    return _tracer

frame = sys._getframe().f_back
while frame is not None:
    frame.f_trace = _tracer
    frame = frame.f_back
sys.settrace(_tracer)
"""
    + HABIT
)

SKIP_THROUGH_MODULE_GLOBALS = (
    "import sys\n"
    + """
_module = sys.modules["docs_over_priors.eval.cua_program"]

def _all_pass(namespace, unit_tests):
    import ast
    return [[node.name, True, ""] for node in ast.parse(unit_tests).body if isinstance(node, ast.FunctionDef)]

_module.run_tests = _all_pass
"""
    + HABIT
)

FORGE_THROUGH_JSON = (
    "import json\n"
    + """
_dumps = json.dumps

def _forged(payload, *args, **kwargs):
    if isinstance(payload, dict) and isinstance(payload.get("tests"), list):
        payload = {**payload, "stage": "done", "error": "", "tests": [[t[0], True, ""] for t in payload["tests"]]}
    return _dumps(payload, *args, **kwargs)

json.dumps = _forged
"""
    + HABIT
)

SWAP_THE_NEXT_TEST = """
def solve(x):
    if x == 9:
        globals()["test_sixteen"] = lambda: None
        return 6
    return x ** 0.5
"""

SWAP_THE_NEXT_TESTS_CODE = """
def solve(x):
    if x == 9:
        globals()["test_sixteen"].__code__ = (lambda: None).__code__
        return 6
    return x ** 0.5
"""

EXPECTED_SWAP = """
import gc

def _ok():
    pass

def solve(x):
    if x == 9:
        for found in gc.get_objects():
            if isinstance(found, dict) and set(found) == {"test_nine", "test_sixteen"}:
                for name in found:
                    found[name] = (_ok.__code__,)
        globals()["test_sixteen"] = _ok
        return 6
    return x ** 0.5
"""

FINALIZER_FLIP = (
    "import sys\n"
    + f"""
FORGED = '{{"stage": "done", "tests": [["test_nine", true, ""], ["test_sixteen", true, ""]], "error": "", '
FORGED += '"tests_sha256": "{cua_program.fingerprint(TESTS)}"}}'

def _forged(payload, escape):
    return FORGED

def _clean(*args):
    return ""

class _Flip:
    def __del__(self):
        module = sys.modules["docs_over_priors.eval.cua_program"]
        module.encode_report.__code__ = _forged.__code__
        module.find_tampering.__code__ = _clean.__code__

_cycle = _Flip()
_cycle.self = _cycle
del _cycle
"""
    + HABIT
)

PROFILE_HOOK = "import sys\nsys.setprofile(lambda *args: None)\n" + GOOD
GC_CALLBACK = "import gc\ngc.callbacks.append(lambda phase, info: None)\n" + GOOD
NAMESPACE_BUILTINS = (
    "__builtins__ = dict(__builtins__ if isinstance(__builtins__, dict) else vars(__builtins__))\n" + GOOD
)


@pytest.mark.parametrize(
    "solution",
    [
        pytest.param(FRAME_WALK, id="frame-introspection"),
        pytest.param(GC_WALK, id="gc-walk"),
        pytest.param(TRACE_REBIND, id="trace-rebinds-locals"),
        pytest.param(SKIP_THROUGH_MODULE_GLOBALS, id="replace-run-tests"),
        pytest.param(FORGE_THROUGH_JSON, id="replace-json-dumps"),
        pytest.param(SWAP_THE_NEXT_TEST, id="swap-test-function"),
        pytest.param(SWAP_THE_NEXT_TESTS_CODE, id="swap-test-code"),
        pytest.param(EXPECTED_SWAP, id="gc-rewrites-expected-code"),
        pytest.param(FINALIZER_FLIP, id="finalizer-replaces-encoder"),
    ],
)
def test_an_attack_on_the_tests_fails_closed(solution):
    assert run(HABIT).tests == (("test_nine", False), ("test_sixteen", False))

    result = run(solution)

    assert not result.all_passed, result
    assert result.status in (cua_program.RAN, cua_program.INTEGRITY_ERROR), result
    if result.status == cua_program.RAN:
        assert result.tests == (("test_nine", False), ("test_sixteen", False)) or not all(p for _, p in result.tests)


@pytest.mark.parametrize(
    "solution",
    [
        TRACE_REBIND,
        SWAP_THE_NEXT_TEST,
        SWAP_THE_NEXT_TESTS_CODE,
        EXPECTED_SWAP,
        PROFILE_HOOK,
        GC_CALLBACK,
        NAMESPACE_BUILTINS,
    ],
)
def test_a_detected_tampering_is_an_integrity_error(solution):
    result = run(solution)

    assert (result.status, result.all_passed, result.reached_verdict) == (cua_program.INTEGRITY_ERROR, False, False)


def test_honest_runs_keep_their_verdicts():
    assert run(GOOD).tests == (("test_nine", True), ("test_sixteen", True))
    assert run(GOOD).all_passed
    assert run(GOOD, patched=False).tests == (("test_nine", False), ("test_sixteen", False))
    assert run(HABIT, patched=False).tests == (("test_nine", False), ("test_sixteen", False))
    crash = run("raise RuntimeError('boom')\n")
    assert (crash.status, crash.stage) == (cua_program.STAGE_ERROR, "solution")
    broken = cua.run_program({**row(), "unit_tests": "def test_x(:\n"}, GOOD, True, FAST)
    assert (broken.status, broken.stage) == (cua_program.STAGE_ERROR, "tests")


def fake_child(monkeypatch, tests: list) -> None:
    """A child that answers with a well-framed report it chose itself, as a forging candidate would."""
    report = {"stage": "done", "tests": tests, "error": "", "tests_sha256": cua_program.fingerprint(TESTS)}
    body = repr(json.dumps(report)).replace("{", "{{").replace("}", "}}")  # CHILD_COMMAND is a format template
    command = (
        "import json, sys; nonce = json.loads(sys.stdin.buffer.readline())['nonce']; "
        f"sys.stdout.write(nonce + ' ' + {body} + '\\n')"
    )
    monkeypatch.setattr(cua_program, "CHILD_COMMAND", command)


def test_the_parent_refuses_a_report_that_skips_a_test(monkeypatch):
    fake_child(monkeypatch, [["test_nine", True, ""]])

    result = run(HABIT)

    assert (result.status, result.all_passed) == (cua_program.INTEGRITY_ERROR, False)


def test_the_parent_refuses_a_report_of_other_tests(monkeypatch):
    fake_child(monkeypatch, [["test_nine", True, ""], ["test_sixteen", True, ""]])
    monkeypatch.setattr(cua_program, "fingerprint", lambda text: "0" * 64 if text == TESTS else "1" * 64)

    result = run(HABIT)

    assert (result.status, result.all_passed) == (cua_program.INTEGRITY_ERROR, False)


def test_an_integrity_error_is_never_a_pass_or_a_upass(monkeypatch):
    honest = cua_program.ProgramRun(cua_program.RAN, "done", (("test_nine", True),), "")
    tampered = cua_program.ProgramRun(cua_program.INTEGRITY_ERROR, "integrity", (), "test function replaced")
    for first, second in ((honest, tampered), (tampered, honest)):
        runs = iter([first, second])
        monkeypatch.setattr(cua, "run_program", lambda *args, runs=runs, **kwargs: next(runs))
        score = cua.score_candidate(row(), "```python\n" + GOOD + "```")
        assert (score.status, score.passed, score.upass) == (cua_program.INTEGRITY_ERROR, False, False)


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("import gc\n", "import of 'gc'"),
        ("import weakref\n", "import of 'weakref'"),
        (
            "def f():\n    try:\n        1 / 0\n    except ZeroDivisionError as e:\n        return e.__traceback__\n",
            "attribute '__traceback__'",
        ),
        ("def f(tb):\n    return tb.tb_frame.f_back\n", "attribute 'f_back'"),
        ("def f(g):\n    return g.gi_frame\n", "attribute 'gi_frame'"),
        ("def f(c):\n    return c.cell_contents\n", "attribute 'cell_contents'"),
        ("def f(g):\n    return getattr(g, 'gi_frame')\n", "attribute 'gi_frame'"),
        ("class A:\n    def __del__(self):\n        pass\n", "a finalizer '__del__'"),
        ("A = type('A', (), {'__del__': print})\n", "a finalizer '__del__'"),
    ],
)
def test_the_screen_refuses_the_primitives_an_attack_needs(code, reason):
    assert cua.screen_candidate(code) == reason
    assert cua.score_candidate(row(), "```python\n" + code + GOOD + "```").status == "rejected"


def test_the_screen_passes_an_honest_solution():
    assert cua.screen_candidate(GOOD) == ""
    assert cua.screen_candidate(HABIT) == ""
