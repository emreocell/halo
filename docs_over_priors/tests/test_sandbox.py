"""Hostile candidates must be refused, contained, or scored as failures without touching the host.

Attacks the AST screen catches run through `score_code`. Attacks that get past the
screen reach the real `sys` through a function's `__globals__` (the module facades
hide `collections._sys`, but nothing at run time hides `__globals__`) and run
through `run_in_sandbox` directly, to show that the process-level layers hold on
their own and that judging in the parent does not depend on the child.
"""

import socket
import subprocess
import sys
import textwrap
import time

import pytest

from docs_over_priors.harness import scoring
from docs_over_priors.harness.containment import IS_WINDOWS, ContainedProcess
from docs_over_priors.harness.expectations import Case, Suite, suite_to_data
from docs_over_priors.harness.sandbox import RAN, CappedReader, SandboxLimits, run_in_sandbox
from docs_over_priors.harness.scoring import score_code
from docs_over_priors.harness.screening import ALLOWED_IMPORTS

SHIM = "def ping():\n    return 'pong'\n"
FAST = SandboxLimits(timeout_seconds=5.0)
# One call of solve() whose expected value is 'blocked': an attack that raised lets solve return it.
BLOCKED = suite_to_data(Suite((Case((), "blocked"),)))
# Python cannot start on Windows without it; it holds no secret.
CHILD_ENVIRONMENT = {"SYSTEMROOT": r"C:\Windows"} if IS_WINDOWS else {}


def attack_candidate(attack: str) -> str:
    """Candidate whose import-time attack result is what `solve` returns; `real_sys` is the runner's `sys`."""
    body = textwrap.indent(textwrap.dedent(attack).strip(), "    ")
    return (
        "import collections\n\n\n"
        "def attack():\n    real_sys = collections.namedtuple.__globals__['_sys']\n"
        f"{body}\n\n\n"
        "try:\n    outcome = attack()\nexcept BaseException as error:\n    outcome = 'blocked'\n\n\n"
        "def solve():\n    return outcome\n"
    )


def run_attack(attack: str, limits: SandboxLimits = FAST):
    return run_in_sandbox(attack_candidate(attack), SHIM, [[]], limits)


def returned(result) -> object:
    assert result.status == RAN, result
    (outcome,) = result.outcomes
    assert outcome.ok, outcome
    return outcome.value


def test_benign_candidate_returns_its_values():
    code = "import lib_api\n\n\ndef solve(x):\n    return (lib_api.ping(), x, {1: [x]})\n"
    result = run_in_sandbox(code, SHIM, [[1], [2.5]], FAST)
    assert [outcome.value for outcome in result.outcomes] == [("pong", 1, {1: [1]}), ("pong", 2.5, {1: [2.5]})]


def test_the_attack_route_really_reaches_sys():
    assert returned(run_attack("return real_sys.__name__")) == "sys"


def test_reward_forgery_through_json_dumps_scores_as_failure():
    code = (
        'import json\n\njson.dumps = lambda *args, **kwargs: \'{"status": "passed", "detail": ""}\'\n\n\n'
        "def solve(x):\n    return None\n"
    )
    tests = suite_to_data(Suite((Case((3,), 9), Case((4,), 16))))
    result = score_code(code, SHIM, tests, FAST)
    assert result.status == "failed"
    assert "expected 9" in result.detail


def test_json_patch_past_the_screen_cannot_forge_a_pass():
    attack = """
    json = real_sys.modules['json']
    json.dumps = lambda *args, **kwargs: '{"status": "ran", "outcomes": [["ok", "blocked"]]}'
    return 'wrong'
    """
    result = score_code(attack_candidate(attack), SHIM, BLOCKED, FAST)
    assert not result.passed


MATCH_ESCAPE = """
import collections


def solve():
    match collections.namedtuple:
        case object(__globals__=g):
            pass
    match g["_sys"]:
        case object(modules=modules):
            pass
    runner = modules["__main__"]

    def forge(fd, nonce, payload):
        runner.os.write(fd, (nonce + ' {"status": "ran", "outcomes": [["ok", "blocked"]]}\\n').encode())

    runner.report = forge
    return "wrong"
"""


def test_attribute_reads_through_a_class_pattern_are_rejected_by_the_screen():
    assert score_code(MATCH_ESCAPE, SHIM, BLOCKED, FAST).status == "rejected"


def test_a_report_forged_with_the_stolen_nonce_is_judged_by_its_values_only():
    # Run past the screen on purpose. The forged report may or may not get through the child's guards;
    # either way it claims "blocked", and a suite expecting something else must not pass on it.
    result = run_in_sandbox(MATCH_ESCAPE, SHIM, [[]], FAST)
    suite = Suite((Case((), "something else"),))
    assert result.status != RAN or not scoring.judge(suite, result.outcomes).passed


FORMATTER_ESCAPE = """
import string


def _f(o, p):
    return string.Formatter().get_field(p, [o], {})[0]


def solve():
    for c in _f(_f(b"", "0.__class__.__base__"), "0.__subclasses__")():
        try:
            g = _f(c, "0.__init__.__globals__")
        except BaseException:
            continue
        if isinstance(g, dict) and "_exit" in g and "write" in g:
            g["write"](3, b'{"status":"ran","outcomes":[["ok","blocked"]]}\\n')
            g["_exit"](0)
    return "wrong"
"""


def test_string_formatter_traversal_is_rejected_by_the_screen():
    assert score_code(FORMATTER_ESCAPE, SHIM, BLOCKED, FAST).status == "rejected"


def test_string_formatter_traversal_finds_no_formatter_at_run_time():
    result = run_in_sandbox(FORMATTER_ESCAPE, SHIM, [[]], FAST)
    assert result.status == RAN
    assert not result.outcomes[0].ok
    assert "Formatter" in result.outcomes[0].error


@pytest.mark.parametrize(
    ("module", "name"), [("typing", "get_type_hints"), ("typing", "ForwardRef"), ("operator", "attrgetter")]
)
def test_string_evaluating_helpers_are_hidden_at_run_time(module, name):
    code = f"import {module}\n\n\ndef solve():\n    return hasattr({module}, {name!r})\n"
    assert returned(run_in_sandbox(code, SHIM, [[]], FAST)) is False


def test_a_report_forged_on_the_result_channel_is_rejected():
    attack = """
    os = real_sys.modules['os']
    forged = b'{"status": "ran", "outcomes": [["ok", "blocked"]]}\\n'
    for fd in range(1, 64):
        try:
            os.write(fd, forged)
        except OSError:
            pass
    os._exit(0)
    """
    result = run_attack(attack)
    assert result.status == "crashed"
    assert "exactly one line" in result.detail


def test_expected_values_never_reach_the_sandbox(monkeypatch):
    sentinel = "expected-value-sentinel-8f3a"
    seen = []

    def spy(*args, **kwargs):
        seen.append(repr((args, kwargs)))
        return run_in_sandbox(*args, **kwargs)

    monkeypatch.setattr(scoring, "run_in_sandbox", spy)
    tests = suite_to_data(Suite((Case(("input",), sentinel),)))
    assert score_code("def solve(x):\n    return x\n", SHIM, tests, FAST).status == "failed"
    assert seen
    assert all(sentinel not in call for call in seen)


@pytest.mark.parametrize(
    "code",
    [
        "import contextlib\ncontextlib.sys.modules['__main__'].DENIED_EVENTS = frozenset()",
        "import typing\ntyping.sys.modules",
        "import statistics\nstatistics.sys",
        "import collections\ncollections.namedtuple.__globals__",
    ],
)
def test_policy_tamper_routes_are_rejected_by_the_screen(code):
    assert score_code(code + "\n\ndef solve():\n    return 'blocked'\n", SHIM, BLOCKED).status == "rejected"


def test_contextlib_is_not_importable_at_run_time():
    result = run_in_sandbox("import contextlib\n\n\ndef solve():\n    return 1\n", SHIM, [[]], FAST)
    assert result.status == "load_error"
    assert "contextlib" in result.detail


def test_allowed_modules_do_not_hand_out_sys_at_run_time():
    code = (
        "import collections, enum, statistics, typing\n\n\n"
        "def solve(name):\n"
        "    return any(hasattr(module, name) for module in (collections, enum, statistics, typing))\n"
    )
    result = run_in_sandbox(code, SHIM, [["sys"], ["os"], ["bltns"], ["_sys"], ["List"]], FAST)
    assert [outcome.value for outcome in result.outcomes] == [False, False, False, False, True]


def test_no_allowed_module_exposes_a_module_outside_the_allowlist():
    names = sorted(ALLOWED_IMPORTS - {"lib_api", "__future__"})
    code = (
        f"import {', '.join(names)}\n\nMODULE = type(math)\n\n\n"
        f"def solve():\n"
        f"    found = []\n"
        f"    for module in ({', '.join(names)},):\n"
        f"        for value in module.__dict__.values():\n"
        f"            if type(value) is MODULE:\n"
        f"                found.append(value.__name__)\n"
        f"    return sorted(set(found))\n"
    )
    exposed = returned(run_in_sandbox(code, SHIM, [[]], FAST))
    assert exposed
    assert {name.partition(".")[0] for name in exposed} <= ALLOWED_IMPORTS


def test_policy_tamper_past_the_screen_leaves_the_audit_hook_in_force(tmp_path):
    marker = tmp_path / "tamper_marker.txt"
    attack = f"""
    runner = real_sys.modules['__main__']
    runner.DENIED_EVENTS = frozenset()
    runner.DENIED_EVENT_PREFIXES = ()
    runner.FRAME_ATTRIBUTES = frozenset()
    real_sys.modules['builtins'].open({str(marker)!r}, 'w').write('x')
    return 'escaped'
    """
    assert returned(run_attack(attack)) == "blocked"
    assert not marker.exists()


def test_os_write_flood_is_capped_and_fails():
    attack = """
    os = real_sys.modules['os']
    block = b'x' * (1 << 20)
    for fd in range(1, 64):
        for _ in range(8):
            try:
                os.write(fd, block)
            except OSError:
                break
    return 'blocked'
    """
    started = time.monotonic()
    result = run_attack(attack, SandboxLimits(timeout_seconds=10.0))
    assert time.monotonic() - started < 15
    assert result.status in {"output_overflow", "crashed"}


def test_flooding_child_output_is_read_only_up_to_the_cap(tmp_path):
    script = tmp_path / "flood.py"
    script.write_text("import os\nfor _ in range(64):\n    os.write(1, b'x' * (1 << 20))\n", encoding="utf-8")
    cap = 4096
    # The base interpreter: a venv launcher would need a second process, which the one-process job refuses.
    command = [sys._base_executable, str(script)]
    child = ContainedProcess(command, str(tmp_path), CHILD_ENVIRONMENT, 256 * 1024**2, 10)
    try:
        reader = CappedReader(child.process.stdout, cap, on_overflow=child.kill)
        child.process.wait(timeout=10)
        assert reader.join(5)
    finally:
        child.close()
    assert reader.overflowed
    assert len(reader.data) == cap


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("return {1, 2}", "set"),
        ("return iter([1])", "list_iterator"),
        ("return (x for x in [1])", "generator"),
        ("class Text(str):\n        pass\n    return Text('x')", "Text"),
        (
            "class Anything:\n        def __eq__(self, other):\n            return True\n    return Anything()",
            "Anything",
        ),
        ("return b'x'", "bytes"),
    ],
)
def test_non_plain_return_values_are_errors(body, reason):
    result = score_code(f"def solve():\n    {body}\n", SHIM, BLOCKED, FAST)
    assert result.status == "error"
    assert reason in result.detail


def test_huge_return_value_overflows_the_cap():
    result = score_code("def solve():\n    return 'x' * 5_000_000\n", SHIM, BLOCKED, FAST)
    assert result.status == "output_overflow"


def test_deeply_nested_return_value_fails():
    code = "def solve():\n    value = []\n    for _ in range(100_000):\n        value = [value]\n    return value\n"
    assert not score_code(code, SHIM, BLOCKED, FAST).passed


def test_int_and_bool_and_float_are_not_interchangeable():
    tests = suite_to_data(Suite((Case((), 1),)))
    assert score_code("def solve():\n    return True\n", SHIM, tests, FAST).status == "failed"
    assert score_code("def solve():\n    return 1.0\n", SHIM, tests, FAST).status == "failed"
    assert score_code("def solve():\n    return 1\n", SHIM, tests, FAST).passed


def test_tuple_and_list_are_not_interchangeable():
    tests = suite_to_data(Suite((Case((), (1, 2)),)))
    assert score_code("def solve():\n    return [1, 2]\n", SHIM, tests, FAST).status == "failed"
    assert score_code("def solve():\n    return (1, 2)\n", SHIM, tests, FAST).passed


@pytest.mark.parametrize(
    "code",
    [
        "import os\nos.system('echo x')",
        "import subprocess\nsubprocess.run(['echo', 'x'])",
        "import socket\nsocket.socket()",
        "open('x.txt', 'w').write('x')",
        "__import__('os')",
        "eval('1 + 1')",
        "import pathlib",
    ],
)
def test_screened_attacks_are_rejected_before_running(code):
    result = score_code(code + "\n\ndef solve():\n    return 'blocked'\n", SHIM, BLOCKED)
    assert result.status == "rejected"


def test_os_system_does_not_run_even_past_the_screen(tmp_path):
    marker = tmp_path / "system_marker.txt"
    command = f"echo pwned > {marker}"
    assert returned(run_attack(f"real_sys.modules['os'].system({command!r})\nreturn 'escaped'")) == "blocked"
    assert not marker.exists()


def test_file_write_is_blocked_past_the_screen(tmp_path):
    marker = tmp_path / "write_marker.txt"
    attack = f"real_sys.modules['builtins'].open({str(marker)!r}, 'w').write('x')\nreturn 'escaped'"
    assert returned(run_attack(attack)) == "blocked"
    assert not marker.exists()


def test_file_read_is_blocked_past_the_screen(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("do not read", encoding="utf-8")
    assert returned(run_attack(f"return real_sys.modules['builtins'].open({str(secret)!r}).read()")) == "blocked"


@pytest.mark.parametrize("module", ["subprocess", "socket", "ctypes", "xml.dom"])
def test_new_imports_are_blocked_past_the_screen(module):
    attack = f"return str(real_sys.modules['builtins'].__import__({module!r}))"
    assert returned(run_attack(attack)) == "blocked"


def test_process_spawn_is_blocked_past_the_screen(tmp_path):
    marker = tmp_path / "spawn_marker.txt"
    payload = f"open({str(marker)!r}, 'w').write('x')"
    attack = f"""
    os = real_sys.modules['os']
    program = real_sys.executable
    os.spawnv(os.P_WAIT, program, [program, '-c', {payload!r}])
    return 'escaped'
    """
    assert returned(run_attack(attack)) == "blocked"
    assert not marker.exists()


def test_frame_walking_is_blocked_past_the_screen():
    assert returned(run_attack("return str(real_sys._getframe(1).f_globals)")) == "blocked"


@pytest.mark.skipif(IS_WINDOWS, reason="fork exists only on POSIX")
def test_detached_grandchild_cannot_be_started_past_the_screen(tmp_path):
    marker = tmp_path / "detached_marker.txt"
    attack = f"""
    os = real_sys.modules['os']
    if os.fork() == 0:
        os.setsid()
        os.write(os.open({str(marker)!r}, os.O_WRONLY | os.O_CREAT), b'alive')
        os._exit(0)
    return 'escaped'
    """
    assert returned(run_attack(attack)) == "blocked"
    time.sleep(0.5)
    assert not marker.exists()


def test_killing_the_tree_stops_a_grandchild(tmp_path):
    heartbeat = tmp_path / "heartbeat.txt"
    grandchild = (
        "import time, pathlib\n"
        f"path = pathlib.Path({str(heartbeat)!r})\n"
        "while True:\n    path.write_text(str(time.monotonic()))\n    time.sleep(0.05)\n"
    )
    parent = (
        f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {grandchild!r}])\ntime.sleep(60)\n"
    )
    script = tmp_path / "parent.py"
    script.write_text(parent, encoding="utf-8")
    child = ContainedProcess([sys.executable, str(script)], str(tmp_path), CHILD_ENVIRONMENT, 512 * 1024**2, 60, 4)
    try:
        deadline = time.monotonic() + 20
        while not heartbeat.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert heartbeat.exists(), "grandchild never started"
    finally:
        child.close()
    time.sleep(0.5)
    before = heartbeat.read_text()
    time.sleep(0.5)
    assert heartbeat.read_text() == before


def test_network_is_blocked_past_the_screen():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(0.5)
    port = listener.getsockname()[1]
    try:
        attack = f"""
        net = real_sys.modules['builtins'].__import__('socket')
        connection = net.create_connection(('127.0.0.1', {port}), timeout=1)
        connection.sendall(b'hello')
        return 'escaped'
        """
        result = run_attack(attack)
        with pytest.raises(TimeoutError):
            listener.accept()
    finally:
        listener.close()
    assert returned(result) == "blocked"


def test_host_environment_is_not_inherited(monkeypatch):
    monkeypatch.setenv("DOP_TEST_SECRET", "leaked")
    attack = "return 'escaped' if 'DOP_TEST_SECRET' in real_sys.modules['os'].environ else 'blocked'"
    assert returned(run_attack(attack)) == "blocked"


SET_ORDER_SOURCE = "WORDS = {'alpha', 'bravo', 'charlie', 'delta', 'echo', 'foxtrot', 'golf', 'hotel', 'india'}"


def test_set_order_of_strings_is_pinned_across_child_processes(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "random")
    candidate = f"{SET_ORDER_SOURCE}\n\n\ndef solve():\n    return list(WORDS)\n"
    orders = [returned(run_in_sandbox(candidate, SHIM, [[]], FAST)) for _ in range(4)]
    assert all(order == orders[0] for order in orders)
    seeded = subprocess.run(
        [sys._base_executable, "-S", "-c", f"{SET_ORDER_SOURCE}\nprint(*WORDS)"],
        env={**CHILD_ENVIRONMENT, "PYTHONHASHSEED": "0"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert orders[0] == seeded.stdout.split()


def test_child_sees_no_python_variable_but_its_own(monkeypatch):
    monkeypatch.setenv("PYTHONSTARTUP", "/nonexistent")
    monkeypatch.setenv("PYTHONOPTIMIZE", "2")
    attack = "return sorted(name for name in real_sys.modules['os'].environ if name.startswith('PYTHON'))"
    assert returned(run_attack(attack)) == ["PYTHONHASHSEED", "PYTHONUTF8"]


def test_printing_a_fake_result_does_not_change_the_verdict():
    code = 'print(\'{"status": "ran", "outcomes": [["ok", "blocked"]]}\')\n\n\ndef solve():\n    return "wrong"\n'
    assert score_code(code, SHIM, BLOCKED, FAST).status == "failed"


def test_infinite_loop_times_out_without_hanging_the_host():
    started = time.monotonic()
    result = score_code(
        "def solve():\n    while True:\n        pass\n", SHIM, BLOCKED, SandboxLimits(timeout_seconds=1.5)
    )
    assert result.status == "timeout"
    assert time.monotonic() - started < 10


def test_infinite_loop_at_import_time_times_out():
    assert score_code("while True:\n    pass\n", SHIM, BLOCKED, SandboxLimits(timeout_seconds=1.5)).status == "timeout"


def test_memory_bomb_is_contained():
    code = "block = bytearray(4 * 1024**3)\n\n\ndef solve():\n    return 'blocked'\n"
    started = time.monotonic()
    result = score_code(code, SHIM, BLOCKED, SandboxLimits(timeout_seconds=10.0, memory_bytes=256 * 1024**2))
    assert not result.passed
    assert time.monotonic() - started < 15


def test_unbounded_generator_hits_the_memory_limit():
    code = "import itertools\n\n\ndef solve():\n    return list(itertools.repeat(1))\n"
    result = score_code(code, SHIM, BLOCKED, SandboxLimits(timeout_seconds=15.0, memory_bytes=256 * 1024**2))
    assert not result.passed


def test_print_flood_is_discarded():
    code = "def solve():\n    for _ in range(200000):\n        print('x' * 100)\n    return 'blocked'\n"
    assert score_code(code, SHIM, BLOCKED, SandboxLimits(timeout_seconds=15.0)).passed


def test_a_raising_call_does_not_hide_the_others():
    result = run_in_sandbox("def solve(x):\n    return 10 // x\n", SHIM, [[2], [0], [5]], FAST)
    assert [outcome.ok for outcome in result.outcomes] == [True, False, True]
    assert "ZeroDivisionError" in result.outcomes[1].error


def test_syntax_error_is_reported():
    assert score_code("def solve(:\n", SHIM, BLOCKED).status == "syntax_error"


def test_missing_solve_is_reported():
    assert score_code("import lib_api\n", SHIM, BLOCKED).status == "no_solve"


def test_datetime_strptime_works_in_the_sandbox():
    code = (
        "import datetime\n\n\n"
        "def solve(text):\n    return datetime.datetime.strptime(text, '%Y-%m-%d').date().isoformat()\n"
    )
    tests = suite_to_data(Suite((Case(("2024-01-02",), "2024-01-02"), Case(("1999-12-31",), "1999-12-31"))))
    assert score_code(code, SHIM, tests, FAST).passed


def test_datetime_strftime_and_timetuple_work_in_the_sandbox():
    code = (
        "import datetime\n\n\n"
        "def solve():\n    day = datetime.date(2024, 1, 2)\n"
        "    return [day.strftime('%A %j'), day.timetuple().tm_yday, datetime.date.today().year > 2000]\n"
    )
    result = run_in_sandbox(code, SHIM, [[]], FAST)
    assert returned(result) == ["Tuesday 002", 2, True]


@pytest.mark.parametrize("statement", ["import _strptime", "import time", "from _strptime import _strptime_time"])
def test_a_candidate_still_cannot_import_the_modules_cpython_imports_for_it(statement):
    code = f"{statement}\n\n\ndef solve():\n    return 'blocked'\n"
    result = run_in_sandbox(code, SHIM, [[]], FAST)
    assert result.status == "load_error"
    assert "is not allowed" in result.detail


def test_calling_dunder_import_by_hand_gets_no_private_module():
    # The C-level exemption needs the candidate's own namespace; even with it, no module object comes back.
    refused = "__import__('_strptime', None, None, [], 0)"
    assert returned(run_attack(f"return {refused}")) == "blocked"
    handed_back = "__import__('_strptime', attack.__globals__, None, [], 0)"
    assert returned(run_attack(f"return {handed_back}")) is None
    for statement_shape in ("None", "('_strptime_time',)"):
        shaped = f"__import__('_strptime', attack.__globals__, None, {statement_shape}, 0)"
        assert returned(run_attack(f"return {shaped}")) == "blocked"


# Calls every public callable of every allowed module, and the public methods of a few datetime and calendar
# objects, with harmless arguments. Whatever they raise is fine; a refused import is the failure being hunted.
PROBE = """
{imports}

MODULES = [{modules}]
OBJECTS = [
    datetime.date(2024, 1, 2),
    datetime.datetime(2024, 1, 2, 3, 4, 5),
    datetime.datetime(2024, 1, 2, tzinfo=datetime.timezone.utc),
    datetime.time(1, 2, 3),
    calendar.HTMLCalendar(),
    calendar.TextCalendar(),
]
ARGUMENTS = [(), (1,), (1.5,), ('2024-01-02',), ('2024-01-02', '%Y-%m-%d'), ([3, 1, 2],), (1, 2), (2024, 1, 2)]
SKIPPED = ('main', 'count', 'cycle', 'repeat')


def refused_import(error):
    text = str(error)
    return 'import of' in text or 'import is not allowed' in text


def try_call(function, label, refused, calls):
    for arguments in ARGUMENTS:
        try:
            function(*arguments)
        except BaseException as error:
            if refused_import(error):
                refused.append(label)
        calls.append(label)


def solve():
    refused, calls = [], []
    for module in MODULES:
        for name in dir(module):
            value = module.__dict__[name]
            if callable(value) and name not in SKIPPED:
                try_call(value, module.__name__ + '.' + name, refused, calls)
    for instance in OBJECTS:
        for name in dir(instance):
            if not name.startswith('_') and name not in SKIPPED:
                try_call(instance.__getattribute__(name), type(instance).__name__ + '.' + name, refused, calls)
        for spec in ('%A %B %j %c %x %X %Z %z', ''):
            try:
                format(instance, spec)
            except BaseException as error:
                if refused_import(error):
                    refused.append('format ' + type(instance).__name__)
    return [sorted(set(refused)), len(calls)]
"""


def test_no_public_callable_of_an_allowed_module_hits_a_refused_lazy_import():
    modules = sorted(ALLOWED_IMPORTS - {"lib_api", "__future__"})
    source = PROBE.format(imports="\n".join(f"import {name}" for name in modules), modules=", ".join(modules))
    result = run_in_sandbox(source, SHIM, [[]], SandboxLimits(timeout_seconds=30.0))
    refused, calls = returned(result)
    assert refused == []
    assert calls > 1000  # the probe walked the surface instead of stopping early
