"""Scored code never sees a credential and cannot forge another candidate's result: the children's allow-listed
environments, the reachability check, one sandbox user per child (no fork, no survivor, no reach into a sibling), the
sandbox service and its authenticated replies, and the HF Jobs phases that keep the token out of scoring.

Every credential value here is a fake sentinel; a real key never enters a test. Tests marked `needs_root` run the
uid-pool behaviour for real and are skipped elsewhere; `python -m docs_over_priors.harness.isolation_check` runs them
in a locked root container.
"""

import contextlib
import importlib
import importlib.util
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from docs_over_priors.eval import cua_program
from docs_over_priors.harness import containment, sandbox, sandbox_service, sandbox_users
from docs_over_priors.harness.containment import (
    IS_WINDOWS,
    SERVICE_ENV,
    WORKDIR_PLACEHOLDER,
    ContainedProcess,
    ProcessOutput,
    connect_service,
    decode_service_request,
    encode_service_reply,
    encode_service_request,
    exchange,
    run_local_process,
)
from docs_over_priors.harness.environment import (
    build_untrusted_environment,
    credential_files,
    drop_credentials,
    find_reachable_credentials,
    find_readable_files,
    is_credential,
    verify_credentials_unreachable,
)
from docs_over_priors.harness.isolation_check import NO_FORK_PROGRAM, NUMERIC_PROGRAM
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER, THREAD_ENVIRONMENT
from docs_over_priors.harness.sandbox import RAN, run_in_sandbox
from docs_over_priors.harness.sandbox_users import (
    DEFAULT_UID_BASE,
    UID_BASE_ENV,
    UidPool,
    find_uid_processes,
    kill_uid_processes,
    pool_uids,
)
from docs_over_priors.hf_jobs.local_stages import stage_environment
from docs_over_priors.tests.test_sandbox import FAST, SHIM, attack_candidate, returned, run_attack

SENTINEL = "test-fixture-not-a-real-key"
PARENT_CREDENTIALS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "OPENAI_API_KEY",
    "DOP_TEST_SECRET",
)
# Python coerces the C locale to C.UTF-8 in its own environment at startup (PEP 538); the parent passes no locale.
INTERPRETER_ADDED = {"LC_CTYPE"}
IS_ROOT = not IS_WINDOWS and os.geteuid() == 0
needs_root = pytest.mark.skipif(not IS_ROOT, reason="a child runs as another user only from root (isolation_check)")
CHILD_LIMITS = {
    "memory_bytes": 1 << 30,
    "cpu_seconds": 30,
    "timeout_seconds": 30.0,
    "max_stdout_bytes": 4096,
    "max_stderr_bytes": 4096,
}


@pytest.fixture
def parent_credentials(monkeypatch):
    for name in PARENT_CREDENTIALS:
        monkeypatch.setenv(name, SENTINEL)
    monkeypatch.setenv("HF_HOME", "/cache/hf")
    monkeypatch.setenv("AWS_REGION", "us-east-1")


@pytest.fixture
def credential_free_environ(monkeypatch):
    """Code under test drops credential variables from os.environ; unset this process's own first, so a test only ever
    removes what it set and monkeypatch restores everything."""
    for name in [name for name in os.environ if is_credential(name)]:
        monkeypatch.delenv(name)


@pytest.fixture
def pool_when_root(monkeypatch):
    """Score children as pool users when the tests run as root, as HF Jobs does: root is exempt from RLIMIT_NPROC."""
    if IS_ROOT:
        monkeypatch.setenv(UID_BASE_ENV, str(DEFAULT_UID_BASE))
    monkeypatch.delenv(SERVICE_ENV, raising=False)


def assert_no_credential(seen: dict) -> None:
    assert SENTINEL not in seen.values()
    assert not [name for name in seen if is_credential(name) or name.upper().startswith(("HF_", "AWS_", "MODAL_"))]


# --- the sandbox child ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("imports", [(), ("numpy",)])
def test_a_candidate_reading_os_environ_sees_no_credential_of_the_parent(monkeypatch, parent_credentials, imports):
    """The candidate reaches the runner's real `os` past every Python guard and reads the whole environment."""
    monkeypatch.setenv(CONTAINER_MARKER, "1")
    attack = "return dict(real_sys.modules['os'].environ)"
    seen = returned(run_in_sandbox(attack_candidate(attack), SHIM, [[]], FAST, imports=imports))
    assert_no_credential(seen)
    assert set(seen) - INTERPRETER_ADDED == set(sandbox.child_environment(numpy=bool(imports)))


def test_the_sandbox_child_environment_is_its_allow_list(parent_credentials):
    platform = {"SYSTEMROOT"} if IS_WINDOWS else set()
    assert sandbox.CHILD_ENVIRONMENT == {"PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}
    assert set(sandbox.child_environment()) == {"PYTHONHASHSEED", "PYTHONUTF8"} | platform
    numpy = sandbox.child_environment(numpy=True)
    assert set(numpy) == {"PYTHONHASHSEED", "PYTHONUTF8", *THREAD_ENVIRONMENT} | platform
    assert all(numpy[name] == value for name, value in THREAD_ENVIRONMENT.items())


def test_the_cua_child_environment_is_its_allow_list(monkeypatch, parent_credentials, tmp_path):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/lib")
    child = cua_program.child_environment(str(tmp_path))
    fixed = {"PYTHONHASHSEED", "PYTHONUTF8", "TMPDIR", "TEMP", "TMP", "CUDA_VISIBLE_DEVICES", *THREAD_ENVIRONMENT}
    assert set(child) == fixed | ({"SYSTEMROOT"} if IS_WINDOWS else {"LD_LIBRARY_PATH"})
    assert_no_credential(child)


def test_the_evaluator_parent_of_every_sandbox_child_inherits_no_credential(tmp_path, parent_credentials, monkeypatch):
    """A candidate could read its parent's environment through /proc/<ppid>/environ, so the stage environment the
    evaluator starts with holds no credential of any service, not just no HF_TOKEN."""
    monkeypatch.setenv("HF_HUB_ENABLE_HF_TRANSFER", "1")
    env = stage_environment(tmp_path)
    assert SENTINEL not in env.values() and not set(PARENT_CREDENTIALS) & set(env)
    assert env["HF_HUB_ENABLE_HF_TRANSFER"] == "1" and env["HF_HOME"] == str(tmp_path / "hf")  # settings still pass


CUA_ENVIRONMENT_PROGRAM = {
    "imports": "import os\n",
    "implementation": "def ping():\n    return 'pong'\n",
    "patched": False,
    "api_path": "",
    "solution": "SEEN = dict(os.environ)\n",
    "unit_tests": (
        "def test_the_program_reads_its_environment():\n    assert SEEN['PYTHONHASHSEED'] == '0'\n\n\n"
        f"def test_no_credential_value():\n    assert {SENTINEL!r} not in SEEN.values()\n\n\n"
        f"def test_no_credential_name():\n    assert not set(SEEN) & {set(PARENT_CREDENTIALS)!r}\n"
    ),
}


def test_a_code_update_arena_program_reading_os_environ_sees_no_credential(parent_credentials):
    """CodeUpdateArena programs import freely and run with no audit hook, so their environment is all that keeps a
    credential out of reach."""
    run = cua_program.run_program(
        CUA_ENVIRONMENT_PROGRAM, cua_program.ProgramLimits(30.0), None, max_result_bytes=1 << 16
    )
    assert run.status == RAN and run.all_passed, run
    assert [name for name, _ in run.tests] == [
        "test_the_program_reads_its_environment",
        "test_no_credential_value",
        "test_no_credential_name",
    ]


# --- the credential policy ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "credential"),
    [
        ("HF_TOKEN", True),
        ("HUGGING_FACE_HUB_TOKEN", True),
        ("HF_TOKEN_PATH", True),
        ("OPENAI_API_KEY", True),
        ("AWS_SECRET_ACCESS_KEY", True),
        ("AWS_REGION", True),
        ("MODAL_TOKEN_ID", True),
        ("GH_TOKEN", True),
        ("DB_PASSWORD", True),
        ("GOOGLE_APPLICATION_CREDENTIALS", True),
        ("hf_token", True),
        ("HF_HUB_DISABLE_IMPLICIT_TOKEN", False),
        ("GPG_KEY", False),  # the release-signing fingerprint the official Python images set
        ("gpg_key", False),
        ("GPG_KEY_ID", True),
        ("AWS_OFI_NCCL_VERSION", False),  # a plugin version in the public Halo image's environment
        ("AWS_OFI_NCCL_TOKEN", True),
        ("HF_HOME", False),
        ("TOKENIZERS_PARALLELISM", False),
        ("PYTHONHASHSEED", False),
        ("PATH", False),
        ("DOP_SANDBOX_CONTAINER", False),
    ],
)
def test_credential_names(name, credential):
    assert is_credential(name) is credential


def test_an_untrusted_environment_takes_only_its_allow_list(parent_credentials, monkeypatch):
    built = build_untrusted_environment({"PYTHONUTF8": "1"}, inherited=("PATH", "NOT_SET_ANYWHERE"))
    assert built == {"PYTHONUTF8": "1", "PATH": os.environ["PATH"]}
    monkeypatch.setenv("GPG_KEY", "7169605F62C751356D054A26A821E680E5FA6305")
    assert build_untrusted_environment({}, inherited=("GPG_KEY",))["GPG_KEY"].startswith("7169")
    for fixed, inherited in (({"HF_HOME": "/x"}, ()), ({}, ("AWS_REGION",)), ({"SOME_TOKEN": "x"}, ())):
        with pytest.raises(ValueError, match="may not carry"):
            build_untrusted_environment(fixed, inherited)


def test_dropping_credentials_keeps_every_setting():
    environ = {
        "HF_TOKEN": SENTINEL,
        "AWS_REGION": "x",
        "HF_HOME": "/h",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "A": "b",
    }
    assert drop_credentials(environ) == ("HF_TOKEN", "AWS_REGION")
    assert environ == {"HF_HOME": "/h", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "A": "b"}


def fake_proc(root: Path, blocks: dict[str, bytes | None]) -> Path:
    """A /proc stand-in: a None block is an environment this process may not read."""
    (root / "self").mkdir(parents=True)
    for pid, block in blocks.items():
        (root / pid).mkdir()
        if block is None:
            (root / pid / "environ").mkdir()  # reading a directory fails like reading a protected block
        else:
            (root / pid / "environ").write_bytes(block)
    return root


def test_a_readable_credential_is_found_by_name_and_its_value_is_never_reported(tmp_path):
    proc = fake_proc(
        tmp_path,
        {
            "1": f"PATH=/bin\0HF_TOKEN={SENTINEL}\0".encode(),
            "17": None,
            "23": f"HOME=/root\0AWS_SECRET_ACCESS_KEY={SENTINEL}\0HF_HUB_DISABLE_IMPLICIT_TOKEN=1\0".encode(),
        },
    )
    assert find_reachable_credentials(proc) == [("1", "HF_TOKEN"), ("23", "AWS_SECRET_ACCESS_KEY")]
    with pytest.raises(RuntimeError, match=r"HF_TOKEN in /proc/1/environ") as raised:
        verify_credentials_unreachable(proc, files=())
    assert SENTINEL not in str(raised.value)


def test_the_check_passes_when_only_unreadable_blocks_hold_credentials(tmp_path):
    verify_credentials_unreachable(fake_proc(tmp_path, {"1": None, "9": b"PATH=/bin\0GPG_KEY=7169\0"}), files=())
    with pytest.raises(RuntimeError, match="missing"):
        verify_credentials_unreachable(tmp_path / "nothing", files=())


def test_the_credential_files_are_the_home_stores_and_the_hub_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    names = {path.relative_to(tmp_path).as_posix() for path in credential_files(tmp_path)}
    assert {".cache/huggingface/token", ".git-credentials", ".netrc", "hf/token"} <= names


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX modes")
def test_a_readable_credential_file_is_reported_by_path_only(tmp_path):
    proc = fake_proc(tmp_path / "proc", {"1": b"PATH=/bin\0"})
    netrc, missing = tmp_path / ".netrc", tmp_path / ".git-credentials"
    netrc.write_text(f"machine huggingface.co password {SENTINEL}\n", encoding="utf-8")
    assert find_readable_files([netrc, missing]) == [str(netrc)]
    with pytest.raises(RuntimeError, match=r"\.netrc") as raised:
        verify_credentials_unreachable(proc, files=[netrc, missing])
    assert SENTINEL not in str(raised.value)


@needs_root
def test_a_credential_file_only_root_can_read_is_out_of_the_sandbox_users_reach():
    with tempfile.TemporaryDirectory() as home:
        os.chmod(home, 0o755)
        token, netrc = Path(home, "token"), Path(home, ".netrc")
        token.write_text(SENTINEL, encoding="utf-8")
        netrc.write_text(SENTINEL, encoding="utf-8")
        token.chmod(0o600)
        netrc.chmod(0o644)
        # Asked of the kernel as the sandbox user: root itself reads both.
        assert find_readable_files([token, netrc], DEFAULT_UID_BASE) == [str(netrc)]


# --- the sandbox service --------------------------------------------------------------------------------------------


def through_service(command, request, *, cwd, env, **limits) -> ProcessOutput:
    """`run_contained_process` over a connected socket pair, the service side on a thread: the unix socket of the real
    deployment without needing one."""
    client, server = socket.socketpair()
    errors = []

    def serve():
        try:
            sandbox_service.serve_connection(server, contextlib.nullcontext)
        except BaseException as error:  # reported to the test below
            errors.append(error)
        finally:
            server.close()

    thread = threading.Thread(target=serve)
    thread.start()
    try:
        return exchange(client, encode_service_request(command, request, cwd=cwd, env=env, limits=limits), limits)
    finally:
        client.close()
        thread.join(60)
        assert not errors, errors


def test_a_candidate_scored_through_the_service_gets_the_local_result(monkeypatch, parent_credentials):
    code = "import lib_api\n\n\ndef solve(x):\n    return (lib_api.ping(), x, {1: [x]})\n"
    local = run_in_sandbox(code, SHIM, [[1], [2.5]], FAST)
    monkeypatch.setattr(sandbox, "run_contained_process", through_service)
    remote = run_in_sandbox(code, SHIM, [[1], [2.5]], FAST)
    assert local.status == remote.status == RAN and remote.outcomes == local.outcomes
    assert_no_credential(returned(run_attack("return dict(real_sys.modules['os'].environ)")))


def test_the_service_runs_a_program_in_a_working_directory_of_its_own(monkeypatch, parent_credentials):
    program = dict(CUA_ENVIRONMENT_PROGRAM)
    program["solution"] = (
        "import tempfile\nSEEN = dict(os.environ)\nHANDLE, PATH = tempfile.mkstemp()\nos.close(HANDLE)\n"
    )
    program["unit_tests"] += (
        "\n\ndef test_tmpdir_is_the_service_working_directory():\n"
        "    assert os.path.samefile(SEEN['TMPDIR'], os.getcwd())\n"
        "    assert os.path.samefile(os.path.dirname(PATH), os.getcwd())\n"
    )
    monkeypatch.setattr(cua_program, "run_contained_process", through_service)
    run = cua_program.run_program(program, cua_program.ProgramLimits(30.0), None, max_result_bytes=1 << 16)
    assert run.status == RAN and run.all_passed and len(run.tests) == 4, run


def service_request(command: list[str], env: dict[str, str]) -> bytes:
    limits = dict.fromkeys(containment.LIMIT_NAMES, 1)
    return encode_service_request(command, b"{}\n", cwd="/work", env=env, limits=limits)


@pytest.mark.parametrize(
    ("command", "env", "message"),
    [
        (["/bin/sh", "-c", "true"], {}, "its own interpreter"),
        ([sys.executable, "-c", "pass"], {"HF_TOKEN": SENTINEL}, "may not carry HF_TOKEN"),
    ],
)
def test_the_service_refuses_a_foreign_program_and_a_credential(command, env, message):
    client, server = socket.socketpair()
    with client, server:
        client.sendall(service_request(command, env))
        client.shutdown(socket.SHUT_WR)
        with pytest.raises(ValueError, match=message):
            sandbox_service.serve_connection(server, contextlib.nullcontext)


def test_the_request_names_the_working_directory_only_by_placeholder():
    line = service_request([sys.executable], {"TMPDIR": "/work", "TEMP": "/work/sub", "OTHER": "x"})
    command, request, env, limits = decode_service_request(line)
    assert env == {"TMPDIR": WORKDIR_PLACEHOLDER, "TEMP": f"{WORKDIR_PLACEHOLDER}/sub", "OTHER": "x"}
    assert request == b"{}\n" and command == [sys.executable] and set(limits) == set(containment.LIMIT_NAMES)
    message = json.loads(line)
    message["limits"]["extra"] = 1
    with pytest.raises(ValueError, match="limits"):
        decode_service_request(json.dumps(message).encode())


def test_a_set_socket_sends_every_child_to_the_service(monkeypatch):
    calls = []
    output = ProcessOutput(b"out", b"", 0, "exited")

    def remote(address, command, request, *, cwd, env, limits):
        calls.append((address, command, cwd, env, limits))
        return output

    monkeypatch.setenv(SERVICE_ENV, "/run/dop-sandbox/sandbox.sock")
    monkeypatch.setattr(containment, "run_in_service", remote)
    monkeypatch.setattr(containment, "run_local_process", Mock(side_effect=AssertionError("ran locally")))
    limits = {
        "memory_bytes": 1,
        "cpu_seconds": 2,
        "timeout_seconds": 3.0,
        "max_stdout_bytes": 4,
        "max_stderr_bytes": 5,
    }
    assert containment.run_contained_process(["python"], b"r", cwd="/w", env={"A": "b"}, **limits) is output
    assert calls == [("/run/dop-sandbox/sandbox.sock", ["python"], "/w", {"A": "b"}, limits)]


def test_each_local_child_leases_a_user_of_its_own_from_the_pool(monkeypatch):
    leased, calls = [], []
    output = ProcessOutput(b"", b"", 0, "exited")

    class Pool:
        @contextlib.contextmanager
        def lease(self):
            leased.append(DEFAULT_UID_BASE + len(leased))
            yield leased[-1]

    monkeypatch.delenv(SERVICE_ENV, raising=False)
    monkeypatch.setenv(UID_BASE_ENV, str(DEFAULT_UID_BASE))
    monkeypatch.setattr(containment, "uid_pool", lambda base: Pool() if base == DEFAULT_UID_BASE else None)
    monkeypatch.setattr(containment, "run_local_process", lambda *args, **kwargs: calls.append(kwargs) or output)
    for _ in range(2):
        assert containment.run_contained_process(["python"], b"r", cwd="/w", env={}, **CHILD_LIMITS) is output
    assert [call["uid"] for call in calls] == [DEFAULT_UID_BASE, DEFAULT_UID_BASE + 1]


def test_a_dropped_child_owns_its_directory_and_has_no_other_group(monkeypatch, tmp_path):
    chowned, popen = [], Mock()
    monkeypatch.setattr(containment, "IS_WINDOWS", False)
    monkeypatch.setattr(
        containment.os, "chown", lambda path, uid, gid: chowned.append((path, uid, gid)), raising=False
    )
    monkeypatch.setattr(containment.subprocess, "Popen", popen)
    containment.ContainedProcess(["python"], str(tmp_path), {}, 1, 1, uid=DEFAULT_UID_BASE)
    assert chowned == [(str(tmp_path), DEFAULT_UID_BASE, DEFAULT_UID_BASE)]
    kwargs = popen.call_args.kwargs
    assert (kwargs["user"], kwargs["group"], kwargs["extra_groups"]) == (DEFAULT_UID_BASE, DEFAULT_UID_BASE, [])
    containment.ContainedProcess(["python"], str(tmp_path), {}, 1, 1)
    assert "user" not in popen.call_args.kwargs  # nothing changes for a child without a uid


def test_a_missing_service_fails_loud_instead_of_scoring_zero(tmp_path):
    limits = dict.fromkeys(containment.LIMIT_NAMES, 1)
    with pytest.raises(RuntimeError, match="sandbox service|unix sockets"):
        containment.run_in_service(str(tmp_path / "none.sock"), ["python"], b"", cwd="/w", env={}, limits=limits)


SERVICE_STATUS = "Name:\tpython\nNoNewPrivs:\t{nnp}\nCapEff:\t{caps:016x}\n"
SERVICE_CAPS = sum(1 << bit for bit in sandbox_service.SERVICE_CAPABILITIES.values())


@pytest.mark.parametrize(
    ("uid", "caps", "nnp", "interfaces", "message"),
    [
        (0, SERVICE_CAPS, 1, ["lo"], None),
        (65534, SERVICE_CAPS, 1, ["lo"], "as root"),
        (0, SERVICE_CAPS | 1 << 21, 1, ["lo"], "--cap-drop ALL"),  # CAP_SYS_ADMIN on top
        (0, SERVICE_CAPS & ~(1 << 5), 1, ["lo"], "--cap-drop ALL"),  # no CAP_KILL: survivors could not be killed
        (0, SERVICE_CAPS, 0, ["lo"], "no_new_privs"),
        (0, SERVICE_CAPS, 1, ["eth0", "lo"], "--network none"),
    ],
)
def test_the_service_refuses_to_start_unless_isolated(monkeypatch, tmp_path, uid, caps, nnp, interfaces, message):
    for name in interfaces:
        (tmp_path / "net" / name).mkdir(parents=True)
    status = tmp_path / "status"
    status.write_text(SERVICE_STATUS.format(nnp=nnp, caps=caps), encoding="utf-8")
    verified = []
    monkeypatch.setattr(sandbox_service, "verify_credentials_unreachable", lambda **kwargs: verified.append(kwargs))
    monkeypatch.setattr(os, "geteuid", lambda: uid, raising=False)
    if message is None:
        sandbox_service.verify_isolated(tmp_path / "net", status)
        assert verified == [{"uid": DEFAULT_UID_BASE}]  # credential files are checked as a sandbox user sees them
    else:
        with pytest.raises(RuntimeError, match=message):
            sandbox_service.verify_isolated(tmp_path / "net", status)


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX modes")
def test_the_service_refuses_a_socket_folder_a_sandbox_user_could_write(tmp_path):
    folder = tmp_path / "socket"
    folder.mkdir()
    folder.chmod(0o755)
    others = range(os.geteuid() + 1, os.geteuid() + 2)
    sandbox_service.verify_socket_folder(folder, others)
    with pytest.raises(RuntimeError, match="owner"):
        sandbox_service.verify_socket_folder(folder, range(os.geteuid(), os.geteuid() + 1))  # a pool user owns it
    folder.chmod(0o777)
    with pytest.raises(RuntimeError, match="mode 777"):
        sandbox_service.verify_socket_folder(folder, others)


# --- the service's replies are authenticated by the kernel -----------------------------------------------------------

FORGED_REPLY = encode_service_reply(ProcessOutput(b'nonce {"stage": "done", "tests": []}\n', b"", 0, "exited"))


@contextlib.contextmanager
def listener(reply: bytes):
    """A unix socket that answers every connection with `reply`, in a short /tmp path; yields (path, requests seen)."""
    seen = []
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "sandbox.sock")
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(path)
        server.listen(8)

        def answer():
            while True:
                try:
                    connection, _ = server.accept()
                except OSError:  # closed below
                    return
                with connection:
                    seen.append(containment.read_line(connection, 1 << 20))
                    with contextlib.suppress(OSError):
                        connection.sendall(reply)

        thread = threading.Thread(target=answer, daemon=True)
        thread.start()
        try:
            yield path, seen
        finally:
            server.shutdown(socket.SHUT_RDWR)
            server.close()
            thread.join(10)


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="peer credentials are Linux's")
def test_a_reply_from_any_user_but_the_services_is_rejected_before_the_request_leaves(monkeypatch):
    """A scored child that bound its own socket at the service's path could answer "every test passed" for every later
    candidate; the client believes only a listener the kernel shows to be the service's user."""
    request = {"command": [sys.executable], "request": b"{}\n", "cwd": "/w", "env": {}, "limits": CHILD_LIMITS}
    with listener(FORGED_REPLY) as (path, seen):
        monkeypatch.setattr(containment, "SERVICE_UID", os.geteuid() + 1)
        with pytest.raises(RuntimeError, match="not the service's uid"):
            containment.run_in_service(path, **request)
        with pytest.raises(ValueError, match="not the service's uid"):
            containment.wait_for_service(path, 5)
        # Same listener, same reply, now as the service's user: believed, so the check above is what refused it.
        monkeypatch.setattr(containment, "SERVICE_UID", os.geteuid())
        output = containment.run_in_service(path, **request)
    assert output.stdout.startswith(b"nonce ") and output.outcome == "exited"
    assert seen[:2] == [b"", b""] and seen[2].startswith(b'{"command"')  # nothing was sent to the impostor


IMPOSTOR = """
import socket, sys
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(sys.argv[1])
server.listen(1)
print("ready", flush=True)
connection, _ = server.accept()
connection.sendall(sys.argv[2].encode())
"""


@needs_root
def test_a_sandbox_user_listening_at_the_service_path_is_rejected():
    with tempfile.TemporaryDirectory() as folder:
        os.chmod(folder, 0o777)  # the folder the review found: any sandbox user could bind here
        path = os.path.join(folder, "sandbox.sock")
        impostor = subprocess.Popen(
            [sys.executable, "-I", "-c", IMPOSTOR, path, FORGED_REPLY.decode()],
            user=DEFAULT_UID_BASE,
            group=DEFAULT_UID_BASE,
            extra_groups=[],
            stdout=subprocess.PIPE,
        )
        try:
            assert impostor.stdout.readline() == b"ready\n"
            with pytest.raises(RuntimeError, match=f"uid {DEFAULT_UID_BASE}, not the service's uid 0"):
                containment.run_in_service(path, [sys.executable], b"{}\n", cwd="/w", env={}, limits=CHILD_LIMITS)
        finally:
            impostor.kill()
            impostor.wait()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="unix sockets")
def test_a_full_accept_queue_fails_loud_after_the_connect_timeout():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "s.sock")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server, contextlib.ExitStack() as held:
            server.bind(path)
            server.listen(0)  # never accepted
            with pytest.raises(TimeoutError, match="accept queue"):
                for _ in range(64):
                    held.enter_context(connect_service(path, 0.2))


# --- one sandbox user per child: no fork, no survivor, no reach into a sibling ---------------------------------------


@pytest.mark.skipif(IS_WINDOWS, reason="RLIMIT_NPROC is POSIX; Windows caps the Job Object's processes")
def test_a_scored_program_can_neither_fork_nor_start_a_thread(pool_when_root):
    """RLIMIT_NPROC 0 counts threads too: a process that cannot be made cannot outlive the child or keep a sibling's
    pipe."""
    run = cua_program.run_program(NO_FORK_PROGRAM, cua_program.ProgramLimits(30.0), None, max_result_bytes=1 << 16)
    assert run.status == RAN and run.all_passed and len(run.tests) == 3, run


@pytest.mark.skipif(
    IS_WINDOWS or importlib.util.find_spec("pandas") is None, reason="needs numpy and pandas in this interpreter"
)
def test_numpy_and_pandas_programs_still_pass_without_threads(pool_when_root):
    run = cua_program.run_program(NUMERIC_PROGRAM, cua_program.ProgramLimits(60.0), None, max_result_bytes=1 << 16)
    assert run.status == RAN and run.all_passed, run


def fake_status(proc: Path, pid: int, uid: int, state: str = "S") -> None:
    (proc / str(pid)).mkdir(parents=True)
    (proc / str(pid) / "status").write_text(
        f"Name:\tpython\nState:\t{state} (x)\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n", encoding="utf-8"
    )


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="SIGKILL and per-uid kills exist only on POSIX hosts")
def test_every_live_process_of_a_sandbox_user_is_killed(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    fake_status(proc, 10, 0)
    fake_status(proc, 11, DEFAULT_UID_BASE)  # left its process group with setsid
    fake_status(proc, 12, DEFAULT_UID_BASE + 1)  # another child's: not this one's to kill
    fake_status(proc, 13, DEFAULT_UID_BASE, state="Z")  # a zombie runs nothing
    (proc / "self").mkdir()
    killed = []

    def kill(pid, signal_number):
        killed.append(pid)
        (proc / str(pid) / "status").unlink()
        (proc / str(pid)).rmdir()

    assert find_uid_processes({DEFAULT_UID_BASE, DEFAULT_UID_BASE + 1}, proc) == [11, 12]
    kill_uid_processes((DEFAULT_UID_BASE,), proc, kill)
    assert killed == [11] and find_uid_processes((DEFAULT_UID_BASE,), proc) == []
    monkeypatch.setattr(sandbox_users, "KILL_WAIT_SECONDS", 0.1)
    with pytest.raises(RuntimeError, match=r"\[12\].*survive"):
        kill_uid_processes((DEFAULT_UID_BASE + 1,), proc, lambda pid, number: None)


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX users")
def test_the_uid_pool_needs_root_and_a_private_lock_folder(tmp_path):
    if not IS_ROOT:
        with pytest.raises(RuntimeError, match="needs root"):
            UidPool()
        return
    shared = tmp_path / "locks"
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    with pytest.raises(RuntimeError, match="only uid 0 can enter"):
        UidPool(lock_dir=shared)


@needs_root
def test_two_leases_never_share_a_user_and_a_released_one_returns(tmp_path):
    pool = UidPool(lock_dir=tmp_path / "locks")
    with pool.lease() as first, pool.lease() as second:
        assert first != second and {first, second} <= set(pool_uids())
    with pool.lease() as again:
        assert again == first


DETACH = """
import os, sys, time
if os.fork() == 0:
    os.setsid()
    print(os.getpid(), flush=True)
    time.sleep(120)
    os._exit(0)
time.sleep(0.5)
"""


def runs_code(pid: int) -> bool:
    """Whether `pid` exists and is not a zombie: an orphan's zombie waits for PID 1, which reaps nothing in a container
    without --init."""
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    return "\nState:\tZ" not in status and "\nState:\tX" not in status


@needs_root
def test_a_process_that_left_the_childs_group_dies_with_the_child(tmp_path):
    """No RLIMIT_NPROC here (the harness child sets that itself): this is the kill's own guarantee."""
    pool = UidPool(lock_dir=tmp_path / "locks")
    with pool.lease() as uid, tempfile.TemporaryDirectory() as workdir:
        output = run_local_process(
            [sys.executable, "-I", "-c", DETACH], b"", cwd=workdir, env={}, uid=uid, **CHILD_LIMITS
        )
        assert output.outcome == "exited", output
        escaped = int(output.stdout)
        assert find_uid_processes((uid,)) == []
    assert not runs_code(escaped)


REACH_SIBLING = """
import os, sys
for name, reach in (
    ("fds", lambda: os.listdir(f"/proc/{sys.argv[1]}/fd")),
    ("result pipe", lambda: os.close(os.open(f"/proc/{sys.argv[1]}/fd/1", os.O_WRONLY))),
):
    try:
        reach()
        print(name, "reached")
    except OSError as error:
        print(name, type(error).__name__)
"""


@needs_root
def test_a_child_cannot_open_the_result_pipe_of_another_child(tmp_path):
    """A child that could reach a sibling's fds through /proc (listing them, or taking one with pidfd_getfd or ptrace)
    could write that sibling's result line. The kernel grants that reach to the same user only; the pipe itself, made
    by root, is mode 0600, so even its own user cannot reopen it by path."""
    pool = UidPool(lock_dir=tmp_path / "locks")
    with (
        pool.lease() as victim_uid,
        pool.lease() as attacker_uid,
        tempfile.TemporaryDirectory() as victim_dir,
        tempfile.TemporaryDirectory() as attacker_dir,
    ):
        victim = ContainedProcess(
            [sys.executable, "-I", "-c", "import time; time.sleep(60)"], victim_dir, {}, 1 << 30, 60, uid=victim_uid
        )
        try:
            probe = [sys.executable, "-I", "-c", REACH_SIBLING, str(victim.process.pid)]
            other = run_local_process(probe, b"", cwd=attacker_dir, env={}, uid=attacker_uid, **CHILD_LIMITS)
            # The same probe as the victim's own user opens it, so the refusal above is the uid's doing.
            same = run_local_process(probe, b"", cwd=attacker_dir, env={}, uid=victim_uid, **CHILD_LIMITS)
        finally:
            victim.close()
    assert other.stdout == b"fds PermissionError\nresult pipe PermissionError\n"
    assert same.stdout == b"fds reached\nresult pipe PermissionError\n"


# --- HF Jobs: the token stays out of the scoring phase --------------------------------------------------------------


@pytest.fixture
def jobs(monkeypatch):
    """The HF Jobs worker and bootstrap, imported against a stand-in for huggingface_hub when it is not installed;
    every Hub call is replaced in the tests that use them."""
    if importlib.util.find_spec("huggingface_hub") is None:
        hub = types.ModuleType("huggingface_hub")
        hub.HfApi = hub.hf_hub_download = hub.snapshot_download = Mock()
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        for name in ("docs_over_priors.hf_jobs.worker", "docs_over_priors.hf_jobs.bootstrap"):
            # Recorded first, so monkeypatch removes the stand-in-bound module again afterwards.
            monkeypatch.setitem(sys.modules, name, None)
            del sys.modules[name]
    worker = importlib.import_module("docs_over_priors.hf_jobs.worker")
    bootstrap = importlib.import_module("docs_over_priors.hf_jobs.bootstrap")
    monkeypatch.setattr(worker.ctypes, "CDLL", Mock(return_value=SimpleNamespace(prctl=Mock(return_value=0))))
    monkeypatch.setattr(bootstrap.ctypes, "CDLL", Mock(return_value=SimpleNamespace(prctl=Mock(return_value=0))))
    return SimpleNamespace(worker=worker, bootstrap=bootstrap)


def eval_plan(jobs) -> dict:
    return {
        "model": jobs.worker.BASE_MODEL,
        "adapter": None,
        "adapter_label": None,
        "arguments": ["--n", "8"],
        "save_completions": False,
    }


def test_the_run_phase_scores_with_no_credential_in_its_environment(
    tmp_path, monkeypatch, jobs, credential_free_environ, parent_credentials
):
    events = []

    def launch(command, **kwargs):
        events.append(("evaluator", dict(os.environ), kwargs["env"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        jobs.worker,
        "verify_credentials_unreachable",
        lambda **kwargs: events.append(("verified", dict(os.environ)))
        if kwargs == {"uid": DEFAULT_UID_BASE}
        else None,
    )
    monkeypatch.setattr(jobs.worker.subprocess, "run", launch)
    monkeypatch.setattr(jobs.worker.os, "geteuid", lambda: 0, raising=False)
    (tmp_path / "plan.json").write_text(json.dumps({"stage": "eval", "inputs": eval_plan(jobs)}), encoding="utf-8")

    assert jobs.worker.main(["run", str(tmp_path)]) == 0

    assert [event[0] for event in events] == ["verified", "evaluator"]  # checked before any candidate runs
    for event in events:
        for seen in event[1:]:
            assert SENTINEL not in seen.values() and not [name for name in seen if is_credential(name)]
    # Every sandbox child of the evaluator runs as a pool user of its own: it can neither read root's process
    # environments, rewrite the source the token-holding publish phase imports next, nor reach a sibling.
    assert events[1][2][UID_BASE_ENV] == str(DEFAULT_UID_BASE)
    assert json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8")) == {"returncode": 0}
    if not IS_WINDOWS:
        assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o711  # sealed before the evaluator started


def test_eval_refuses_to_score_unless_it_can_drop_its_children(tmp_path, monkeypatch, jobs):
    launch = Mock()
    monkeypatch.setattr(jobs.worker, "verify_credentials_unreachable", lambda **kwargs: None)
    monkeypatch.setattr(jobs.worker.subprocess, "run", launch)
    monkeypatch.setattr(jobs.worker.os, "geteuid", lambda: 1000, raising=False)
    with pytest.raises(RuntimeError, match="must run as root"):
        jobs.worker.evaluate(tmp_path, tmp_path, eval_plan(jobs))
    launch.assert_not_called()


def test_eval_refuses_to_score_while_a_credential_is_reachable(tmp_path, monkeypatch, jobs):
    def reachable(**kwargs):
        raise RuntimeError("scored code could read HF_TOKEN in /proc/1/environ")

    launch = Mock()
    monkeypatch.setattr(jobs.worker, "verify_credentials_unreachable", reachable)
    monkeypatch.setattr(jobs.worker.subprocess, "run", launch)
    with pytest.raises(RuntimeError, match="/proc/1/environ"):
        jobs.worker.evaluate(tmp_path, tmp_path, eval_plan(jobs))
    launch.assert_not_called()


def build_job_folder(root: Path) -> Path:
    """A job folder as the bootstrap and prepare phase leave it, every entry open to everyone (the worst umask)."""
    for name in ("source/docs_over_priors", "input/model", "hf/hub", "outputs", "tmp"):
        (root / name).mkdir(parents=True)
    (root / "source" / "docs_over_priors" / "__init__.py").write_text("", encoding="utf-8")
    (root / "input" / "model" / "model.safetensors").write_bytes(b"private weights")
    (root / "plan.json").write_text("{}", encoding="utf-8")
    for path in [root, *root.rglob("*")]:
        path.chmod(0o777 if path.is_dir() else 0o666)
    return root


def file_modes(root: Path) -> dict[str, int]:
    return {path.relative_to(root).as_posix(): stat.S_IMODE(path.stat().st_mode) for path in [root, *root.rglob("*")]}


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX modes")
def test_the_sandbox_users_may_enter_only_source_and_tmp_of_the_job_folder(tmp_path, jobs):
    root = build_job_folder(tmp_path / "job")
    jobs.bootstrap.seal_source(root / "source")
    jobs.worker.seal_job_folder(root)
    assert file_modes(root) == {
        ".": 0o711,
        "source": 0o755,
        "source/docs_over_priors": 0o755,
        "source/docs_over_priors/__init__.py": 0o644,
        "tmp": 0o711,
        "input": 0o700,
        "input/model": 0o777,  # behind input/, which no sandbox user can enter
        "input/model/model.safetensors": 0o666,
        "hf": 0o700,
        "hf/hub": 0o777,
        "outputs": 0o700,
        "plan.json": 0o600,
    }


@needs_root
def test_a_sandbox_user_reads_the_source_and_nothing_private_of_a_sealed_job_folder(jobs):
    with tempfile.TemporaryDirectory(prefix="dop-hf-") as directory:
        root = build_job_folder(Path(directory))
        jobs.bootstrap.seal_source(root / "source")
        jobs.worker.seal_job_folder(root)
        files = [root / "source" / "docs_over_priors" / "__init__.py", *sorted(root.glob("input/**/*.safetensors"))]
        files.append(root / "plan.json")
        assert find_readable_files(files, DEFAULT_UID_BASE) == [str(files[0])]


def test_a_failed_evals_partial_result_is_published_by_its_own_phase(
    tmp_path, monkeypatch, jobs, credential_free_environ
):
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(private=True)

    def crash_after_a_checkpoint(root, destination, plan):
        (destination / "result.json").write_text('{"incomplete": true}', encoding="utf-8")
        return 1

    request = tmp_path / "request.json"
    request.write_text(json.dumps({"stage": "eval", "options": {}}), encoding="utf-8")
    monkeypatch.setattr(jobs.worker, "HfApi", Mock(return_value=api))
    monkeypatch.setattr(jobs.worker, "fetch_input", Mock(return_value=request))
    monkeypatch.setattr(jobs.worker, "preflight", Mock())
    monkeypatch.setattr(jobs.worker, "prepare_eval", Mock(return_value={"model": "m"}))
    monkeypatch.setattr(jobs.worker, "evaluate", crash_after_a_checkpoint)
    assert jobs.worker.main(["prepare", "owner/data", "runs/eval-x", "revision", str(tmp_path)]) == 0
    assert jobs.worker.main(["run", str(tmp_path)]) == 1
    api.upload_folder.assert_not_called()  # the run phase has no Hub client at all
    assert jobs.worker.main(["publish", "owner/data", "runs/eval-x", str(tmp_path)]) == 0
    upload = api.upload_folder.call_args.kwargs
    assert upload["path_in_repo"] == "runs/eval-x/outputs"
    assert (Path(upload["folder_path"]) / "result.json").is_file()


def test_a_failed_run_with_no_output_publishes_nothing(tmp_path, monkeypatch, jobs):
    api = Mock()
    monkeypatch.setattr(jobs.worker, "HfApi", Mock(return_value=api))
    (tmp_path / "outputs").mkdir()
    (tmp_path / "run_status.json").write_text('{"returncode": 3}', encoding="utf-8")
    assert jobs.worker.main(["publish", "owner/data", "runs/eval-x", str(tmp_path)]) == 0
    api.upload_folder.assert_not_called()


def start_job(tmp_path, monkeypatch, jobs, returncodes: dict[str, int], writes_status: bool = True) -> list:
    """Run the bootstrap with each worker phase faked; return (phase, env) per phase started."""
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(private=True)
    bundle = tmp_path / "source.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("docs_over_priors/__init__.py", "")
    monkeypatch.setattr(jobs.bootstrap, "HfApi", Mock(return_value=api))
    monkeypatch.setattr(jobs.bootstrap, "hf_hub_download", Mock(return_value=str(bundle)))
    monkeypatch.setattr(jobs.bootstrap.sys, "argv", ["bootstrap", "owner/data", "runs/eval", "revision"])
    phases = []

    def child(command, **kwargs):
        phase = command[3]
        phases.append((phase, kwargs["env"]))
        if phase == "run" and writes_status:
            (Path(command[-1]) / "run_status.json").write_text("{}", encoding="utf-8")
        return SimpleNamespace(returncode=returncodes.get(phase, 0))

    monkeypatch.setattr(jobs.bootstrap.subprocess, "run", child)
    monkeypatch.setattr(jobs.bootstrap, "stop_sandbox_users", lambda source: phases.append(("stop", None)))
    return phases


def test_the_bootstrap_runs_the_stage_between_the_token_phases_without_credentials(
    tmp_path, monkeypatch, jobs, parent_credentials
):
    phases = start_job(tmp_path, monkeypatch, jobs, {})
    jobs.bootstrap.main()
    # No process of a sandbox user lives on into the phase that holds the token.
    assert [phase for phase, _ in phases] == ["prepare", "run", "stop", "publish"]
    prepare, run, _, publish = (env for _, env in phases)
    assert prepare is None and publish is None  # the transfer phases inherit the token
    assert SENTINEL not in run.values() and not [name for name in run if is_credential(name)]
    assert run["HF_HOME"] == "/cache/hf"  # settings still reach the stage


def test_the_bootstrap_propagates_the_run_phase_exit_status(tmp_path, monkeypatch, jobs, capsys):
    phases = start_job(tmp_path, monkeypatch, jobs, {"run": 7})
    with pytest.raises(SystemExit) as failure:
        jobs.bootstrap.main()
    assert failure.value.code == 7
    assert [phase for phase, _ in phases] == ["prepare", "run", "stop", "publish"]  # a failed eval's partial result
    assert "Job worker exited with status 7" in capsys.readouterr().err


def test_the_bootstrap_publishes_nothing_after_a_crashed_run_or_a_failed_prepare(tmp_path, monkeypatch, jobs):
    phases = start_job(tmp_path, monkeypatch, jobs, {"run": 1}, writes_status=False)
    with pytest.raises(SystemExit):
        jobs.bootstrap.main()
    assert [phase for phase, _ in phases] == ["prepare", "run", "stop"]
    phases = start_job(tmp_path, monkeypatch, jobs, {"prepare": 2})
    with pytest.raises(SystemExit) as failure:
        jobs.bootstrap.main()
    assert failure.value.code == 2 and [phase for phase, _ in phases] == ["prepare"]


@needs_root
def test_no_sandbox_process_outlives_the_run_phase_into_publish(jobs):
    survivor = subprocess.Popen(
        [sys.executable, "-I", "-c", "import time; time.sleep(120)"],
        cwd="/",
        user=DEFAULT_UID_BASE + 5,
        group=DEFAULT_UID_BASE + 5,
        extra_groups=[],
        start_new_session=True,
    )
    assert find_uid_processes(pool_uids()) == [survivor.pid]
    jobs.bootstrap.stop_sandbox_users(Path(cua_program.__file__).resolve().parents[2])
    assert survivor.wait(10) == -9 and find_uid_processes(pool_uids()) == []


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX modes")
def test_the_unpacked_bundle_is_writable_by_its_owner_only_whatever_the_umask(tmp_path, jobs):
    source = tmp_path / "source"
    (source / "docs_over_priors" / "harness").mkdir(parents=True)
    (source / "docs_over_priors" / "harness" / "sandbox_users.py").write_text("", encoding="utf-8")
    for path in [source, *source.rglob("*")]:
        path.chmod(0o777 if path.is_dir() else 0o600)  # open to everyone, or unreadable to the sandbox users
    jobs.bootstrap.seal_source(source)
    assert set(file_modes(source).values()) == {0o755, 0o644}
    assert file_modes(source)["docs_over_priors/harness/sandbox_users.py"] == 0o644
