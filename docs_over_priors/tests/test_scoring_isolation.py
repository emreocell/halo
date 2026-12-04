"""Scored code never sees a credential: the children's allow-listed environments, the reachability check, the sandbox
service that runs every child in a container of its own, and the HF Jobs phases that keep the token out of scoring.

Every credential value here is a fake sentinel; a real key never enters a test.
"""

import importlib
import importlib.util
import json
import os
import socket
import sys
import threading
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from docs_over_priors.eval import cua_program
from docs_over_priors.harness import containment, sandbox, sandbox_service
from docs_over_priors.harness.containment import (
    IS_WINDOWS,
    SANDBOX_UID_ENV,
    SERVICE_ENV,
    UNPRIVILEGED_UID,
    WORKDIR_PLACEHOLDER,
    ProcessOutput,
    decode_service_request,
    encode_service_request,
    exchange,
)
from docs_over_priors.harness.environment import (
    build_untrusted_environment,
    drop_credentials,
    find_reachable_credentials,
    is_credential,
    verify_credentials_unreachable,
)
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER, THREAD_ENVIRONMENT
from docs_over_priors.harness.sandbox import RAN, run_in_sandbox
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
    fixed = {"PYTHONHASHSEED", "PYTHONUTF8", "TMPDIR", "TEMP", "TMP", "CUDA_VISIBLE_DEVICES"}
    fixed |= {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"}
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
        ("HF_HOME", False),
        ("TOKENIZERS_PARALLELISM", False),
        ("PYTHONHASHSEED", False),
        ("PATH", False),
        ("DOP_SANDBOX_CONTAINER", False),
    ],
)
def test_credential_names(name, credential):
    assert is_credential(name) is credential


def test_an_untrusted_environment_takes_only_its_allow_list(parent_credentials):
    built = build_untrusted_environment({"PYTHONUTF8": "1"}, inherited=("PATH", "NOT_SET_ANYWHERE"))
    assert built == {"PYTHONUTF8": "1", "PATH": os.environ["PATH"]}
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
        verify_credentials_unreachable(proc)
    assert SENTINEL not in str(raised.value)


def test_the_check_passes_when_only_unreadable_blocks_hold_credentials(tmp_path):
    verify_credentials_unreachable(fake_proc(tmp_path, {"1": None, "9": b"PATH=/bin\0"}))
    with pytest.raises(RuntimeError, match="missing"):
        verify_credentials_unreachable(tmp_path / "nothing")


# --- the sandbox service --------------------------------------------------------------------------------------------


def through_service(command, request, *, cwd, env, **limits) -> ProcessOutput:
    """`run_contained_process` over a connected socket pair, the service side on a thread: the unix socket of the real
    deployment without needing one."""
    client, server = socket.socketpair()
    errors = []

    def serve():
        try:
            sandbox_service.serve_connection(server)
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
            sandbox_service.serve_connection(server)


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


def test_a_set_uid_runs_every_local_child_as_that_user(monkeypatch):
    calls = []
    output = ProcessOutput(b"", b"", 0, "exited")
    monkeypatch.delenv(SERVICE_ENV, raising=False)
    monkeypatch.setenv(SANDBOX_UID_ENV, "65534")
    monkeypatch.setattr(containment, "run_local_process", lambda *args, **kwargs: calls.append(kwargs) or output)
    limits = dict.fromkeys(containment.LIMIT_NAMES, 1)
    assert containment.run_contained_process(["python"], b"r", cwd="/w", env={}, **limits) is output
    assert calls[0]["uid"] == 65534


def test_a_dropped_child_owns_its_directory_and_has_no_other_group(monkeypatch, tmp_path):
    chowned, popen = [], Mock()
    monkeypatch.setattr(containment, "IS_WINDOWS", False)
    monkeypatch.setattr(
        containment.os, "chown", lambda path, uid, gid: chowned.append((path, uid, gid)), raising=False
    )
    monkeypatch.setattr(containment.subprocess, "Popen", popen)
    containment.ContainedProcess(["python"], str(tmp_path), {}, 1, 1, uid=65534)
    assert chowned == [(str(tmp_path), 65534, 65534)]
    kwargs = popen.call_args.kwargs
    assert (kwargs["user"], kwargs["group"], kwargs["extra_groups"]) == (65534, 65534, [])
    containment.ContainedProcess(["python"], str(tmp_path), {}, 1, 1)
    assert "user" not in popen.call_args.kwargs  # nothing changes for a child without a uid


def test_a_missing_service_fails_loud_instead_of_scoring_zero(tmp_path):
    limits = dict.fromkeys(containment.LIMIT_NAMES, 1)
    with pytest.raises(RuntimeError, match="sandbox service|unix sockets"):
        containment.run_in_service(str(tmp_path / "none.sock"), ["python"], b"", cwd="/w", env={}, limits=limits)


def test_the_service_refuses_to_start_unless_isolated(monkeypatch, tmp_path):
    interfaces = tmp_path / "net"
    (interfaces / "lo").mkdir(parents=True)
    verified = []
    monkeypatch.setattr(sandbox_service, "verify_credentials_unreachable", lambda: verified.append(True))
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    with pytest.raises(RuntimeError, match="--user"):
        sandbox_service.verify_isolated(interfaces)
    monkeypatch.setattr(os, "geteuid", lambda: 65534, raising=False)
    sandbox_service.verify_isolated(interfaces)
    assert verified == [True]
    (interfaces / "eth0").mkdir()
    with pytest.raises(RuntimeError, match="--network none"):
        sandbox_service.verify_isolated(interfaces)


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
        jobs.worker, "verify_credentials_unreachable", lambda: events.append(("verified", dict(os.environ)))
    )
    monkeypatch.setattr(jobs.worker.subprocess, "run", launch)
    monkeypatch.setattr(jobs.worker.os, "geteuid", lambda: 0, raising=False)
    (tmp_path / "plan.json").write_text(json.dumps({"stage": "eval", "inputs": eval_plan(jobs)}), encoding="utf-8")

    assert jobs.worker.main(["run", str(tmp_path)]) == 0

    assert [event[0] for event in events] == ["verified", "evaluator"]  # checked before any candidate runs
    for event in events:
        for seen in event[1:]:
            assert SENTINEL not in seen.values() and not [name for name in seen if is_credential(name)]
    # Every sandbox child of the evaluator runs as `nobody`: it can neither read root's process environments nor
    # rewrite the source the token-holding publish phase imports next.
    assert events[1][2][SANDBOX_UID_ENV] == str(UNPRIVILEGED_UID) == "65534"
    assert json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8")) == {"returncode": 0}


def test_eval_refuses_to_score_unless_it_can_drop_its_children(tmp_path, monkeypatch, jobs):
    launch = Mock()
    monkeypatch.setattr(jobs.worker, "verify_credentials_unreachable", lambda: None)
    monkeypatch.setattr(jobs.worker.subprocess, "run", launch)
    monkeypatch.setattr(jobs.worker.os, "geteuid", lambda: 1000, raising=False)
    with pytest.raises(RuntimeError, match="must run as root"):
        jobs.worker.evaluate(tmp_path, tmp_path, eval_plan(jobs))
    launch.assert_not_called()


def test_eval_refuses_to_score_while_a_credential_is_reachable(tmp_path, monkeypatch, jobs):
    def reachable():
        raise RuntimeError("scored code could read HF_TOKEN in /proc/1/environ")

    launch = Mock()
    monkeypatch.setattr(jobs.worker, "verify_credentials_unreachable", reachable)
    monkeypatch.setattr(jobs.worker.subprocess, "run", launch)
    with pytest.raises(RuntimeError, match="/proc/1/environ"):
        jobs.worker.evaluate(tmp_path, tmp_path, eval_plan(jobs))
    launch.assert_not_called()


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
    return phases


def test_the_bootstrap_runs_the_stage_between_the_token_phases_without_credentials(
    tmp_path, monkeypatch, jobs, parent_credentials
):
    phases = start_job(tmp_path, monkeypatch, jobs, {})
    jobs.bootstrap.main()
    assert [phase for phase, _ in phases] == ["prepare", "run", "publish"]
    prepare, run, publish = (env for _, env in phases)
    assert prepare is None and publish is None  # the transfer phases inherit the token
    assert SENTINEL not in run.values() and not [name for name in run if is_credential(name)]
    assert run["HF_HOME"] == "/cache/hf"  # settings still reach the stage


def test_the_bootstrap_propagates_the_run_phase_exit_status(tmp_path, monkeypatch, jobs, capsys):
    phases = start_job(tmp_path, monkeypatch, jobs, {"run": 7})
    with pytest.raises(SystemExit) as failure:
        jobs.bootstrap.main()
    assert failure.value.code == 7
    assert [phase for phase, _ in phases] == ["prepare", "run", "publish"]  # a failed eval's partial result
    assert "Job worker exited with status 7" in capsys.readouterr().err


def test_the_bootstrap_publishes_nothing_after_a_crashed_run_or_a_failed_prepare(tmp_path, monkeypatch, jobs):
    phases = start_job(tmp_path, monkeypatch, jobs, {"run": 1}, writes_status=False)
    with pytest.raises(SystemExit):
        jobs.bootstrap.main()
    assert [phase for phase, _ in phases] == ["prepare", "run"]
    phases = start_job(tmp_path, monkeypatch, jobs, {"prepare": 2})
    with pytest.raises(SystemExit) as failure:
        jobs.bootstrap.main()
    assert failure.value.code == 2 and [phase for phase, _ in phases] == ["prepare"]
