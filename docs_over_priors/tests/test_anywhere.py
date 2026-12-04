"""The run-anywhere path with fakes: docker commands, preflight, resume markers, secrets and the container runner."""

import io
import json
import os
import shlex
import sys
import threading
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from docs_over_priors.anywhere import cli, container, evals
from docs_over_priors.anywhere.credentials import mask_secrets, read_env_file, resolve_secrets
from docs_over_priors.anywhere.docker import DockerConfig, Job, Mount, build_run_command, run_streaming
from docs_over_priors.anywhere.preflight import Host, PreflightError, choose_gpus, list_gpus
from docs_over_priors.eval import run_eval
from docs_over_priors.harness.containment import SERVICE_ENV
from docs_over_priors.harness.environment import is_credential
from docs_over_priors.hf_jobs import cli as hf_cli
from docs_over_priors.hf_jobs import local_stages
from docs_over_priors.hf_jobs.stages import BASE_MODEL, HALO_IMAGE

TOKEN = "hf_SENTINEL_TOKEN_0123456789"
OTHER_SECRET = "SENTINEL_OTHER_SECRET_9876543210"
H100 = "{index}, NVIDIA H100 80GB HBM3, {free}, 81559, {capability}"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")


def gpu_line(index=0, free=81000, capability="9.0"):
    return H100.format(index=index, free=free, capability=capability)


class FakeHost(Host):
    """Probes answered from a table; `broken` names a command word whose probe fails."""

    def __init__(self, gpus=None, disk_gib=500, ram_gib=256, broken=(), containers="", image_present=True):
        gpus = [gpu_line()] if gpus is None else gpus

        def run_text(command):
            if command[0] in broken or " ".join(command[:2]) in broken:
                raise PreflightError(f"`{command[0]}` is not installed or not on PATH")
            if command[0] == "nvidia-smi":
                return "\n".join(gpus)
            if command[:2] == ["docker", "ps"]:
                return containers
            if command[:3] == ["docker", "image", "inspect"] and not image_present:
                raise PreflightError("no such image")
            return "ok"

        super().__init__(
            run_text=run_text,
            disk_free_bytes=lambda path: disk_gib * 1024**3,
            meminfo=lambda: f"MemTotal: 1 kB\nMemAvailable: {ram_gib * 1024 * 1024} kB\n",
        )


class FakeRunner:
    """Stands in for docker: records every job and writes the files the real stage would. Starting and stopping an
    evaluation's sandbox container is recorded apart, in `sandbox_calls`."""

    def __init__(self, fail=(), barrier=None):
        self.calls = []
        self.sandbox_calls = []
        self.fail = set(fail)
        self.barrier = barrier
        self.lock = threading.Lock()

    @property
    def labels(self):
        return [job.label for job, _, _ in self.calls]

    def __call__(self, job, environment, secrets):
        if job.label.endswith(("-sandbox", "-sandbox-logs", "-sandbox-stop")):
            with self.lock:
                self.sandbox_calls.append((job, dict(environment)))
            return 0
        with self.lock:
            self.calls.append((job, dict(environment), tuple(secrets)))
        if job.label in self.fail:
            return 1
        run_dir = job.log.parent.parent
        if job.label == "prefetch":
            return 0
        if job.label == "train":
            adapter = run_dir / "outputs" / "adapter"
            adapter.mkdir(parents=True, exist_ok=True)
            for name in ADAPTER_FILES:
                (adapter / name).write_text(f"{name} of the fake adapter")
            (run_dir / "outputs" / "training_summary.json").write_text("{}")
        elif job.label.startswith("compare-"):
            job.log.write_text("PAIRED REPORT\n")
        elif job.label != "pull":
            if self.barrier is not None:
                self.barrier.wait(timeout=10)
            (run_dir / "evals").mkdir(exist_ok=True)
            (run_dir / "evals" / f"eval_{job.label}.json").write_text("{}")
            (run_dir / "evals" / f"completions_{job.label}.jsonl").write_text(f'{{"label": "{job.label}"}}\n')
        return 0


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "rft_sft.jsonl"
    row = {"prompt": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    path = tmp_path / "volume"
    path.mkdir()
    return path


def invoke(argv, *, runner=None, host=None, environ=None):
    lines = []
    runner = runner if runner is not None else FakeRunner()
    host = host if host is not None else FakeHost()
    code = cli.main(argv, runner=runner, host=host, environ=environ or {}, say=lines.append)
    return code, lines, runner


def all_args(dataset, scratch, *extra):
    return ["all", "--dataset", str(dataset), "--scratch", str(scratch), "--run-name", "r1", *extra]


def parsed_inner(job):
    """The in-container command of a docker job: what follows `exec` in its login-shell script."""
    return shlex.split(job.argv[-1].split("exec ", 1)[1])


def value(command, flag):
    return command[command.index(flag) + 1]


def run_dir_of(scratch):
    return scratch / "anywhere" / "r1"


# --- docker commands ------------------------------------------------------------------------------------------------


def test_dry_run_prints_every_docker_command_and_touches_nothing(dataset, scratch, capsys):
    missing = scratch / "not-created"
    argv = ["all", "--dataset", str(dataset), "--scratch", str(missing), "--run-name", "r1"]
    runner = FakeRunner()
    code, lines, _ = invoke([*argv, "--side-effects", "--gpus", "0,1", "--dry-run"], runner=runner)
    assert code == 0 and runner.calls == []
    assert not missing.exists()
    commands = [line for line in lines if line.startswith("docker ")]
    assert commands[0] == f"docker pull {HALO_IMAGE}"
    runs = [shlex.split(line) for line in commands[1:] if line.startswith("docker run --rm ")]
    assert len(runs) == 1 + 4 + 2  # train, base/adapter x final/side effects, two comparisons
    assert sum(line.startswith("docker run -d ") for line in commands) == 4  # one sandbox per evaluation
    assert sum(line.startswith("docker logs ") for line in commands) == 4
    assert sum(line.startswith("docker rm -f ") for line in commands) == 4
    for run in runs:
        assert run[:3] == ["docker", "run", "--rm"]
        assert HALO_IMAGE in run and "DOP_SANDBOX_CONTAINER=1" in run and "--cap-add=SYS_PTRACE" in run
        assert "--ipc=host" in run and "--shm-size=128g" in run
        assert f"{missing.resolve()}:{missing.resolve()}" in run
    train = runs[0]
    assert train[train.index("--gpus") + 1] == "device=0"
    inner = shlex.split(train[-1].split("exec ", 1)[1])
    assert inner[:4] == ["python", "-m", "docs_over_priors.anywhere.container", "train"]
    assert value(inner, "--config-name") == "sft_rft" and value(inner, "--dataset") == "/opt/dop-input/train.jsonl"
    assert f"{dataset.resolve()}:/opt/dop-input/train.jsonl:ro" in train
    gpus = {tuple(run[run.index("--gpus") + 1] for _ in [0]) for run in runs[1:] if "--gpus" in run}
    assert gpus == {("device=0",), ("device=1",)}
    assert not any("--gpus" in run for run in runs[5:])  # the comparisons need no GPU
    assert "# dry run" in lines[0]


def test_dry_run_scores_each_evaluation_in_a_sandbox_container_without_network(dataset, scratch):
    code, lines, _ = invoke([*all_args(dataset, scratch), "--dry-run"])
    assert code == 0
    commands = [shlex.split(line) for line in lines if line.startswith("docker ")]
    run_dir = run_dir_of(scratch.resolve())
    for label in ("base", "r1"):
        name = f"dop-anywhere-r1-{label}"
        start = next(i for i, c in enumerate(commands) if c[:3] == ["docker", "run", "-d"] and f"{name}-sandbox" in c)
        evaluation = next(i for i, c in enumerate(commands) if c[:3] == ["docker", "run", "--rm"] and name in c)
        logs = commands.index(["docker", "logs", f"{name}-sandbox"])
        stop = commands.index(["docker", "rm", "-f", f"{name}-sandbox"])
        assert start < evaluation < logs < stop  # the service's log is saved before its container goes
        sandbox, scorer = commands[start], commands[evaluation]
        assert value(sandbox, "--name") == f"{name}-sandbox" and "--rm" not in sandbox
        # Root with exactly the capabilities that start each child as a pool user of its own, and no other.
        assert value(sandbox, "--network") == "none" and value(sandbox, "--user") == "0:0"
        assert value(sandbox, "--cap-drop") == "ALL" and value(sandbox, "--security-opt") == "no-new-privileges"
        added = [sandbox[i + 1] for i, part in enumerate(sandbox) if part == "--cap-add"]
        assert added == ["CHOWN", "DAC_OVERRIDE", "FOWNER", "KILL", "SETGID", "SETUID"]
        assert sandbox.index("--cap-drop") < sandbox.index("--cap-add") and "--init" in sandbox
        assert value(sandbox, "--ulimit") == "stack=67108864" and "stack=67108864" in scorer
        assert "--shm-size=128g" in sandbox and value(sandbox, "--pids-limit") == "4096"
        for flag in ("--gpus", "--cap-add=SYS_PTRACE", "--ipc=host", "HF_TOKEN"):
            assert not any(flag in part for part in sandbox)
        socket_mount = f"{run_dir / 'sandbox' / label}:/run/dop-sandbox"
        mounts = [sandbox[i + 1] for i, part in enumerate(sandbox) if part == "-v"]
        assert mounts == [f"{cli.PACKAGE_DIR}:/opt/dop/docs_over_priors:ro", socket_mount]  # no scratch volume
        assert parsed_inner(SimpleNamespace(argv=sandbox)) == [
            "python", "-m", "docs_over_priors.harness.sandbox_service", "--socket", "/run/dop-sandbox/sandbox.sock",
        ]  # fmt: skip
        assert "DOP_SANDBOX_SOCKET=/run/dop-sandbox/sandbox.sock" in scorer and socket_mount in scorer
        assert parsed_inner(SimpleNamespace(argv=scorer))[3] == "eval"
    assert not any("--network" in c for c in commands if c[:3] == ["docker", "run", "--rm"])


def test_pinned_image_is_the_one_hf_jobs_use():
    assert HALO_IMAGE == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    assert cli.build_parser().parse_args(["eval"]).image == HALO_IMAGE


def test_container_command_runs_in_a_login_shell_and_extends_pythonpath():
    config = DockerConfig(HALO_IMAGE, "128g", "nvidia", ())
    command = build_run_command(
        config, name="n", gpu=3, mounts=[Mount("/a", "/b", read_only=False)], inner=["python", "-m", "x"]
    )
    assert command[command.index("--runtime=nvidia") - 0] == "--runtime=nvidia"
    assert command[command.index("--gpus") + 1] == "device=3"
    assert "/a:/b" in command
    assert command[-3:-1] == ["bash", "-lc"] and "${PYTHONPATH:+:$PYTHONPATH}" in command[-1]
    assert command[-1].endswith("exec python -m x")
    assert "-w" in command and command[command.index("-w") + 1] == "/workspace"


def test_docker_runtime_comes_from_the_environment(dataset, scratch):
    code, lines, _ = invoke([*all_args(dataset, scratch), "--dry-run"], environ={"DOCKER_RUNTIME": "nvidia"})
    assert code == 0 and any("--runtime=nvidia" in line for line in lines)


def test_final_evaluation_flags_equal_the_hf_final_run():
    final = Namespace(
        seeds=["0", "1", "2"],
        n=128,
        difficulty=3,
        presentation="mixed",
        pools="all",
        max_new_tokens=run_eval.DEFAULT_MAX_NEW_TOKENS,
        temperature=run_eval.DEFAULT_TEMPERATURE,
        batch_size=32,
        cua_n=670,
        cua_samples=3,
        external=["code_update_arena", "natural", "general", "humaneval"],
        external_only=False,
    )
    assert evals.build_final_arguments() == hf_cli.eval_arguments(final)
    for arguments in (evals.build_final_arguments(), evals.build_side_effect_arguments()):
        run_eval.parse_args(["--model", BASE_MODEL, *arguments])  # the evaluator accepts both lists


def test_side_effect_pass_is_external_only_and_greedy():
    parsed = run_eval.parse_args(["--model", BASE_MODEL, *evals.build_side_effect_arguments()])
    assert parsed.external_only and parsed.temperature == 0 and parsed.seeds == [0]
    assert parsed.external == ["mbpp_test", "gsm8k", "faithqa"] and parsed.gsm8k_n == 500


# --- preflight ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host", "message"),
    [
        (FakeHost(broken=("docker",)), "Docker is unusable"),
        (FakeHost(disk_gib=10), "GiB free, the stages need 50 GiB"),
        (FakeHost(ram_gib=8), "of RAM is available, the stages need 64 GiB"),
        (FakeHost(gpus=[gpu_line(free=20000)]), "needs 60 GiB and an idle card"),
        (FakeHost(gpus=[gpu_line(free=70000)]), "idle card"),  # free above the floor but not idle (88% < 90%)
        (FakeHost(gpus=[gpu_line(capability="10.0")]), "Blackwell"),
        (FakeHost(containers="dop-anywhere-r1-train"), "a container named dop-anywhere-r1-train exists"),
        (FakeHost(broken=("nvidia-smi",)), "nvidia-smi"),
        (FakeHost(gpus=["garbage"]), "cannot parse"),
    ],
)
def test_preflight_fails_loud_before_any_container_starts(dataset, scratch, capsys, host, message):
    code, _, runner = invoke(all_args(dataset, scratch), host=host)
    assert code == 1 and runner.calls == []
    assert message in capsys.readouterr().err


def test_preflight_reports_every_failure_at_once(dataset, scratch, capsys):
    host = FakeHost(disk_gib=1, ram_gib=1, gpus=[gpu_line(free=100)])
    code, _, _ = invoke(all_args(dataset, scratch), host=host)
    err = capsys.readouterr().err
    assert code == 1 and "GiB free" in err and "RAM" in err and "idle card" in err


def test_blackwell_is_allowed_with_a_custom_image(dataset, scratch):
    host = FakeHost(gpus=[gpu_line(capability="10.0")])
    code, _, _ = invoke(all_args(dataset, scratch, "--image", "example.test/halo:blackwell-1"), host=host)
    assert code == 0


def test_eval_only_needs_less_than_training(dataset, scratch):
    adapter = scratch / "adapter"
    adapter.mkdir()
    for name in ADAPTER_FILES:
        (adapter / name).write_text("x")
    host = FakeHost(disk_gib=30, ram_gib=40, gpus=["0, NVIDIA L40S, 46000, 46068, 8.9"])
    code, _, _ = invoke(["eval", "--scratch", str(scratch), "--run-name", "r1", "--adapter", str(adapter)], host=host)
    assert code == 0


def test_auto_gpu_takes_the_idlest_and_explicit_indices_must_exist():
    gpus = list_gpus(FakeHost(gpus=[gpu_line(0, 70000), gpu_line(1, 81000), gpu_line(2, 75000)]))
    assert choose_gpus(gpus, "auto") == [1]
    assert choose_gpus(gpus, "2,0") == [2, 0]
    for bad in ("3", "0,0", "x"):
        with pytest.raises(PreflightError):
            choose_gpus(gpus, bad)


def test_missing_scratch_volume_fails_loud_but_not_a_dry_run(dataset, capsys):
    host = Host(run_text=lambda command: "/ 900000000000 ext4\n/dev/shm 900000000000 tmpfs\n")
    code, _, _ = invoke(["all", "--dataset", str(dataset)], host=host)
    assert code == 1 and "--scratch" in capsys.readouterr().err
    code, lines, _ = invoke(["all", "--dataset", str(dataset), "--dry-run"], host=host)
    assert code == 0 and any(str(cli.DRY_RUN_SCRATCH.resolve()) in line.replace("'", "") for line in lines)


def test_scratch_resolves_from_flag_then_environment_then_the_largest_volume(tmp_path):
    mounts = "/ 9000000000000 ext4\n/mnt/a 30000000000 xfs\n/mnt/b 90000000000 ext4\n/tmp 500000000000 tmpfs\n/mnt/c 5 ext4\n"
    host = Host(run_text=lambda command: mounts)
    assert cli.resolve_scratch(Path("/x"), {"HALO_SCRATCH": "/y"}, host) == Path("/x")
    assert cli.resolve_scratch(None, {"HALO_SCRATCH": "/y"}, host) == Path("/y")
    assert cli.resolve_scratch(None, {}, host) == Path("/mnt/b")


def test_scratch_inside_the_repository_is_refused(dataset, capsys):
    inside = Path(cli.PACKAGE_DIR).parent / "scratch-here"
    code, _, _ = invoke(["all", "--dataset", str(dataset), "--scratch", str(inside), "--dry-run"])
    assert code == 1 and "outside the repository" in capsys.readouterr().err


# --- inputs ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "name", "message"),
    [
        (None, "missing.jsonl", "existing .jsonl"),
        ("{}\n", "data.json", "existing .jsonl"),
        ("\n", "empty.jsonl", "is empty"),
        ("not json\n", "bad.jsonl", "not JSON Lines"),
        ('{"text": "x"}\n', "rows.jsonl", "`prompt` message list"),
    ],
)
def test_training_file_is_validated(tmp_path, scratch, capsys, content, name, message):
    path = tmp_path / name
    if content is not None:
        path.write_text(content)
    code, _, runner = invoke(["train", "--dataset", str(path), "--scratch", str(scratch)])
    assert code == 1 and runner.calls == [] and message in capsys.readouterr().err


@pytest.mark.parametrize("name", ["base", "Bad Name", "x" * 41])
def test_run_name_is_validated(dataset, scratch, capsys, name):
    code, _, _ = invoke(["all", "--dataset", str(dataset), "--scratch", str(scratch), "--run-name", name, "--dry-run"])
    assert code == 1 and "--run-name" in capsys.readouterr().err


def test_overrides_are_validated_like_the_hf_cli(dataset, scratch):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["train", "--dataset", str(dataset), "--override", "output_dir=/x"])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["train", "--dataset", str(dataset), "--override", "a=b c"])


def test_eval_without_a_trained_adapter_says_to_train_first(scratch, capsys):
    code, _, runner = invoke(["eval", "--scratch", str(scratch), "--run-name", "r1"])
    assert code == 1 and "run `train` first" in capsys.readouterr().err
    assert runner.labels == []


# --- running and resuming -------------------------------------------------------------------------------------------


def test_all_runs_each_step_once_and_writes_the_hf_layout(dataset, scratch):
    code, lines, runner = invoke(all_args(dataset, scratch, "--side-effects"))
    assert code == 0
    assert runner.labels == [
        "train",
        "base",
        "r1",
        "base-side-effects",
        "r1-side-effects",
        "compare-paired",
        "compare-paired-side-effects",
    ]
    run_dir = run_dir_of(scratch)
    for name in ("base", "r1", "base-side-effects", "r1-side-effects"):
        assert (run_dir / "evals" / f"eval_{name}.json").is_file()
        assert (run_dir / "evals" / f"completions_{name}.jsonl").is_file()
    assert (run_dir / "compare" / "paired.txt").read_text() == "PAIRED REPORT\n"
    assert (run_dir / "outputs" / "adapter" / "adapter_model.safetensors").is_file()
    assert sorted(path.name for path in (run_dir / "markers").iterdir()) == sorted(
        f"{step}.json"
        for step in (
            "train",
            "eval-base",
            "eval-r1",
            "eval-base-side-effects",
            "eval-r1-side-effects",
            "paired",
            "paired-side-effects",
        )
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["image"] == HALO_IMAGE and manifest["reproduce"].startswith(
        "python -m docs_over_priors.anywhere all"
    )
    assert manifest["files"]["evals/completions_base.jsonl"]["rows"] == 1
    assert len(manifest["files"]["outputs/adapter/adapter_model.safetensors"]["sha256"]) == 64


def test_eval_jobs_carry_the_final_flags_the_adapter_and_the_container_marker(dataset, scratch):
    _, _, runner = invoke(all_args(dataset, scratch))
    jobs = {job.label: parsed_inner(job) for job, _, _ in runner.calls if job.label in ("base", "r1")}
    flags = jobs["r1"][jobs["r1"].index("--") + 1 :]
    assert flags == evals.build_final_arguments() == jobs["base"][jobs["base"].index("--") + 1 :]
    assert "--adapter" not in jobs["base"]
    assert value(jobs["r1"], "--adapter") == str(run_dir_of(scratch).resolve() / "outputs" / "adapter")
    assert value(jobs["r1"], "--adapter-label") == "anywhere:r1/adapter"
    assert value(jobs["r1"], "--out").endswith("eval_r1.json")
    assert value(jobs["r1"], "--completions-out").endswith("completions_r1.jsonl")


def test_a_second_run_skips_finished_steps(dataset, scratch):
    argv = all_args(dataset, scratch, "--side-effects")
    invoke(argv)
    code, lines, runner = invoke(argv)
    assert code == 0 and runner.labels == []
    assert sum(line.startswith("skip") for line in lines) == 7
    assert "PAIRED REPORT" in "\n".join(lines)  # the saved comparison is printed again


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_no_sandbox_user_can_write_the_folder_of_a_sandbox_socket(dataset, scratch):
    """A sandbox user that could create an entry there would bind its own listener at the service's path."""
    umask = os.umask(0)  # a folder created here would be world-writable unless the pipeline sets its mode
    try:
        assert invoke(all_args(dataset, scratch))[0] == 0
    finally:
        os.umask(umask)
    folders = sorted((run_dir_of(scratch) / "sandbox").iterdir())
    assert [folder.name for folder in folders] == ["base", "r1"]
    assert {folder.stat().st_mode & 0o777 for folder in folders} == {0o755}


def test_a_missing_output_reruns_only_its_step(dataset, scratch):
    invoke(all_args(dataset, scratch))
    (run_dir_of(scratch) / "evals" / "completions_base.jsonl").unlink()
    _, _, runner = invoke(all_args(dataset, scratch))
    assert runner.labels == ["base"]


def test_a_changed_training_file_makes_the_markers_stale(dataset, scratch):
    invoke(all_args(dataset, scratch))
    dataset.write_text(dataset.read_text() + dataset.read_text().splitlines()[0] + "\n")
    _, _, runner = invoke(all_args(dataset, scratch))
    assert runner.labels == ["train"]  # same fake adapter bytes: the evaluations stay valid
    _, _, runner = invoke(all_args(dataset, scratch, "--override", "seed=43"))
    assert runner.labels == ["train"]


def test_a_changed_adapter_reruns_its_evaluation_only(dataset, scratch):
    invoke(all_args(dataset, scratch))
    weights = run_dir_of(scratch) / "outputs" / "adapter" / "adapter_model.safetensors"
    weights.write_text("retrained")
    _, _, runner = invoke(["eval", "--scratch", str(scratch), "--run-name", "r1"])
    assert runner.labels == ["r1"]  # the fake writes the same completions, so the comparison stays valid


def test_a_failed_step_leaves_no_marker_and_names_its_log(dataset, scratch, capsys):
    code, _, runner = invoke(all_args(dataset, scratch), runner=FakeRunner(fail={"train"}))
    err = capsys.readouterr().err
    assert code == 1 and "train exited with code 1" in err and "train.log" in err
    assert runner.labels == ["train"]
    assert not (run_dir_of(scratch) / "markers" / "train.json").exists()
    _, _, runner = invoke(all_args(dataset, scratch))
    assert runner.labels[0] == "train"


def test_the_image_is_pulled_only_when_absent(dataset, scratch):
    _, _, runner = invoke(all_args(dataset, scratch), host=FakeHost(image_present=False))
    assert runner.labels[0] == "pull" and runner.calls[0][0].argv == ("docker", "pull", HALO_IMAGE)
    _, _, runner = invoke(all_args(dataset, scratch, "--run-name", "r2"), host=FakeHost(image_present=True))
    assert "pull" not in runner.labels


def test_two_gpus_evaluate_the_base_and_the_adapter_in_parallel(dataset, scratch):
    runner = FakeRunner(barrier=threading.Barrier(2))
    code, _, _ = invoke(
        all_args(dataset, scratch, "--gpus", "0,1"), runner=runner, host=FakeHost(gpus=[gpu_line(0), gpu_line(1)])
    )
    assert code == 0  # the barrier only opens when both evaluations run at once
    devices = {
        job.label: job.argv[job.argv.index("--gpus") + 1] for job, _, _ in runner.calls if job.label in ("base", "r1")
    }
    assert set(devices.values()) == {"device=0", "device=1"}


def test_a_failed_parallel_evaluation_fails_the_run_after_the_other_finishes(dataset, scratch, capsys):
    code, _, runner = invoke(
        all_args(dataset, scratch, "--gpus", "0,1"),
        runner=FakeRunner(fail={"base"}),
        host=FakeHost(gpus=[gpu_line(0), gpu_line(1)]),
    )
    assert code == 1 and "base exited" in capsys.readouterr().err
    assert "r1" in runner.labels and "compare-paired" not in runner.labels


def test_base_completions_replace_the_base_evaluation(dataset, scratch, tmp_path):
    earlier = tmp_path / "completions_base_earlier.jsonl"
    earlier.write_text('{"label": "earlier"}\n')
    _, _, runner = invoke(all_args(dataset, scratch, "--base-completions", str(earlier), "--side-effects"))
    assert "base" not in runner.labels and "base-side-effects" in runner.labels
    compare = parsed_inner(next(job for job, _, _ in runner.calls if job.label == "compare-paired"))
    assert value(compare, "--a") == "/opt/dop-input/base_completions.jsonl"
    job = next(job for job, _, _ in runner.calls if job.label == "compare-paired")
    mounted = [flag for flag in job.argv if "base_completions" in flag and flag.endswith(":ro")]
    assert mounted == [f"{earlier.resolve()}:/opt/dop-input/base_completions.jsonl:ro"]


def test_an_adapter_outside_the_scratch_volume_is_mounted_read_only(scratch, tmp_path):
    adapter = tmp_path / "elsewhere"
    adapter.mkdir()
    for name in ADAPTER_FILES:
        (adapter / name).write_text("x")
    _, _, runner = invoke(["eval", "--scratch", str(scratch), "--run-name", "r1", "--adapter", str(adapter)])
    job = next(job for job, _, _ in runner.calls if job.label == "r1")
    assert f"{adapter.resolve()}:/opt/dop-input/adapter:ro" in job.argv
    assert value(parsed_inner(job), "--adapter") == "/opt/dop-input/adapter"


def test_training_overrides_and_step_cap_reach_the_container(dataset, scratch):
    _, _, runner = invoke(all_args(dataset, scratch, "--override", "seed=43", "--max-steps", "5"))
    train = parsed_inner(runner.calls[0][0])
    assert value(train, "--max-steps") == "5" and value(train, "--override") == "seed=43"


def test_only_the_dataset_name_enters_the_manifest(dataset, scratch):
    invoke(all_args(dataset, scratch))
    manifest = (run_dir_of(scratch) / "manifest.json").read_text()
    assert str(dataset.parent) not in manifest.replace(str(scratch), "")


# --- secrets --------------------------------------------------------------------------------------------------------


def test_env_file_parsing(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        f"# comment\n\nHF_TOKEN = '{TOKEN}'\nexport OTHER=\"{OTHER_SECRET}\"\nPLAIN=value with spaces\nbad line\n",
        encoding="utf-8",
    )
    assert read_env_file(path) == {"HF_TOKEN": TOKEN, "OTHER": OTHER_SECRET, "PLAIN": "value with spaces"}


def test_only_hf_token_is_forwarded_and_the_environment_wins(tmp_path):
    path = tmp_path / ".env"
    path.write_text(f"HF_TOKEN=from-file\nOTHER={OTHER_SECRET}\n")
    assert resolve_secrets({}, path) == {"HF_TOKEN": "from-file"}
    assert resolve_secrets({"HF_TOKEN": TOKEN}, path) == {"HF_TOKEN": TOKEN}
    assert resolve_secrets({"HF_TOKEN": ""}, None) == {}
    assert resolve_secrets({}, None) == {}


def test_a_secret_never_appears_in_a_printed_command_a_file_or_a_log_line(dataset, scratch, tmp_path, capsys):
    env_file = tmp_path / "operator.env"
    env_file.write_text(f"HF_TOKEN={TOKEN}\nAWS_SECRET_ACCESS_KEY={OTHER_SECRET}\n")
    environ = {"PATH": "/usr/bin", "HOME": "/root"}
    lines = []
    runner = FakeRunner()
    for dry in ([], ["--dry-run"]):
        code = cli.main(
            [*all_args(dataset, scratch, "--side-effects", "--env-file", str(env_file)), *dry],
            runner=runner,
            host=FakeHost(),
            environ=environ,
            say=lines.append,
        )
        assert code == 0
    printed = "\n".join(lines) + capsys.readouterr().err
    commands = [" ".join(job.argv) for job, _, _ in runner.calls]
    commands += [" ".join(job.argv) for job, _ in runner.sandbox_calls]
    for text in (printed, *commands):
        assert TOKEN not in text and OTHER_SECRET not in text
    for path in scratch.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert TOKEN.encode() not in data and OTHER_SECRET.encode() not in data
    assert runner.labels[0] == "prefetch"
    for job, environment, secrets in runner.calls:
        assert "AWS_SECRET_ACCESS_KEY" not in environment and secrets == (TOKEN,)
        # Only the prefetch container receives the token (by name); no container that runs model code does.
        forwarded = "HF_TOKEN" in job.argv
        assert forwarded == (job.label == "prefetch") == ("HF_TOKEN" in environment)
        if forwarded:
            assert environment["HF_TOKEN"] == TOKEN and job.argv[job.argv.index("HF_TOKEN") - 1] == "-e"
    for job, environment in runner.sandbox_calls:
        assert "HF_TOKEN" not in job.argv and "HF_TOKEN" not in environment
    prefetch = [line for line in lines if "anywhere.container prefetch" in line]
    assert len(prefetch) == 1 and "--gpus" not in prefetch[0] and "-e HF_TOKEN " in prefetch[0]  # the dry run's


def test_without_a_token_nothing_is_forwarded(dataset, scratch):
    _, _, runner = invoke(all_args(dataset, scratch))
    assert all("HF_TOKEN" not in job.argv and "HF_TOKEN" not in env for job, env, _ in runner.calls)


def test_a_missing_env_file_fails_loud(dataset, scratch, tmp_path, capsys):
    code, _, runner = invoke(all_args(dataset, scratch, "--env-file", str(tmp_path / "nope.env")))
    assert code == 1 and runner.calls == []


def test_masking_replaces_every_occurrence():
    assert mask_secrets(f"a {TOKEN} b {TOKEN}", [TOKEN]) == "a *** b ***"


def test_streamed_output_is_masked_in_the_log_and_on_the_console(tmp_path):
    job = Job(
        "echo", (sys.executable, "-c", f"print('token={TOKEN}')"), tmp_path / "logs" / "echo.log", 60, prefix="[x] "
    )
    console = io.StringIO()
    code = run_streaming(job, {}, [TOKEN], console=console)
    assert code == 0
    assert console.getvalue() == "[x] token=***\n" and (tmp_path / "logs" / "echo.log").read_text() == "token=***\n"


def test_a_job_past_its_timeout_is_killed_and_reported(tmp_path):
    job = Job("slow", (sys.executable, "-c", "import time; time.sleep(60)"), tmp_path / "slow.log", 1)
    assert run_streaming(job, {}, [], console=io.StringIO()) == 124


# --- the container runner -------------------------------------------------------------------------------------------


@pytest.fixture
def credential_free_environ(monkeypatch):
    """The container runner drops credential variables from os.environ; unset this process's own first, so a test only
    ever removes what it set and monkeypatch restores everything."""
    for name in [name for name in os.environ if is_credential(name)]:
        monkeypatch.delenv(name)


def fake_stage_run(monkeypatch, run_dir: Path, calls: list):
    def run(command, **kwargs):
        calls.append((command, kwargs))
        if command[0] == "halo":
            checkpoint = run_dir / "checkpoints" / "checkpoint-4"
            checkpoint.mkdir(parents=True)
            for name in local_stages.ADAPTER_FILES:
                (checkpoint / name).write_text("new")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(local_stages.subprocess, "run", run)
    monkeypatch.setattr(container.subprocess, "run", run)


def test_container_train_runs_the_hf_stage_logic_with_the_pinned_config(
    tmp_path, monkeypatch, credential_free_environ
):
    run_dir = tmp_path / "run"
    stale = run_dir / "checkpoints" / "checkpoint-999"
    stale.mkdir(parents=True)
    for name in local_stages.ADAPTER_FILES:
        (stale / name).write_text("stale")
    (run_dir / "outputs" / "adapter").mkdir(parents=True)
    calls = []
    fake_stage_run(monkeypatch, run_dir, calls)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setattr(container, "protect_process", lambda: None)
    dataset = tmp_path / "in.jsonl"
    code = container.main(
        ["train", "--run-dir", str(run_dir), "--dataset", str(dataset), "--max-steps", "5", "--override", "seed=43"]
    )
    assert code == 0
    command, kwargs = calls[0]
    config = run_dir / "train.yaml"
    assert command == ["halo", "launch", "sft", str(config), "-n", "1", "--seed=43"]
    assert kwargs["cwd"] == "/workspace" and "HF_TOKEN" not in kwargs["env"] and "HF_TOKEN" not in os.environ
    assert kwargs["env"]["DOP_SANDBOX_CONTAINER"] == "1"
    assert kwargs["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(container.SOURCE_ROOT)
    values = yaml.safe_load(config.read_text())
    assert values["dataset"] == [str(dataset)] and values["output_dir"] == str(run_dir / "checkpoints")
    assert values["learning_rate"] == 5.0e-5 and values["max_steps"] == 5 and values["push_to_hub"] is False
    assert values["model_name_or_path"] == BASE_MODEL and values["lora_r"] == 32
    assert (run_dir / "outputs" / "adapter" / "adapter_model.safetensors").read_text() == "new"
    assert not stale.exists()  # an earlier attempt's checkpoint cannot be taken for this run's adapter
    assert json.loads((run_dir / "outputs" / "training_summary.json").read_text())["checkpoint"] == "checkpoint-4"


def test_container_eval_builds_the_evaluator_command(tmp_path, monkeypatch, credential_free_environ):
    run_dir, adapter = tmp_path / "run", tmp_path / "adapter"
    adapter.mkdir()
    for name in local_stages.ADAPTER_FILES:
        (adapter / name).write_text("x")
    calls, waited = [], []
    fake_stage_run(monkeypatch, run_dir, calls)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setenv(SERVICE_ENV, "/run/dop-sandbox/sandbox.sock")
    monkeypatch.setattr(container, "protect_process", lambda: None)
    monkeypatch.setattr(container, "wait_for_service", waited.append)
    code = container.main(
        [
            "eval",
            "--run-dir",
            str(run_dir),
            "--out",
            "o.json",
            "--completions-out",
            "c.jsonl",
            "--adapter",
            str(adapter),
        ]
        + ["--adapter-label", "anywhere:r/adapter", "--", "--seeds", "0", "--external", "humaneval"]
    )
    command, kwargs = calls[0]
    assert code == 0
    assert command[1:3] == ["-m", "docs_over_priors.eval.run_eval"]
    assert command[3:] == [
        "--model", BASE_MODEL, "--out", "o.json", "--seeds", "0", "--external", "humaneval",
        "--adapter", str(adapter), "--adapter-label", "anywhere:r/adapter", "--completions-out", "c.jsonl",
    ]  # fmt: skip
    assert kwargs["cwd"] == container.SOURCE_ROOT and "HF_TOKEN" not in kwargs["env"]
    assert kwargs["env"]["DOP_SANDBOX_CONTAINER"] == "1"
    # The evaluator reaches the sandbox service only after it accepts connections, through the stage environment.
    assert waited == ["/run/dop-sandbox/sandbox.sock"] == [kwargs["env"][SERVICE_ENV]]


def test_container_eval_refuses_to_score_without_a_sandbox_service(tmp_path, monkeypatch, credential_free_environ):
    calls = []
    fake_stage_run(monkeypatch, tmp_path, calls)
    monkeypatch.delenv(SERVICE_ENV, raising=False)
    monkeypatch.setattr(container, "protect_process", lambda: None)
    with pytest.raises(ValueError, match=SERVICE_ENV):
        container.main(["eval", "--run-dir", str(tmp_path), "--out", "o.json", "--", "--seeds", "0"])
    assert calls == []


def test_container_eval_refuses_an_incomplete_adapter_and_a_missing_label(
    tmp_path, monkeypatch, credential_free_environ
):
    monkeypatch.setattr(container, "protect_process", lambda: None)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    base = ["eval", "--run-dir", str(tmp_path), "--out", "o.json", "--adapter", str(adapter)]
    with pytest.raises(FileNotFoundError, match="complete LoRA checkpoint"):
        container.main([*base, "--adapter-label", "l", "--", "--seeds", "0"])
    for name in local_stages.ADAPTER_FILES:
        (adapter / name).write_text("x")
    with pytest.raises(ValueError, match="--adapter-label"):
        container.main([*base, "--", "--seeds", "0"])


def test_prefetch_is_its_own_stage_and_needs_the_token(tmp_path, monkeypatch):
    seen = {}
    fake = SimpleNamespace(snapshot_download=lambda *args, **kwargs: seen.update(args=args, kwargs=kwargs))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.setattr(container, "protect_process", lambda: None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ValueError, match="HF_TOKEN"):
        container.main(["prefetch", "--run-dir", str(tmp_path)])
    assert seen == {}  # without a token the pipeline starts no prefetch container at all
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    assert container.main(["prefetch", "--run-dir", str(tmp_path)]) == 0
    assert seen["args"] == (BASE_MODEL,) and seen["kwargs"]["token"] == TOKEN
    assert seen["kwargs"]["cache_dir"] == tmp_path / "hf" / "hub"
    assert "HF_TOKEN" not in os.environ
