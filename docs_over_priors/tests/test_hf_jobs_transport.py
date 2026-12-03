"""Regression checks for the Jobs SDK and private dataset boundary."""

import json
import sys
from importlib import import_module
from pathlib import Path
from subprocess import CalledProcessError
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec
from zipfile import ZipFile

import pytest
import yaml

hub = pytest.importorskip("huggingface_hub")
httpx2 = pytest.importorskip("httpx2")
bootstrap = import_module("docs_over_priors.hf_jobs.bootstrap")
launcher = import_module("docs_over_priors.hf_jobs.__main__")
hub_retry = import_module("docs_over_priors.hf_jobs.hub_retry")
workspace = import_module("docs_over_priors.hf_jobs.workspace")
worker = import_module("docs_over_priors.hf_jobs.worker")
local_stages = import_module("docs_over_priors.hf_jobs.local_stages")


def test_poller_uses_job_id_as_keyword(monkeypatch):
    api = create_autospec(hub.HfApi, instance=True)
    terminal = SimpleNamespace(status=SimpleNamespace(stage="COMPLETED"))
    api.inspect_job.side_effect = [SimpleNamespace(status=None), terminal]
    monkeypatch.setattr(launcher, "sleep", Mock())
    assert launcher.poll(api, "id", "owner", "train") is terminal
    assert api.inspect_job.call_count == 2
    api.inspect_job.assert_called_with(job_id="id", namespace="owner")


def test_public_workspace_is_rejected_without_mutation():
    api = create_autospec(hub.HfApi, instance=True)
    api.repo_info.return_value = SimpleNamespace(private=False)
    with pytest.raises(ValueError, match="private"):
        workspace.open_private_dataset(api, "owner/job-data")
    api.create_repo.assert_not_called()
    api.update_repo_settings.assert_not_called()


def test_source_bundle_excludes_modal_and_tests(tmp_path: Path):
    path = tmp_path / "source.zip"
    workspace.bundle_source(path)
    with ZipFile(path) as bundle:
        files = set(bundle.namelist())
    assert "docs_over_priors/eval/run_eval.py" in files
    assert "docs_over_priors/configs/grpo_offline.yaml" in files
    assert "docs_over_priors/hf_jobs/sampling.py" in files
    assert all("/tests/" not in name and "/modal/" not in name for name in files)


def run_train(tmp_path: Path, monkeypatch, options: dict) -> tuple[list[str], dict]:
    configs = tmp_path / "source" / "docs_over_priors" / "configs"
    configs.mkdir(parents=True)
    pinned = Path(workspace.PACKAGE_ROOT) / "configs" / f"{options['config_name']}.yaml"
    (configs / pinned.name).write_bytes(pinned.read_bytes())
    commands = []

    def fake_launch(command, **kwargs):
        commands.append(command)
        checkpoint = tmp_path / "checkpoints" / "checkpoint-4"
        checkpoint.mkdir(parents=True)
        for name in worker.ADAPTER_FILES:
            (checkpoint / name).touch()

    monkeypatch.setattr(worker.subprocess, "run", fake_launch)
    destination = tmp_path / "outputs"
    destination.mkdir()
    worker.train(tmp_path, destination, options, tmp_path / "input.jsonl")
    return commands[0], json.loads((destination / "training_summary.json").read_text(encoding="utf-8"))


def test_train_passes_overrides_to_halo_as_argv_items_and_records_them(tmp_path: Path, monkeypatch):
    options = {"config_name": "grpo_offline", "max_steps": 0, "overrides": ["kl_beta=0.05", "learning_rate=3e-6"]}
    command, summary = run_train(tmp_path, monkeypatch, options)
    assert command[:3] == ["halo", "launch", "grpo/offline"]
    assert command[-2:] == ["--kl_beta=0.05", "--learning_rate=3e-6"]
    assert summary["overrides"] == ["kl_beta=0.05", "learning_rate=3e-6"]
    pinned = yaml.safe_load((tmp_path / "train.yaml").read_text(encoding="utf-8"))
    assert pinned["kl_beta"] == 0.0 and pinned["learning_rate"] == 5.0e-6


@pytest.mark.parametrize(
    ("name", "method"), [("grpo_offline", "grpo/offline"), ("sft_reference", "sft"), ("dpo_prior", "preference/dpo")]
)
def test_train_launches_the_registered_method_without_extra_flags(tmp_path: Path, monkeypatch, name, method):
    command, summary = run_train(tmp_path, monkeypatch, {"config_name": name, "max_steps": 0, "overrides": []})
    assert command[:3] == ["halo", "launch", method]
    assert command[-2:] == ["-n", "1"]
    assert summary["overrides"] == []


def test_train_refuses_an_unvalidated_override_before_launching(tmp_path: Path, monkeypatch):
    options = {"config_name": "grpo_offline", "max_steps": 0, "overrides": ["kl_beta=0.05 --push_to_hub=true"]}
    with pytest.raises(ValueError, match="KEY=VALUE"):
        run_train(tmp_path, monkeypatch, options)


def test_budget_estimate_rounds_up_to_billable_minute():
    assert launcher.estimated_cost(61, 0.03) == pytest.approx(0.06)


def test_merge_selects_latest_complete_adapter(tmp_path: Path):
    for step in (2, 10, 20):
        path = tmp_path / f"checkpoint-{step}"
        path.mkdir()
        for name in worker.ADAPTER_FILES:
            if step != 20 or name != "trainer_state.json":
                (path / name).touch()
    assert local_stages.latest_adapter(tmp_path).name == "checkpoint-10"


def test_stage_child_does_not_inherit_workspace_credential(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-fixture")
    monkeypatch.setenv("PYTHONPATH", "/opt/vllm_patches")
    env = worker.stage_environment(tmp_path)
    assert "HF_TOKEN" not in env
    assert env["PYTHONPATH"].endswith("/opt/vllm_patches")
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"


def test_sample_preflights_merged_model_before_upload_or_compute(tmp_path: Path, monkeypatch):
    source = tmp_path / "prompts.jsonl"
    source.touch()
    repo = "owner/halo-dop-work"
    path = "runs/merge-123456789abc/outputs/model"
    args = launcher.build_parser().parse_args(
        ["sample", "--input-path", str(source), "--model", f"hf://datasets/{repo}/{path}"]
    )
    request = launcher.build_request(args, "owner", "a1b2c3d4e5f6")
    api = Mock()
    api.list_jobs_hardware.return_value = [SimpleNamespace(name="l40sx1", unit_label="minute", unit_cost_usd=0.03)]
    api.repo_info.return_value = SimpleNamespace(private=True)
    api.file_exists.return_value = False
    upload = Mock()
    monkeypatch.setattr(launcher, "upload_request", upload)

    with pytest.raises(ValueError, match="Missing workspace artifact"):
        launcher.submit(api, request)
    api.file_exists.assert_called_once_with(repo, f"{path}/config.json", repo_type="dataset")
    upload.assert_not_called()
    api.run_job.assert_not_called()


@pytest.mark.parametrize("kind", ["model", "adapter"])
def test_sample_downloads_the_pinned_checkpoint_before_starting_an_isolated_child(tmp_path: Path, monkeypatch, kind):
    repo, prefix, revision = "owner/data", "runs/sample-123456789abc", "revision"
    checkpoint = f"runs/previous-123456789abc/outputs/{kind}"
    checkpoint_path = tmp_path / "input" / checkpoint
    checkpoint_path.mkdir(parents=True)
    if kind == "adapter":
        for name in worker.ADAPTER_FILES:
            (checkpoint_path / name).touch()
    prompts, output = tmp_path / "prompts.jsonl", tmp_path / "outputs"
    fetch_input = Mock(return_value=prompts)
    fetch_directory = Mock(return_value=checkpoint_path)
    run = Mock()
    monkeypatch.setenv("HF_TOKEN", "test-fixture")
    monkeypatch.setattr(worker, "fetch_input", fetch_input)
    monkeypatch.setattr(worker, "fetch_directory", fetch_directory)
    monkeypatch.setattr(worker.subprocess, "run", run)

    worker.sample(tmp_path, output, {kind: checkpoint, "arguments": ["--num-samples", "4"]}, repo, prefix, revision)

    fetch_input.assert_called_once_with(repo, prefix, revision, "input.jsonl")
    fetch_directory.assert_called_once_with(repo, revision, checkpoint, tmp_path / "input")
    assert run.call_args.args[0] == [
        sys.executable,
        "-m",
        "docs_over_priors.hf_jobs.sampling",
        str(prompts),
        str(output / "completions.jsonl"),
        "--num-samples",
        "4",
        f"--{kind}",
        str(checkpoint_path),
    ]
    assert "HF_TOKEN" not in run.call_args.kwargs["env"]
    assert run.call_args.kwargs["check"] is True


def test_download_refuses_to_replace_a_concurrent_writer(tmp_path: Path, monkeypatch):
    cached = tmp_path / "cached.json"
    cached.write_text('{"remote": true}', encoding="utf-8")
    destination = tmp_path / "result.json"
    destination.write_text('{"local": true}', encoding="utf-8")
    monkeypatch.setattr(workspace, "hf_hub_download", Mock(return_value=str(cached)))
    with pytest.raises(FileExistsError):
        workspace.download_artifact(Mock(), "owner/data", "result.json", destination, "revision")
    assert destination.read_text(encoding="utf-8") == '{"local": true}'


def test_eval_retrieves_partial_output_and_returns_failure(tmp_path: Path, monkeypatch, capsys):
    api = create_autospec(hub.HfApi, instance=True)
    api.repo_info.return_value = SimpleNamespace(private=True, sha="revision")
    api.file_exists.side_effect = [True, False]
    stage = SimpleNamespace(status=SimpleNamespace(stage="ERROR"), created_at=None, finished_at=None, durations=None)
    monkeypatch.setattr(launcher, "poll", Mock(return_value=stage))
    download = Mock()
    monkeypatch.setattr(launcher, "download_artifact", download)
    args = launcher.build_parser().parse_args(
        ["eval", "--out", str(tmp_path / "eval.json"), "--completions-out", str(tmp_path / "completions.jsonl")]
    )
    request = launcher.build_request(args, "owner", "a1b2c3d4e5f6")
    assert launcher.follow(api, request, "id", 0.03, cancel_on_exit=False) == 1
    assert "Job id ended with status ERROR" in capsys.readouterr().err
    download.assert_called_once_with(
        api, request.repo_id, f"{request.prefix}/outputs/result.json", tmp_path / "eval.json", "revision"
    )


def test_worker_publishes_a_failed_evals_partial_result_and_still_fails(tmp_path: Path, monkeypatch):
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(private=True)

    def crash_after_a_checkpoint(root, destination, options, repo_id, revision):
        (destination / "result.json").write_text('{"incomplete": true}', encoding="utf-8")
        return 1

    request = tmp_path / "request.json"
    request.write_text(json.dumps({"stage": "eval", "options": {}}), encoding="utf-8")
    monkeypatch.setattr(worker, "HfApi", Mock(return_value=api))
    monkeypatch.setattr(worker, "fetch_input", Mock(return_value=request))
    monkeypatch.setattr(worker, "preflight", Mock())
    monkeypatch.setattr(worker, "evaluate", crash_after_a_checkpoint)
    monkeypatch.setattr(worker.ctypes, "CDLL", Mock(return_value=SimpleNamespace(prctl=Mock(return_value=0))))
    monkeypatch.setattr(worker.sys, "argv", ["worker", "owner/data", "runs/eval-x", "revision", str(tmp_path)])
    with pytest.raises(SystemExit) as raised:
        worker.main()
    assert raised.value.code == 1
    upload = api.upload_folder.call_args.kwargs
    assert upload["path_in_repo"] == "runs/eval-x/outputs"
    assert (Path(upload["folder_path"]) / "result.json").is_file()


def test_bootstrap_propagates_worker_exit_status(tmp_path: Path, monkeypatch, capsys):
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(private=True)
    bundle = tmp_path / "source.zip"
    with ZipFile(bundle, "w") as archive:
        archive.writestr("docs_over_priors/__init__.py", "")
    monkeypatch.setattr(bootstrap, "HfApi", Mock(return_value=api))
    monkeypatch.setattr(bootstrap, "hf_hub_download", Mock(return_value=str(bundle)))
    monkeypatch.setattr(bootstrap.ctypes, "CDLL", Mock(return_value=SimpleNamespace(prctl=Mock(return_value=0))))
    monkeypatch.setattr(bootstrap.sys, "argv", ["bootstrap", "owner/data", "runs/eval", "revision"])
    child = Mock(side_effect=CalledProcessError(7, ["python", "-m", "docs_over_priors.hf_jobs.worker"]))
    monkeypatch.setattr(bootstrap.subprocess, "run", child)

    with pytest.raises(SystemExit) as failure:
        bootstrap.main()

    assert failure.value.code == 7
    assert "Job worker exited with status 7" in capsys.readouterr().err


def hub_error(status: int):
    response = httpx2.Response(status, request=httpx2.Request("GET", "https://huggingface.co/api/jobs"))
    return hub.errors.HfHubHTTPError(f"HTTP {status}", response=response)


@pytest.fixture
def fake_clock(monkeypatch):
    now = [0.0]
    delays = []

    def advance(seconds: float) -> None:
        delays.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(hub_retry, "sleep", advance)
    monkeypatch.setattr(hub_retry, "monotonic", lambda: now[0])
    return delays


def test_poller_survives_connection_resets_and_names_job_id(fake_clock, monkeypatch, capsys):
    api = create_autospec(hub.HfApi, instance=True)
    terminal = SimpleNamespace(status=SimpleNamespace(stage="COMPLETED"))
    reset = httpx2.ConnectError("[WinError 10054] An existing connection was forcibly closed by the remote host")
    api.inspect_job.side_effect = [reset, reset, terminal]
    monkeypatch.setattr(launcher, "sleep", Mock())
    assert launcher.poll(api, "job1", "owner", "merge") is terminal
    assert fake_clock == [5, 10]
    assert "--job-id job1" in capsys.readouterr().err


@pytest.mark.parametrize("error", [httpx2.ConnectError("reset"), hub_error(503)])
def test_persistent_failure_stops_at_the_bound_and_names_job_id(error, fake_clock, monkeypatch):
    api = create_autospec(hub.HfApi, instance=True)
    api.inspect_job.side_effect = error
    monkeypatch.setattr(launcher, "sleep", Mock())
    with pytest.raises(hub_retry.HubUnreachableError, match=r"--job-id job1") as failure:
        launcher.poll(api, "job1", "owner", "eval")
    assert failure.value.__cause__ is error
    assert 0 < sum(fake_clock) <= hub_retry.RETRY_BUDGET_SECONDS
    assert max(fake_clock) == hub_retry.MAX_DELAY_SECONDS


@pytest.mark.parametrize("status", [401, 404])
def test_non_transient_http_error_is_not_retried(status, fake_clock, monkeypatch):
    api = create_autospec(hub.HfApi, instance=True)
    api.inspect_job.side_effect = hub_error(status)
    monkeypatch.setattr(launcher, "sleep", Mock())
    with pytest.raises(hub.errors.HfHubHTTPError):
        launcher.poll(api, "job1", "owner", "train")
    assert api.inspect_job.call_count == 1
    assert fake_clock == []


def test_interrupt_is_not_swallowed_by_retry(fake_clock):
    operation = Mock(side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        hub_retry.retry_transient(operation, action="waiting", stage="train", job_id="job1")
    operation.assert_called_once_with()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (httpx2.ConnectError("reset"), True),
        (httpx2.ReadTimeout("slow"), True),
        (httpx2.RemoteProtocolError("closed"), True),
        (ConnectionResetError(), True),
        (TimeoutError(), True),
        (hub_error(429), True),
        (hub_error(502), True),
        (hub_error(401), False),
        (hub_error(404), False),
        (hub.errors.OfflineModeIsEnabled("offline"), False),
        (httpx2.ProxyError("proxy"), False),
        (ValueError("bad"), False),
    ],
)
def test_transient_classification(error, expected):
    assert hub_retry.is_transient(error) is expected


def test_failed_cache_lookup_is_transient_only_when_its_cause_is():
    transient = hub.errors.LocalEntryNotFoundError("lookup failed")
    transient.__cause__ = httpx2.ConnectError("reset")
    permanent = hub.errors.LocalEntryNotFoundError("lookup failed")
    permanent.__cause__ = hub_error(401)
    assert hub_retry.is_transient(transient)
    assert not hub_retry.is_transient(permanent)
    assert not hub_retry.is_transient(hub.errors.LocalEntryNotFoundError("offline"))


def test_final_download_retries_a_connection_reset(tmp_path: Path, fake_clock, monkeypatch, capsys):
    api = create_autospec(hub.HfApi, instance=True)
    api.repo_info.return_value = SimpleNamespace(private=True, sha="revision")
    terminal = SimpleNamespace(
        status=SimpleNamespace(stage="COMPLETED"), created_at=None, finished_at=None, durations=None
    )
    monkeypatch.setattr(launcher, "poll", Mock(return_value=terminal))
    download = Mock(side_effect=[httpx2.ReadError("reset"), None])
    monkeypatch.setattr(launcher, "download_artifact", download)
    args = launcher.build_parser().parse_args(["eval", "--out", str(tmp_path / "eval.json")])
    request = launcher.build_request(args, "owner", "a1b2c3d4e5f6")
    assert launcher.follow(api, request, "job1", 0.03, cancel_on_exit=False) == 0
    assert download.call_count == 2
    assert fake_clock == [5]
    assert "--job-id job1" in capsys.readouterr().err


def test_main_reports_unreachable_hub_with_failure_status(tmp_path: Path, fake_clock, monkeypatch, capsys):
    api = Mock()
    api.whoami.return_value = {"name": "owner"}
    api.inspect_job.side_effect = httpx2.ConnectError("reset")
    monkeypatch.setattr(launcher, "HfApi", Mock(return_value=api))
    monkeypatch.setenv("HF_TOKEN", "test-fixture")
    monkeypatch.setattr(launcher.sys, "argv", ["hf_jobs", "merge", "--job-id", "job1"])
    assert launcher.main() == 1
    assert "--job-id job1" in capsys.readouterr().err


ADAPTER_PATH = "runs/sft_reference-a1b2c3d4e5f6/outputs/adapter"


def run_eval_stage(tmp_path: Path, monkeypatch, options: dict, adapter_files=worker.ADAPTER_FILES) -> list[str]:
    commands = []

    def fake_fetch(repo_id, revision, path, work):
        directory = work / path
        directory.mkdir(parents=True)
        for name in adapter_files:
            (directory / name).touch()
        return directory

    monkeypatch.setattr(worker, "fetch_directory", fake_fetch)
    monkeypatch.setattr(
        worker.subprocess, "run", lambda command, **kwargs: commands.append(command) or Mock(returncode=0)
    )
    (tmp_path / "outputs").mkdir()
    worker.evaluate(tmp_path, tmp_path / "outputs", options, "owner/work", "revision")
    return commands[0]


def eval_options(**extra) -> dict:
    return {
        "model": worker.BASE_MODEL,
        "workspace_model": False,
        "adapter": None,
        "arguments": ["--n", "8"],
        "save_completions": False,
        **extra,
    }


def test_eval_hands_a_downloaded_adapter_and_its_uri_to_the_evaluator(tmp_path: Path, monkeypatch):
    command = run_eval_stage(tmp_path, monkeypatch, eval_options(adapter=ADAPTER_PATH))
    adapter_dir = tmp_path / "input" / ADAPTER_PATH
    assert command[command.index("--model") + 1] == worker.BASE_MODEL
    assert command[command.index("--adapter") + 1] == str(adapter_dir)
    assert command[command.index("--adapter-label") + 1] == f"hf://datasets/owner/work/{ADAPTER_PATH}"


def test_eval_without_an_adapter_passes_no_adapter_flags(tmp_path: Path, monkeypatch):
    command = run_eval_stage(tmp_path, monkeypatch, eval_options())
    assert "--adapter" not in command and "--adapter-label" not in command


def test_eval_refuses_an_incomplete_adapter_before_running_the_evaluator(tmp_path: Path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="complete LoRA checkpoint"):
        run_eval_stage(
            tmp_path, monkeypatch, eval_options(adapter=ADAPTER_PATH), adapter_files=("adapter_config.json",)
        )


@pytest.mark.parametrize("stage", ["eval", "sample"])
def test_submit_requires_the_adapter_config_in_the_workspace(tmp_path: Path, stage):
    api = create_autospec(hub.HfApi, instance=True)
    api.list_jobs_hardware.return_value = [SimpleNamespace(name="l40sx1", unit_label="minute", unit_cost_usd=0.01)]
    api.repo_info.return_value = SimpleNamespace(private=True)
    api.file_exists.return_value = False
    arguments = [stage, "--adapter", f"hf://datasets/owner/halo-dop-work/{ADAPTER_PATH}"]
    if stage == "sample":
        source = tmp_path / "prompts.jsonl"
        source.touch()
        arguments += ["--input-path", str(source)]
    args = launcher.build_parser().parse_args(arguments)
    request = launcher.build_request(args, "owner", "a1b2c3d4e5f6")
    with pytest.raises(ValueError, match=f"Missing workspace artifact: {ADAPTER_PATH}/adapter_config.json"):
        launcher.submit(api, request)
    api.create_commit.assert_not_called()
    api.run_job.assert_not_called()
