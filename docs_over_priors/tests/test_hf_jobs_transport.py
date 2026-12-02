"""Regression checks for the Jobs SDK and private dataset boundary."""

from importlib import import_module
from pathlib import Path
from subprocess import CalledProcessError
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec
from zipfile import ZipFile

import pytest

hub = pytest.importorskip("huggingface_hub")
bootstrap = import_module("docs_over_priors.hf_jobs.bootstrap")
launcher = import_module("docs_over_priors.hf_jobs.__main__")
workspace = import_module("docs_over_priors.hf_jobs.workspace")
worker = import_module("docs_over_priors.hf_jobs.worker")


def test_poller_uses_job_id_as_keyword(monkeypatch):
    api = create_autospec(hub.HfApi, instance=True)
    terminal = SimpleNamespace(status=SimpleNamespace(stage="COMPLETED"))
    api.inspect_job.side_effect = [SimpleNamespace(status=None), terminal]
    monkeypatch.setattr(launcher, "sleep", Mock())
    assert launcher.poll(api, "id", "owner") is terminal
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


def test_budget_estimate_rounds_up_to_billable_minute():
    assert launcher.estimated_cost(61, 0.03) == pytest.approx(0.06)


def test_merge_selects_latest_complete_adapter(tmp_path: Path):
    for step in (2, 10, 20):
        path = tmp_path / f"checkpoint-{step}"
        path.mkdir()
        for name in worker.ADAPTER_FILES:
            if step != 20 or name != "trainer_state.json":
                (path / name).touch()
    assert worker.latest_adapter(tmp_path).name == "checkpoint-10"


def test_stage_child_does_not_inherit_workspace_credential(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-fixture")
    monkeypatch.setenv("PYTHONPATH", "/opt/vllm_patches")
    env = worker.stage_environment(tmp_path)
    assert "HF_TOKEN" not in env
    assert env["PYTHONPATH"].endswith("/opt/vllm_patches")
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"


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
