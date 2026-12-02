"""Verify stage requests can be handed off without local paths or credentials."""

from pathlib import Path

import pytest

from docs_over_priors.hf_jobs.cli import build_parser, build_request
from docs_over_priors.hf_jobs.stages import BASE_MODEL, build_artifact_uri, validate_artifact

RUN_ID = "a1b2c3d4e5f6"


def test_smoke_forwards_eval_options_without_enabling_cua(tmp_path: Path):
    out = tmp_path / "result.json"
    completions = tmp_path / "scored.jsonl"
    args = build_parser().parse_args(
        [
            "eval",
            "--seeds",
            "0",
            "--n",
            "8",
            "--cua-n",
            "0",
            "--batch-size",
            "1",
            "--presentation",
            "mixed",
            "--out",
            str(out),
            "--completions-out",
            str(completions),
        ]
    )
    request = build_request(args, "example", RUN_ID)
    assert request.options["model"] == BASE_MODEL
    assert request.options["save_completions"] is True
    assert request.options["arguments"][:6] == ["--seeds", "0", "--n", "8", "--difficulty", "3"]
    assert request.options["arguments"][-4:] == ["--cua-n", "0", "--cua-samples", "1"]
    assert "--external" not in request.options["arguments"]
    assert request.downloads == {"result.json": out, "completions.jsonl": completions}
    assert str(tmp_path) not in str(request.options)


@pytest.mark.parametrize(("sample_args", "sample_count"), [([], "1"), (["--cua-samples", "5"], "5")])
def test_forwards_cua_samples_to_eval_worker(tmp_path: Path, sample_args: list[str], sample_count: str):
    args = build_parser().parse_args(
        ["eval", "--external", "code_update_arena", "--out", str(tmp_path / "result.json"), *sample_args]
    )
    request = build_request(args, "example", RUN_ID)

    arguments = request.options["arguments"]
    index = arguments.index("--cua-samples")
    assert arguments[index + 1] == sample_count


def test_external_takes_a_comma_list_and_repeated_flags_and_forwards_each_name(tmp_path: Path):
    args = build_parser().parse_args(
        ["eval", "--external", "natural,general", "--external", "humaneval", "--out", str(tmp_path / "result.json")]
    )
    arguments = build_request(args, "example", RUN_ID).options["arguments"]
    forwarded = [arguments[index + 1] for index, name in enumerate(arguments) if name == "--external"]
    assert forwarded == ["natural", "general", "humaneval"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval", "--external", "general,nope"])


def test_stage_artifact_uri_is_scoped_to_workspace_and_kind():
    repo_id = "example/halo-dop-work"
    path = f"runs/train-{RUN_ID}/outputs/adapter"
    artifact = build_artifact_uri(repo_id, path)
    assert validate_artifact(artifact, repo_id, "adapter") == path
    for value, repo, leaf in (
        (artifact, "another/halo-dop-work", "adapter"),
        (artifact, repo_id, "model"),
        (path.replace("outputs", "../outputs"), repo_id, "adapter"),
    ):
        with pytest.raises(ValueError, match="Expected a"):
            validate_artifact(value, repo, leaf)


def test_train_preserves_local_input_and_safe_remote_options(tmp_path: Path):
    dataset = tmp_path / "offline.jsonl"
    dataset.touch()
    args = build_parser().parse_args(
        ["train", "--dataset-path", str(dataset), "--config-name", "grpo_offline", "--max-steps", "4"]
    )
    request = build_request(args, "example", RUN_ID)
    assert request.prefix == f"runs/grpo_offline-{RUN_ID}"
    assert request.input_path == dataset
    assert request.options == {"config_name": "grpo_offline", "max_steps": 4}
    assert request.flavor == "h200"


def test_does_not_overwrite_existing_local_result(tmp_path: Path):
    out = tmp_path / "eval.json"
    out.touch()
    args = build_parser().parse_args(["eval", "--out", str(out)])
    with pytest.raises(ValueError, match="do not exist"):
        build_request(args, "example", RUN_ID)


def test_rejects_workspace_paths_in_credential_directory(tmp_path: Path):
    args = build_parser().parse_args(["eval", "--out", str(tmp_path / "_keys" / "result.json")])
    with pytest.raises(ValueError, match="outside the credential directory"):
        build_request(args, "example", RUN_ID)
