"""Verify stage requests can be handed off without local paths or credentials."""

from pathlib import Path

import pytest

from docs_over_priors.hf_jobs.cli import build_parser, build_request
from docs_over_priors.hf_jobs.stages import BASE_MODEL, build_artifact_uri, validate_artifact

RUN_ID = "a1b2c3d4e5f6"


def test_dpo_train_request_uses_the_local_pairs_file(tmp_path: Path):
    pairs = tmp_path / "pairs.jsonl"
    pairs.touch()
    args = build_parser().parse_args(["train", "--config-name", "dpo_prior", "--dataset-path", str(pairs)])
    request = build_request(args, "example", RUN_ID)
    assert request.input_path == pairs
    assert request.options == {"config_name": "dpo_prior", "max_steps": 0, "overrides": []}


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


@pytest.mark.parametrize(
    ("pool_args", "pools"), [([], "stdlib"), (["--pools", "numpy"], "numpy"), (["--pools", "all"], "all")]
)
def test_forwards_the_pools_to_the_eval_worker(tmp_path: Path, pool_args: list[str], pools: str):
    args = build_parser().parse_args(["eval", "--out", str(tmp_path / "result.json"), *pool_args])
    arguments = build_request(args, "example", RUN_ID).options["arguments"]
    assert arguments[arguments.index("--pools") + 1] == pools


def test_an_unknown_pool_is_refused_before_a_job_is_built():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval", "--pools", "pandas"])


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


@pytest.mark.parametrize("model", ["base", f"hf://datasets/example/halo-dop-work/runs/merge-{RUN_ID}/outputs/model"])
def test_sample_accepts_base_or_merged_model(tmp_path: Path, model: str):
    prompts = tmp_path / "prompts.jsonl"
    prompts.touch()
    output = tmp_path / "samples.jsonl"
    args = build_parser().parse_args(["sample", "--model", model, "--input-path", str(prompts), "--out", str(output)])
    request = build_request(args, "example", RUN_ID)

    assert request.options["model"] == (None if model == "base" else f"runs/merge-{RUN_ID}/outputs/model")
    assert request.options["adapter"] is None
    arguments = request.options["arguments"]
    assert dict(zip(arguments[::2], arguments[1::2], strict=True)) == {
        "--num-prompts": "0",
        "--num-samples": "4",
        "--temperature": "0.7",
        "--max-tokens": "700",
        "--max-model-len": "4096",
        "--chunk-size": "512",
        "--seed": "0",
    }
    assert request.input_path == prompts
    assert request.downloads == {"completions.jsonl": output}


def test_sample_refuses_models_outside_the_workspace_and_unsupported_context(tmp_path: Path):
    prompts = tmp_path / "prompts.jsonl"
    prompts.touch()
    common = ["sample", "--input-path", str(prompts), "--model"]
    path = f"runs/merge-{RUN_ID}/outputs/model"
    parser = build_parser()
    with pytest.raises(ValueError, match="selected workspace"):
        build_request(parser.parse_args([*common, build_artifact_uri("other/repo", path)]), "example", RUN_ID)
    with pytest.raises(ValueError, match="16384"):
        model = build_artifact_uri("example/halo-dop-work", path)
        build_request(parser.parse_args([*common, model, "--max-model-len", "16385"]), "example", RUN_ID)


def test_train_preserves_local_input_and_safe_remote_options(tmp_path: Path):
    dataset = tmp_path / "offline.jsonl"
    dataset.touch()
    args = build_parser().parse_args(
        ["train", "--dataset-path", str(dataset), "--config-name", "grpo_offline", "--max-steps", "4"]
    )
    request = build_request(args, "example", RUN_ID)
    assert request.prefix == f"runs/grpo_offline-{RUN_ID}"
    assert request.input_path == dataset
    assert request.options == {"config_name": "grpo_offline", "max_steps": 4, "overrides": []}
    assert request.flavor == "h200"


def train_request(tmp_path: Path, *extra: str):
    dataset = tmp_path / "input.jsonl"
    dataset.touch()
    args = build_parser().parse_args(
        ["train", "--dataset-path", str(dataset), "--config-name", "grpo_offline", *extra]
    )
    return build_request(args, "example", RUN_ID)


def test_train_forwards_repeated_overrides_sorted_and_keeps_the_artifact_prefix(tmp_path: Path):
    request = train_request(tmp_path, "--override", "learning_rate=3e-6", "--override", "kl_beta=0.05")
    assert request.options["overrides"] == ["kl_beta=0.05", "learning_rate=3e-6"]
    assert request.prefix == f"runs/grpo_offline-{RUN_ID}"


@pytest.mark.parametrize(
    "override",
    ["kl_beta", "kl_beta=0.05;id", "kl_beta=$(id)", "kl beta=0.05", "output_dir=x", "push_to_hub=true", "kl_beta="],
)
def test_train_refuses_a_malformed_or_reserved_override(tmp_path: Path, override: str, capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--override", override])
    assert "--override" in capsys.readouterr().err


def test_train_refuses_a_repeated_override_key(tmp_path: Path):
    with pytest.raises(ValueError, match="distinct"):
        train_request(tmp_path, "--override", "kl_beta=0.05", "--override", "kl_beta=0.1")


def test_only_the_train_stage_takes_overrides():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["merge", "--override", "kl_beta=0.05"])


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


ADAPTER_URI = build_artifact_uri("example/halo-dop-work", f"runs/sft_reference-{RUN_ID}/outputs/adapter")
MERGED_URI = build_artifact_uri("example/halo-dop-work", f"runs/merge-{RUN_ID}/outputs/model")


def test_sample_forwards_an_adapter_beside_the_base(tmp_path: Path):
    prompts = tmp_path / "prompts.jsonl"
    prompts.touch()
    args = build_parser().parse_args(
        ["sample", "--model", "base", "--adapter", ADAPTER_URI, "--input-path", str(prompts)]
    )
    options = build_request(args, "example", RUN_ID).options
    assert options["adapter"] == f"runs/sft_reference-{RUN_ID}/outputs/adapter"
    assert options["model"] is None
    assert "--adapter" not in options["arguments"]


@pytest.mark.parametrize(
    ("model", "adapter", "error"),
    [
        (MERGED_URI, ADAPTER_URI, "requires --model base"),
        ("base", MERGED_URI, "adapter artifact URI"),
        ("base", ADAPTER_URI.replace("example/", "other/"), "selected workspace"),
    ],
)
def test_sample_refuses_incompatible_adapter_requests(tmp_path: Path, model: str, adapter: str, error: str):
    prompts = tmp_path / "prompts.jsonl"
    prompts.touch()
    args = build_parser().parse_args(["sample", "--model", model, "--adapter", adapter, "--input-path", str(prompts)])
    with pytest.raises(ValueError, match=error):
        build_request(args, "example", RUN_ID)


def eval_request(tmp_path: Path, *extra: str):
    args = build_parser().parse_args(["eval", "--out", str(tmp_path / "result.json"), *extra])
    return build_request(args, "example", RUN_ID)


def test_eval_forwards_an_adapter_as_a_workspace_path_on_the_base_model(tmp_path: Path):
    options = eval_request(tmp_path, "--adapter", ADAPTER_URI).options
    assert options["adapter"] == f"runs/sft_reference-{RUN_ID}/outputs/adapter"
    assert options["model"] == BASE_MODEL and options["workspace_model"] is False
    assert "--adapter" not in options["arguments"]


def test_eval_without_an_adapter_requests_none(tmp_path: Path):
    assert eval_request(tmp_path).options["adapter"] is None


def test_eval_accepts_the_adapter_beside_the_explicit_base_model_id(tmp_path: Path):
    options = eval_request(tmp_path, "--model", BASE_MODEL, "--adapter", ADAPTER_URI).options
    assert options["adapter"] and options["model"] == BASE_MODEL


@pytest.mark.parametrize("model", [MERGED_URI, "some-org/merged-model"])
def test_eval_refuses_an_adapter_on_top_of_a_merged_model(tmp_path: Path, model: str):
    with pytest.raises(ValueError, match="use --model base"):
        eval_request(tmp_path, "--model", model, "--adapter", ADAPTER_URI)


def test_eval_refuses_an_adapter_that_is_not_an_adapter_artifact_of_the_workspace(tmp_path: Path):
    for value in (MERGED_URI, ADAPTER_URI.replace("example/", "another/")):
        with pytest.raises(ValueError, match="Expected a adapter artifact URI"):
            eval_request(tmp_path, "--adapter", value)


def test_eval_still_takes_a_merged_workspace_model_without_an_adapter(tmp_path: Path):
    options = eval_request(tmp_path, "--model", MERGED_URI).options
    assert options["workspace_model"] is True and options["adapter"] is None
