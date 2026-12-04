"""The Modal launcher's recipe registry and override forwarding; needs the Modal SDK, and WhiteHalo for the request."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest

from docs_over_priors.recipes import RECIPES

HAS_MODAL = find_spec("modal") is not None
HAS_WHITEHALO = find_spec("whitehalo") is not None

if HAS_MODAL:
    from docs_over_priors.modal import train_halo

yaml = pytest.importorskip("yaml", reason="PyYAML is not installed in every test environment")
pytestmark = pytest.mark.skipif(not HAS_MODAL, reason="the Modal launcher imports the Modal SDK")

VALUES = {"model_name_or_path": "m", "output_dir": "/tmp/out", "dataset": ["/tmp/d.jsonl"], "kl_beta": 0.0}


class FakeParser:
    def __init__(self):
        self.argv = None

    def load_values(self, argv):
        self.argv = argv
        recipe = yaml.safe_load(Path(argv[0]).read_text(encoding="utf-8"))
        return {**recipe, "kl_beta": 0.05, "learning_rate": 3e-6, "toolkit_default": 1}


def test_overrides_are_cast_by_halo_and_only_their_keys_join_the_values(monkeypatch):
    parser = FakeParser()
    monkeypatch.setattr(train_halo, "build_recipe_parser", lambda name: parser)
    merged = train_halo.apply_overrides("grpo_offline", VALUES, ("kl_beta=0.05", "learning_rate=3e-6"))
    assert merged == {**VALUES, "kl_beta": 0.05, "learning_rate": 3e-6}
    assert parser.argv[1:] == ["--kl_beta=0.05", "--learning_rate=3e-6"]
    assert VALUES["kl_beta"] == 0.0


def test_no_overrides_leaves_the_values_and_never_builds_a_parser(monkeypatch):
    monkeypatch.setattr(train_halo, "build_recipe_parser", pytest.fail)
    assert train_halo.apply_overrides("grpo_offline", VALUES, ()) is VALUES


def test_the_token_counter_is_chosen_by_the_recipe_objective():
    assert {recipe.objective for recipe in RECIPES.values()} == set(train_halo.TOKEN_COUNTERS)
    assert train_halo.TOKEN_COUNTERS["grpo"] is train_halo.count_grpo_tokens
    assert train_halo.TOKEN_COUNTERS["sft"] is train_halo.count_sft_tokens


def test_an_unknown_config_is_refused_at_load():
    with pytest.raises(ValueError, match="grpo_offline"):
        train_halo.load_config("grpo_online", "", "run-1", 0)


@pytest.mark.parametrize("overrides", ["kl_beta", "kl_beta=0.05;id", "output_dir=x", "kl_beta=1,kl_beta=2", "a=1,"])
def test_the_entry_point_refuses_bad_overrides_before_any_remote_call(monkeypatch, overrides):
    monkeypatch.setattr(train_halo, "check_configs", pytest.fail)
    with pytest.raises(ValueError):
        train_halo.main.info.raw_f(stage="check", config_name="grpo_offline", overrides=overrides)


def test_the_entry_point_forwards_sorted_overrides_to_check_then_train(monkeypatch):
    calls = []
    check = SimpleNamespace(remote=lambda *args: calls.append(("check", args)) or {})
    train = SimpleNamespace(
        with_options=lambda **kwargs: SimpleNamespace(remote=lambda *args: calls.append(("train", args)) or {})
    )
    monkeypatch.setattr(train_halo, "check_configs", check)
    monkeypatch.setattr(train_halo, "train", train)
    train_halo.main.info.raw_f(
        stage="train",
        config_name="grpo_offline",
        dataset_path="data/x.jsonl",
        output_name="run-1",
        overrides="learning_rate=3e-6,kl_beta=0.05",
    )
    expected = ("grpo_offline", "data/x.jsonl", "run-1", 0, ("kl_beta=0.05", "learning_rate=3e-6"))
    assert calls == [("check", expected), ("train", expected)]


def test_merge_adapter_merges_a_volume_folder_and_never_trains(monkeypatch):
    calls = []
    merge = SimpleNamespace(
        with_options=lambda **kwargs: SimpleNamespace(remote=lambda *args: calls.append(("merge-adapter", args)) or {})
    )
    monkeypatch.setattr(train_halo, "merge_adapter", merge)
    monkeypatch.setattr(train_halo, "check_configs", pytest.fail)
    monkeypatch.setattr(train_halo, "train", pytest.fail)
    monkeypatch.setattr(train_halo, "merge", pytest.fail)
    train_halo.main.info.raw_f(stage="merge-adapter", adapter_path="adapters/queue-soup", output_name="queue-soup")
    assert calls == [("merge-adapter", ("adapters/queue-soup", "queue-soup"))]


@pytest.mark.parametrize(
    ("stage", "adapter_path", "message"),
    [
        ("merge-adapter", "", "--adapter-path goes with --stage merge-adapter"),
        ("merge", "adapters/x", "--adapter-path goes with --stage merge-adapter"),
        ("merge-adapter", "../escape", "must be a POSIX path inside halo-dop-smoke"),
        ("merge-adapter", "/etc/x", "must point inside /mnt/halo"),
    ],
)
def test_merge_adapter_refuses_a_missing_or_escaping_path_before_any_remote_call(
    monkeypatch, stage, adapter_path, message
):
    for name in ("merge_adapter", "merge", "check_configs", "train"):
        monkeypatch.setattr(train_halo, name, pytest.fail)
    with pytest.raises(ValueError, match=message):
        train_halo.main.info.raw_f(stage=stage, adapter_path=adapter_path, output_name="queue-soup")


@pytest.mark.skipif(not HAS_WHITEHALO, reason="requires the WhiteHalo SDK")
def test_launch_request_carries_the_registered_method_and_overrides_as_halo_flags():
    wh = train_halo.wh
    request = train_halo.build_launch_request(
        "grpo_offline", SimpleNamespace(), ("kl_beta=0.05", "learning_rate=3e-6")
    )
    assert request.method == wh.TrainingMethod.GRPO_OFFLINE
    assert request.nproc == 1
    assert [override.to_cli_arg() for override in request.overrides] == ["--kl_beta=0.05", "--learning_rate=3e-6"]
    assert train_halo.build_launch_request("sft_rft", SimpleNamespace(), ()).method == wh.TrainingMethod.SFT
