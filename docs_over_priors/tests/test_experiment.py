"""The experiment orchestrator and its report, driven by a fake command runner: no Modal, no network, no GPU."""

import json
import os
import runpy
import sys
import threading
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from subprocess import CompletedProcess
from types import ModuleType, SimpleNamespace

import pytest

from docs_over_priors.build.cli import write_jsonl
from docs_over_priors.build.generation import generate_dataset
from docs_over_priors.build.splits import SEED_RANGES, SEEDS_PER_RUN, split_pairs
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.cli import main as data_pipeline_main
from docs_over_priors.data_pipeline.leakage import LeakageError, check_train_items, prompt_fingerprint
from docs_over_priors.data_pipeline.records import read_jsonl
from docs_over_priors.data_pipeline.reference_sft import reference_answer
from docs_over_priors.data_pipeline.stage_inputs import scoring_rows
from docs_over_priors.eval import libevol
from docs_over_priors.eval.run_eval import EXTERNAL_EVALS
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.pandas_surface import NUMPY_VERSION
from docs_over_priors.harness.pandas_surface import VERSION as PANDAS_VERSION
from docs_over_priors.harness.scoring import score_response
from docs_over_priors.modal import experiment as exp
from docs_over_priors.modal import experiment_report as report
from docs_over_priors.modal import replay_datasets

REPO_ROOT = Path(__file__).resolve().parents[2]
KEYS = "keys-wrapper.ps1"
SLICE_NAMES = ("unseen_family_mutated", "seen_family_mutated", "mutated", "control")
PARALLEL_WAIT_SECONDS = 20
RATE_LIMIT_TEXT = "App create rate limit exceeded. Please wait and retry."


def eval_fixture(
    offset: float = 0.0,
    external: str | None = "ok",
    presentation: str = "module",
    natural: str | None = None,
    pools: str = "stdlib",
) -> dict:
    """A result JSON shaped like `run_eval`'s: four slices, the CodeUpdateArena conditions and, if asked, the natural
    slice."""
    result = {
        "settings": {"presentation": presentation, "pools": pools},
        "slices": {name: {"mean": 0.5 + offset, "std": 0.02} for name in SLICE_NAMES},
        "external": {},
    }
    if external is not None:
        conditions = {
            "documented": {"upass": {"rate": 0.4 + offset}, "pass": {"rate": 0.6 + offset}},
            "undocumented": {"upass": {"rate": 0.02}, "pass": {"rate": 0.5}},
        }
        result["external"][exp.EXTERNAL_EVAL] = (
            {"status": "ok", "conditions": conditions, "references": {"scorable": 143}}
            if external == "ok"
            else {"status": external, "reason": "no network"}
        )
    if natural == "ok":
        pooled = {"passed": 7, "total": 18, "rate": 7 / 18, "wilson95": [0.2, 0.6]}
        result["external"][exp.NATURAL_EVAL] = {
            "status": "ok",
            "items": 18,
            "pass": {"per_seed": [0.3 + offset, 0.4 + offset], "mean": 0.35 + offset, "std": 0.07, "pooled": pooled},
        }
    elif natural is not None:
        result["external"][exp.NATURAL_EVAL] = {"status": natural, "reason": "broken"}
    return result


def synthetic_item(split: str, level: int, seed: int, index: int) -> dict:
    family, function = sorted(split_pairs(split))[0]
    item_id = f"{family}-{function}-d{level}-{seed}-{index}"
    return {
        "id": item_id,
        "seed": SEED_RANGES[split].start + seed * SEEDS_PER_RUN + index,
        "split": split,
        "family": family,
        "function": function,
        "control": False,
        "meta": {"steps": [], "difficulty": level},
        "prompt": [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": f"task {item_id}"}],
        "shim_source": "x = 1",
        "tests": "assert True",
        "reference_solution": "def solve():\n    return 1",
    }


def option(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class FakeRunner:
    """Stands in for every subprocess: item generation, Modal calls and, unmodified, the data pipeline."""

    def __init__(
        self,
        fail_on: str | None = None,
        external: str | None = "ok",
        barrier_parties: int = 0,
        natural: str | None = "ok",
        rate_limit: str | None = None,
        rate_limit_times: int = 1,
    ):
        self.calls: list[list[str]] = []
        self.environments: list[dict[str, str]] = []
        self.fail_on, self.external, self.natural = fail_on, external, natural
        self.rate_limit, self.rate_limits_left = rate_limit, rate_limit_times
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(barrier_parties) if barrier_parties else None
        self.prompts_file: Path | None = None
        self.fetched: list[list[str]] = []
        self.samples_per_prompt = 0

    def __call__(self, argv, log_path: Path, environment) -> int:
        argv = list(argv)
        with self.lock:
            self.calls.append(argv)
            self.environments.append(dict(environment))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write("fake log\n")
            if self.rate_limited(" ".join(argv)):
                log.write(f"Error: {RATE_LIMIT_TEXT}\n")
                return 1
        if self.fail_on and self.fail_on in " ".join(argv):
            return 1
        if argv[0] == sys.executable:
            return self.local(argv)
        return self.modal(argv)

    def rate_limited(self, command: str) -> bool:
        """Refuse the first `rate_limit_times` launches whose command holds `rate_limit`, as Modal does."""
        with self.lock:
            if self.rate_limit and self.rate_limit in command and self.rate_limits_left > 0:
                self.rate_limits_left -= 1
                return True
        return False

    def local(self, argv: list[str]) -> int:
        if argv[2] == "docs_over_priors.data_pipeline":
            return data_pipeline_main(argv[3:])
        split, seed, level = option(argv, "--split"), int(option(argv, "--seed")), int(option(argv, "--difficulty"))
        rows = [synthetic_item(split, level, seed, index) for index in range(int(option(argv, "--n")))]
        Path(option(argv, "--out")).parent.mkdir(parents=True, exist_ok=True)
        Path(option(argv, "--out")).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return 0

    def modal(self, argv: list[str]) -> int:
        joined = " ".join(argv)
        if "sample_vllm.py" in joined:
            self.prompts_file = Path(option(argv, "--input-path"))
            self.samples_per_prompt = int(option(argv, "--num-samples"))
        elif "volume get" in joined and "eval_out/" in joined:
            self.fetched.append(argv[argv.index("get") + 1 : argv.index("get") + 4])
            Path(argv[argv.index("get") + 3]).write_text('{"id": "x"}\n', encoding="utf-8")
        elif "volume get" in joined:
            self.write_samples(Path(argv[argv.index("get") + 3]))
        elif "score_batch.py" in joined:
            self.write_scores(Path(option(argv, "--input-path")), Path(option(argv, "--output-path")))
        elif "--stage train" in joined and self.barrier is not None:
            self.barrier.wait(timeout=PARALLEL_WAIT_SECONDS)
        elif "run_eval.py" in joined:
            target = Path(option(argv, "--out"))
            requested = option(argv, "--external").split(",") if "--external" in argv else []
            result = eval_fixture(
                external=self.external,
                presentation=option(argv, "--presentation"),
                pools=option(argv, "--pools"),
                natural=self.natural if exp.NATURAL_EVAL in requested else None,
            )
            target.write_text(json.dumps(result), encoding="utf-8")
        return 0

    def write_samples(self, target: Path) -> None:
        ids = [row["id"] for row in read_jsonl(self.prompts_file)]
        completions = [f"```python\ndef solve():\n    return {index}\n```" for index in range(self.samples_per_prompt)]
        target.write_text(
            "".join(json.dumps({"id": i, "completions": completions}) + "\n" for i in ids), encoding="utf-8"
        )

    @staticmethod
    def write_scores(source: Path, target: Path) -> None:
        lines = []
        for row in read_jsonl(source):
            for index, _ in enumerate(row["completions"]):
                passed = index % 2 == 0
                lines.append(json.dumps({"id": row["id"], "index": index, "passed": passed, "status": "x"}))
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def commands(self, needle: str) -> list[list[str]]:
        return [argv for argv in self.calls if needle in " ".join(argv)]

    def environment_of(self, argv: list[str]) -> dict[str, str]:
        """The extra environment this exact call was launched with."""
        return self.environments[self.calls.index(argv)]


# Every wait of every experiment in a test lands here instead of blocking it.
experiment_sleeps: list[float] = []


@pytest.fixture(autouse=True)
def clear_sleeps():
    experiment_sleeps.clear()


@pytest.fixture
def modal_eval(monkeypatch, tmp_path):
    volume = SimpleNamespace(reload=lambda: None, commit=lambda: None)
    image = SimpleNamespace(imports=nullcontext)
    for method in ("entrypoint", "env", "pip_install", "add_local_dir"):
        setattr(image, method, lambda *args, **kwargs: image)
    # What the script asks of its image, for the tests of what the container sets.
    image.environment = {}
    image.env = lambda values: image.environment.update(values) or image
    image.packages = []
    image.pip_install = lambda *packages: image.packages.extend(packages) or image

    def local_function(**kwargs):
        def decorate(function):
            function.remote = function
            return function

        return decorate

    modal = ModuleType("modal")
    modal.App = lambda name: SimpleNamespace(function=local_function, local_entrypoint=local_function)
    modal.Image = SimpleNamespace(from_registry=lambda name: image)
    modal.Volume = SimpleNamespace(from_name=lambda *args, **kwargs: volume)
    modal.is_local = lambda: True
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = None
    for module in (modal, hub, ModuleType("torch"), ModuleType("transformers")):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    main = runpy.run_path(str(REPO_ROOT / "docs_over_priors/modal/run_eval.py"))["main"]
    namespace = main.__globals__
    monkeypatch.setitem(namespace, "VOLUME_MOUNT", tmp_path.as_posix())
    return namespace


def parse(tmp_path: Path, *extra: str, methods: tuple[str, ...] = ("ref", "rft", "grpo")) -> exp.Settings:
    argv = [
        "--name", "unit", "--items-per-level", "4", "--levels", "2", "3", "--seed-base", "7", "--k", "4",
        "--methods", *methods, "--results-root", str(tmp_path), "--keys-script", KEYS, "--cua-n", "20",
        "--eval-seeds", "0", "1", "--eval-n", "6", "--max-steps", "4", *extra,
    ]  # fmt: skip
    return exp.settings_from_args(exp.build_parser().parse_args(argv))


def make_experiment(settings: exp.Settings, runner: FakeRunner, confirm=lambda question: False):
    messages: list[str] = []
    experiment = exp.Experiment(settings, runner, confirm=confirm, out=messages.append, sleep=experiment_sleeps.append)
    return experiment, messages


def write_replay(path: Path, count: int, system: str = SYSTEM_MESSAGE) -> Path:
    rows = [
        {
            "prompt": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"general task {index}"},
                {"role": "assistant", "content": f"```python\nprint({index})\n```"},
            ]
        }
        for index in range(count)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


class TestValidation:
    @pytest.mark.parametrize("name", ["rft-v1", "a", "exp2-big-run"])
    def test_accepts_plain_names(self, name):
        assert exp.validate_name(name) == name

    @pytest.mark.parametrize(
        "name", ["", "Upper", "under_score", "-lead", "trail-", "double--dash", "a" * 41, "../x", "a b"]
    )
    def test_refuses_other_names(self, name):
        with pytest.raises(exp.ExperimentError):
            exp.validate_name(name)

    def test_results_folder_must_be_outside_the_repository(self):
        with pytest.raises(exp.ExperimentError, match="outside the repository"):
            exp.validate_results_dir(REPO_ROOT / "results", "unit")

    def test_results_folder_refuses_the_keys_directory(self, tmp_path):
        with pytest.raises(exp.ExperimentError, match="_keys"):
            exp.validate_results_dir(tmp_path / "_keys", "unit")

    def test_extra_sft_must_be_an_existing_jsonl_outside_keys(self, tmp_path):
        with pytest.raises(exp.ExperimentError, match="existing .jsonl"):
            exp.validate_extra_sft([tmp_path / "missing.jsonl"])
        text = tmp_path / "rows.txt"
        text.write_text("{}", encoding="utf-8")
        with pytest.raises(exp.ExperimentError, match="existing .jsonl"):
            exp.validate_extra_sft([text])
        hidden = tmp_path / "_keys"
        hidden.mkdir()
        with pytest.raises(exp.ExperimentError, match="_keys"):
            exp.validate_extra_sft([write_replay(hidden / "rows.jsonl", 1)])

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            (("--replay-fraction", "0.2"), "needs --extra-sft"),
            (("--seed-base", "99999"), "train seeds"),
            (("--k", "1"), "--k"),
            (("--max-per-prompt", "0"), "--max-per-prompt"),
        ],
    )
    def test_refuses_inconsistent_options(self, tmp_path, extra, message):
        with pytest.raises(exp.ExperimentError, match=message):
            parse(tmp_path, *extra)

    def test_replay_fraction_must_be_a_proper_fraction(self, tmp_path):
        replay = write_replay(tmp_path / "replay.jsonl", 2)
        with pytest.raises(exp.ExperimentError, match="strictly between"):
            parse(tmp_path, "--extra-sft", str(replay), "--replay-fraction", "1.0")

    def test_every_trained_method_names_a_shipped_recipe(self):
        for method in exp.METHODS.values():
            if method.config:
                assert (REPO_ROOT / "docs_over_priors" / "configs" / f"{method.config}.yaml").is_file()

    def test_main_reports_a_bad_name_without_running_anything(self, tmp_path, capsys):
        runner = FakeRunner()
        code = exp.main(
            ["--name", "Bad_Name", "--items-per-level", "4", "--levels", "3", "--seed-base", "1",
             "--results-root", str(tmp_path)],
            runner,
        )  # fmt: skip
        assert code == 2
        assert "--name" in capsys.readouterr().err
        assert runner.calls == []


class TestReplay:
    def rows(self, count: int) -> list[dict]:
        return [{"prompt": [{"role": "user", "content": str(index)}]} for index in range(count)]

    def test_fraction_is_the_replay_share_of_the_mixture(self):
        mixed = replay_datasets.mix_replay(self.rows(30), [{"replay": index} for index in range(40)], 0.25, seed=1)
        replay = [row for row in mixed if "replay" in row]
        assert len(mixed) == 40 and len(replay) == 10

    def test_without_a_fraction_every_replay_row_is_appended(self):
        mixed = replay_datasets.mix_replay(self.rows(5), [{"replay": index} for index in range(3)], None, seed=1)
        assert len(mixed) == 8 and sum("replay" in row for row in mixed) == 3

    def test_mix_is_deterministic_and_shuffled(self):
        replay = [{"replay": index} for index in range(20)]
        first, second = (replay_datasets.mix_replay(self.rows(20), replay, 0.5, seed=3) for _ in range(2))
        assert first == second
        assert first != [*self.rows(20), *replay[:20]]

    def test_too_few_replay_rows_raise(self):
        with pytest.raises(exp.ExperimentError, match="needs 30 replay rows"):
            replay_datasets.mix_replay(self.rows(30), [{"replay": 0}], 0.5, seed=1)

    def test_rows_must_start_with_the_fixed_system_message(self, tmp_path):
        path = write_replay(tmp_path / "other.jsonl", 1, system="You are helpful.")
        with pytest.raises(exp.ExperimentError, match="fixed system message"):
            replay_datasets.load_replay_rows([path], set())

    def test_rows_must_end_with_an_assistant_answer(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        row = {"prompt": [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": "a"}] * 2}
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(exp.ExperimentError, match="assistant"):
            replay_datasets.load_replay_rows([path], set())

    def test_a_row_equal_to_an_eval_prompt_is_refused(self, tmp_path):
        path = write_replay(tmp_path / "replay.jsonl", 1)
        row = read_jsonl(path)[0]
        fingerprint = prompt_fingerprint(row)
        with pytest.raises(exp.ExperimentError, match="identical to an eval item"):
            replay_datasets.load_replay_rows([path], {fingerprint})


class TestFullRun:
    def test_every_modal_call_goes_through_the_key_wrapper(self, tmp_path):
        runner = FakeRunner()
        experiment, _ = make_experiment(parse(tmp_path), runner)
        assert experiment.run("all") == 0
        local = [argv for argv in runner.calls if argv[0] == sys.executable]
        modal_calls = [argv for argv in runner.calls if argv[0] != sys.executable]
        assert local and modal_calls
        for argv in modal_calls:
            assert argv[1:6] == ["-NoProfile", "-File", KEYS, "run", "modal"]
        assert not any(argv[0] == "modal" or "modal" in argv[:2] for argv in local)

    def test_pipeline_arguments_reach_the_scripts(self, tmp_path):
        runner = FakeRunner()
        settings = parse(tmp_path)
        make_experiment(settings, runner)[0].run("all")
        sample = runner.commands("sample_vllm.py")[0]
        assert option(sample, "--num-samples") == "4" and option(sample, "--seed") == "7"
        assert Path(option(sample, "--input-path")).name == "prompts_unit.jsonl"
        train = runner.commands("--stage train")
        assert {option(argv, "--config-name") for argv in train} == {"sft_reference", "sft_rft", "grpo_offline"}
        for argv in train:
            assert option(argv, "--max-steps") == "4"
            assert option(argv, "--dataset-path").startswith("/mnt/halo/data/unit/")
        assert {option(argv, "--output-name") for argv in runner.commands("--stage merge")} == {
            "unit-ref",
            "unit-rft",
            "unit-grpo",
        }
        evals = runner.commands("run_eval.py")
        assert {option(argv, "--model") for argv in evals} == {
            f"/mnt/halo/merged/unit-{m}" for m in ("ref", "rft", "grpo")
        }
        for argv in evals:
            assert option(argv, "--seeds") == "0 1" and option(argv, "--cua-n") == "20"
            assert option(argv, "--external") == "code_update_arena"
            assert Path(option(argv, "--out")).parent == settings.results_dir

    def test_levels_use_distinct_run_seeds_and_eval_items_feed_the_leak_check(self, tmp_path):
        runner = FakeRunner()
        make_experiment(parse(tmp_path), runner)[0].run("data")
        builds = runner.commands("docs_over_priors.build")
        train = [(option(argv, "--difficulty"), option(argv, "--seed")) for argv in builds if "train" in argv]
        assert train == [("2", "7"), ("3", "8")]
        eval_builds = [argv for argv in builds if "eval" in argv]
        assert [option(argv, "--seed") for argv in eval_builds] == ["0", "1"]
        datasets = [argv for argv in runner.calls if "datasets" in argv]
        assert len(datasets) == 1 and len(datasets[0][datasets[0].index("--eval-items") + 1 :]) >= 2

    def test_module_presentation_is_the_default_everywhere(self, tmp_path):
        runner = FakeRunner()
        make_experiment(parse(tmp_path), runner)[0].run("all")
        builds, evals = runner.commands("docs_over_priors.build"), runner.commands("run_eval.py")
        assert builds and evals
        assert {option(argv, "--presentation") for argv in builds + evals} == {"module"}

    def test_each_presentation_option_reaches_its_own_stage(self, tmp_path):
        runner = FakeRunner()
        settings = parse(tmp_path, "--train-presentation", "in_place", "--eval-presentation", "mixed")
        assert make_experiment(settings, runner)[0].run("all") == 0
        builds = runner.commands("docs_over_priors.build")
        assert {option(argv, "--presentation") for argv in builds if "train" in argv} == {"in_place"}
        assert {option(argv, "--presentation") for argv in builds if "eval" in argv} == {"mixed"}
        assert {option(argv, "--presentation") for argv in runner.commands("run_eval.py")} == {"mixed"}

    def test_datasets_are_uploaded_before_training(self, tmp_path):
        runner = FakeRunner()
        make_experiment(parse(tmp_path), runner)[0].run("all")
        positions = {"put": 0, "train": 0}
        for position, argv in enumerate(runner.calls):
            joined = " ".join(argv)
            if "volume put" in joined:
                positions["put"] = position
                assert argv[argv.index("put") + 3].startswith("data/unit/")
            if "--stage train" in joined and not positions["train"]:
                positions["train"] = position
        assert 0 < positions["put"] < positions["train"]

    def test_methods_train_in_parallel(self, tmp_path):
        runner = FakeRunner(barrier_parties=3)
        experiment, messages = make_experiment(parse(tmp_path), runner)
        assert experiment.run("all") == 0, messages
        assert len(runner.commands("--stage train")) == 3

    def test_results_land_in_the_results_folder(self, tmp_path):
        settings = parse(tmp_path)
        make_experiment(settings, FakeRunner())[0].run("all")
        folder = settings.results_dir
        for name in ("experiment.json", "summary.json", "eval_ref.json", "eval_rft.json", "eval_grpo.json"):
            assert (folder / name).is_file(), name
        assert (folder / "logs" / "train-rft.log").is_file()
        gpu_steps = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["gpu_step_seconds"]
        assert set(gpu_steps) == {
            "sample",
            "train-ref",
            "train-rft",
            "train-grpo",
            "eval-ref",
            "eval-rft",
            "eval-grpo",
        }
        assert (folder / "datasets" / "dataset_report.json").is_file()
        assert read_jsonl(folder / "datasets" / "reference_sft.jsonl")
        grpo = read_jsonl(folder / "datasets" / "offline_grpo.jsonl")
        assert grpo and set(grpo[0]["rewards"]) == {0.0, 1.0}
        assert not str(folder).startswith(str(REPO_ROOT))

    def test_reference_only_skips_sampling_and_scoring(self, tmp_path):
        runner = FakeRunner()
        settings = parse(tmp_path, methods=("ref",))
        assert make_experiment(settings, runner)[0].run("all") == 0
        for needle in ("sample_vllm.py", "score_batch.py", "volume get halo-dop-sampling"):
            assert not runner.commands(needle)
        assert (settings.results_dir / "datasets" / "reference_sft.jsonl").is_file()

    def test_eval_rows_are_saved_per_method_into_the_results_folder(self, tmp_path):
        runner = FakeRunner()
        settings = parse(tmp_path)
        assert make_experiment(settings, runner)[0].run("all") == 0
        names = {method: settings.completions_file(method) for method in ("ref", "rft", "grpo")}
        assert names == {"ref": "unit-ref.jsonl", "rft": "unit-rft.jsonl", "grpo": "unit-grpo.jsonl"}
        for argv in runner.commands("run_eval.py"):
            method = option(argv, "--model").rsplit("-", 1)[1]
            assert option(argv, "--completions-out") == names[method]
        assert {(volume, remote, Path(local).name) for volume, remote, local in runner.fetched} == {
            ("halo-dop-smoke", f"eval_out/{names[method]}", f"completions_{method}.jsonl") for method in names
        }
        for method in names:
            assert (settings.results_dir / f"completions_{method}.jsonl").is_file()

    def test_a_failed_download_does_not_repeat_the_evaluation(self, tmp_path):
        settings = parse(tmp_path, methods=("base",))
        assert make_experiment(settings, FakeRunner(fail_on="volume get"))[0].run("all") == 1
        again = FakeRunner()
        assert make_experiment(settings, again)[0].run("all") == 0
        assert not again.commands("run_eval.py") and len(again.fetched) == 1

    def test_base_model_is_evaluated_without_training_or_data(self, tmp_path):
        runner = FakeRunner()
        assert make_experiment(parse(tmp_path, methods=("base",)), runner)[0].run("all") == 0
        evals = runner.commands("run_eval.py")
        assert [option(argv, "--model") for argv in evals] == ["base"]
        assert not runner.commands("--stage train") and not runner.commands("volume put")


class TestResume:
    def test_a_finished_experiment_runs_nothing_again(self, tmp_path):
        settings = parse(tmp_path)
        make_experiment(settings, FakeRunner())[0].run("all")
        runner = FakeRunner()
        assert make_experiment(settings, runner)[0].run("all") == 0
        assert runner.calls == []

    def test_a_failed_stage_is_the_only_one_repeated(self, tmp_path):
        settings = parse(tmp_path)
        first = FakeRunner(fail_on="run_eval.py")
        experiment, _ = make_experiment(settings, first)
        assert experiment.run("all") == 1
        second = FakeRunner()
        assert make_experiment(settings, second)[0].run("all") == 0
        assert len(second.commands("run_eval.py")) == 3 and not second.commands("--stage train")

    def test_one_failing_method_does_not_stop_the_others(self, tmp_path):
        settings = parse(tmp_path)
        runner = FakeRunner(fail_on="unit-rft")
        experiment, messages = make_experiment(settings, runner)
        assert experiment.run("all") == 1
        assert (settings.results_dir / "eval_ref.json").is_file()
        assert (settings.results_dir / "eval_grpo.json").is_file()
        assert not (settings.results_dir / "eval_rft.json").exists()
        assert any("FAILED rft" in message for message in messages)

    def test_a_marker_without_its_output_reruns_the_stage(self, tmp_path):
        settings = parse(tmp_path)
        make_experiment(settings, FakeRunner())[0].run("all")
        (settings.results_dir / "eval_ref.json").unlink()
        runner = FakeRunner()
        make_experiment(settings, runner)[0].run("all")
        assert len(runner.commands("run_eval.py")) == 1

    def test_a_different_manifest_is_refused(self, tmp_path):
        make_experiment(parse(tmp_path), FakeRunner())[0].run("data")
        changed = replace(parse(tmp_path), items_per_level=5)
        with pytest.raises(exp.ExperimentError, match="items_per_level"):
            make_experiment(changed, FakeRunner())[0].run("data")

    @pytest.mark.parametrize("option_name", ["train_presentation", "eval_presentation"])
    def test_a_different_presentation_is_refused(self, tmp_path, option_name):
        make_experiment(parse(tmp_path), FakeRunner())[0].run("data")
        changed = replace(parse(tmp_path), **{option_name: "in_place"})
        with pytest.raises(exp.ExperimentError, match=option_name):
            make_experiment(changed, FakeRunner())[0].run("data")

    def test_a_folder_from_before_the_presentation_options_continues_as_module(self, tmp_path):
        make_experiment(parse(tmp_path), FakeRunner())[0].run("data")
        saved = tmp_path / "unit" / "experiment.json"
        payload = json.loads(saved.read_text(encoding="utf-8"))
        for key in ("train_presentation", "eval_presentation"):
            del payload["manifest"][key]
        saved.write_text(json.dumps(payload), encoding="utf-8")
        runner = FakeRunner()
        assert make_experiment(parse(tmp_path), runner)[0].run("data") == 0
        assert not runner.commands("docs_over_priors.build")
        with pytest.raises(exp.ExperimentError, match="eval_presentation"):
            make_experiment(parse(tmp_path, "--eval-presentation", "mixed"), FakeRunner())[0].run("data")

    def test_a_folder_from_before_the_natural_slice_continues_without_it(self, tmp_path):
        make_experiment(parse(tmp_path), FakeRunner())[0].run("data")
        saved = tmp_path / "unit" / "experiment.json"
        payload = json.loads(saved.read_text(encoding="utf-8"))
        del payload["manifest"]["external_natural"]
        saved.write_text(json.dumps(payload), encoding="utf-8")
        assert make_experiment(parse(tmp_path), FakeRunner())[0].run("data") == 0
        with pytest.raises(exp.ExperimentError, match="external_natural"):
            make_experiment(parse(tmp_path, "--external-natural"), FakeRunner())[0].run("data")

    def test_a_new_attempt_trains_under_a_fresh_name(self, tmp_path):
        make_experiment(parse(tmp_path), FakeRunner())[0].run("all")
        runner = FakeRunner()
        retry = parse(tmp_path, "--attempt", "2")
        assert make_experiment(retry, runner)[0].run("all") == 0
        names = {option(argv, "--output-name") for argv in runner.commands("--stage train")}
        assert names == {"unit-ref-a2", "unit-rft-a2", "unit-grpo-a2"}
        assert not runner.commands("score_batch.py")

    def test_train_stage_needs_the_data_stage_first(self, tmp_path):
        experiment, messages = make_experiment(parse(tmp_path), FakeRunner())
        assert experiment.run("train") == 1
        assert any("run --stages data first" in message for message in messages)

    def test_eval_stage_needs_the_merged_model(self, tmp_path):
        runner = FakeRunner()
        experiment, messages = make_experiment(parse(tmp_path), runner)
        assert experiment.run("eval") == 1
        assert any("run --stages train first" in message for message in messages)
        assert not runner.commands("run_eval.py")


def identity_decorator(**kwargs):
    return lambda function: function


def build_calls(runner: FakeRunner, split: str) -> list[list[str]]:
    return [argv for argv in runner.commands("docs_over_priors.build") if option(argv, "--split") == split]


class TestPools:
    def test_the_standard_library_is_the_default_and_sets_no_marker(self, tmp_path, monkeypatch):
        monkeypatch.delenv(CONTAINER_MARKER, raising=False)
        runner = FakeRunner()
        assert make_experiment(parse(tmp_path), runner)[0].run("all") == 0
        calls = runner.commands("docs_over_priors.build") + runner.commands("run_eval.py")
        assert calls and {option(argv, "--pools") for argv in calls} == {"stdlib"}
        assert all(environment == {} for environment in runner.environments)

    def test_each_pool_option_reaches_its_own_stage(self, tmp_path):
        runner = FakeRunner()
        settings = parse(tmp_path, "--train-pools", "numpy", "--eval-pools", "all")
        assert make_experiment(settings, runner)[0].run("all") == 0
        assert {option(argv, "--pools") for argv in build_calls(runner, "train")} == {"numpy"}
        assert {option(argv, "--pools") for argv in build_calls(runner, "eval")} == {"all"}
        assert {option(argv, "--pools") for argv in runner.commands("run_eval.py")} == {"all"}

    @pytest.mark.parametrize(
        ("train_pools", "eval_pools"), [("numpy", "stdlib"), ("stdlib", "all"), ("all", "numpy"), ("stdlib", "stdlib")]
    )
    def test_the_marker_is_set_for_exactly_the_builds_that_draw_numpy_items(
        self, tmp_path, monkeypatch, train_pools, eval_pools
    ):
        monkeypatch.delenv(CONTAINER_MARKER, raising=False)
        runner = FakeRunner()
        settings = parse(tmp_path, "--train-pools", train_pools, "--eval-pools", eval_pools)
        assert make_experiment(settings, runner)[0].run("all") == 0
        for split, pools in {"train": train_pools, "eval": eval_pools}.items():
            builds = build_calls(runner, split)
            assert builds
            for argv in builds:
                assert runner.environment_of(argv) == ({} if pools == "stdlib" else {CONTAINER_MARKER: "1"})

    def test_the_marker_never_reaches_scoring_sampling_or_any_other_command(self, tmp_path, monkeypatch):
        monkeypatch.delenv(CONTAINER_MARKER, raising=False)
        runner = FakeRunner()
        settings = parse(tmp_path, "--train-pools", "all", "--eval-pools", "all")
        assert make_experiment(settings, runner)[0].run("all") == 0
        builds = runner.commands("docs_over_priors.build")
        others = [argv for argv in runner.calls if argv not in builds]
        # The local pipeline stages and every Modal call, scoring included, keep the bare environment.
        assert runner.commands("score_batch.py") and runner.commands("sample_vllm.py") and others
        assert all(runner.environment_of(argv) == {} for argv in others)
        assert builds and all(runner.environment_of(argv) == {CONTAINER_MARKER: "1"} for argv in builds)

    def test_the_real_runner_adds_the_marker_to_one_subprocess_only(self, tmp_path, monkeypatch):
        monkeypatch.delenv(CONTAINER_MARKER, raising=False)
        probe = [sys.executable, "-c", f"import os; print(os.environ.get({CONTAINER_MARKER!r}, 'unset'))"]
        marked, bare = tmp_path / "marked.log", tmp_path / "bare.log"
        assert exp.run_subprocess(probe, marked, {CONTAINER_MARKER: "1"}) == 0
        assert exp.run_subprocess(probe, bare, {}) == 0
        assert marked.read_text(encoding="utf-8").splitlines()[-1] == "1"
        assert bare.read_text(encoding="utf-8").splitlines()[-1] == "unset"
        assert CONTAINER_MARKER not in os.environ

    @pytest.mark.parametrize("option_name", ["train_pools", "eval_pools"])
    def test_different_pools_are_refused(self, tmp_path, option_name):
        make_experiment(parse(tmp_path), FakeRunner())[0].run("data")
        changed = replace(parse(tmp_path), **{option_name: "numpy"})
        with pytest.raises(exp.ExperimentError, match=option_name):
            make_experiment(changed, FakeRunner())[0].run("data")

    def test_a_folder_from_before_the_pool_options_continues_as_standard_library(self, tmp_path):
        make_experiment(parse(tmp_path), FakeRunner())[0].run("data")
        saved = tmp_path / "unit" / "experiment.json"
        payload = json.loads(saved.read_text(encoding="utf-8"))
        for key in ("train_pools", "eval_pools"):
            del payload["manifest"][key]
        saved.write_text(json.dumps(payload), encoding="utf-8")
        runner = FakeRunner()
        assert make_experiment(parse(tmp_path), runner)[0].run("data") == 0
        assert not runner.commands("docs_over_priors.build")
        with pytest.raises(exp.ExperimentError, match="eval_pools"):
            make_experiment(parse(tmp_path, "--eval-pools", "numpy"), FakeRunner())[0].run("data")

    def test_an_unknown_pool_is_refused(self, tmp_path):
        with pytest.raises(SystemExit):
            parse(tmp_path, "--train-pools", "torch")

    def test_the_pools_change_no_gpu_time_in_the_estimate(self, tmp_path):
        def estimate(*extra: str) -> list[exp.CostLine]:
            experiment, _ = make_experiment(parse(tmp_path, *extra), FakeRunner())
            return experiment.estimate(True, True, True)

        assert estimate("--train-pools", "all", "--eval-pools", "numpy") == estimate()

    def test_a_result_scored_on_other_pools_fails_the_step(self, tmp_path):
        target = tmp_path / "eval_x.json"
        target.write_text(json.dumps(eval_fixture(pools="stdlib")), encoding="utf-8")
        exp.verify_eval_result(target, True)
        with pytest.raises(exp.StepFailed, match="'stdlib' pools, not 'numpy'"):
            exp.verify_eval_result(target, True, pools="numpy")
        # A result from before the pools existed was scored on the standard library.
        result = json.loads(target.read_text(encoding="utf-8"))
        del result["settings"]["pools"]
        target.write_text(json.dumps(result), encoding="utf-8")
        exp.verify_eval_result(target, True)

    def test_a_checkpoint_of_an_unfinished_eval_fails_the_step_and_the_report(self, tmp_path):
        checkpoint = {**eval_fixture(), "incomplete": True, "stages": {"main": "completed", "general": "failed"}}
        target = tmp_path / "eval_x.json"
        target.write_text(json.dumps(checkpoint), encoding="utf-8")
        with pytest.raises(exp.StepFailed, match="incomplete checkpoint"):
            exp.verify_eval_result(target, True)
        with pytest.raises(ValueError, match="incomplete checkpoint"):
            report.load_result(target)

    def test_a_wrapper_that_drops_the_pool_flag_fails_the_eval_step(self, tmp_path, monkeypatch):
        runner = FakeRunner()
        run_modal = runner.modal

        def drop_pools(argv):
            if any(arg.endswith("run_eval.py") for arg in argv):
                Path(option(argv, "--out")).write_text(json.dumps(eval_fixture(pools="stdlib")), encoding="utf-8")
                return 0
            return run_modal(argv)

        monkeypatch.setattr(runner, "modal", drop_pools)
        settings = parse(tmp_path, "--eval-pools", "numpy", methods=("base",))
        experiment, messages = make_experiment(settings, runner)
        assert experiment.run("eval") == 1
        assert any("'stdlib' pools, not 'numpy'" in message for message in messages)

    def test_the_modal_wrapper_forwards_the_pools_and_refuses_an_unknown_one(self, modal_eval, monkeypatch):
        seen = []

        def remote_eval(model, arguments, submitted_at):
            seen.append(arguments)
            return {"returncode": 0, "result": None}

        monkeypatch.setattr(modal_eval["evaluate"], "remote", remote_eval)
        modal_eval["main"](stage="eval")
        modal_eval["main"](stage="eval", pools="all")
        assert [option(arguments, "--pools") for arguments in seen] == ["stdlib", "all"]
        with pytest.raises(SystemExit, match="--pools"):
            modal_eval["main"](stage="eval", pools="torch")

    def test_the_evaluation_image_sets_the_marker(self, modal_eval):
        assert modal_eval["image"].environment[CONTAINER_MARKER] == "1"
        assert modal_eval["image"].packages == [
            f"numpy=={NUMPY_VERSION}",
            f"pandas=={PANDAS_VERSION}",
            *libevol.PARSER_REQUIREMENTS,
        ]

    def test_the_scoring_image_sets_the_marker(self, monkeypatch):
        environment, packages = {}, []
        image = SimpleNamespace(imports=nullcontext)
        image.add_local_dir = lambda *args, **kwargs: image
        image.pip_install = lambda *names: packages.extend(names) or image
        image.env = lambda values: environment.update(values) or image
        modal = ModuleType("modal")
        modal.App = lambda name: SimpleNamespace(function=identity_decorator, local_entrypoint=identity_decorator)
        modal.Image = SimpleNamespace(debian_slim=lambda **kwargs: image)
        monkeypatch.setitem(sys.modules, "modal", modal)
        runpy.run_path(str(REPO_ROOT / "docs_over_priors/modal/score_batch.py"))
        assert environment == {CONTAINER_MARKER: "1"}
        assert packages == [f"numpy=={NUMPY_VERSION}", f"pandas=={PANDAS_VERSION}"]


class TestStageSelection:
    def test_data_stage_stops_before_any_training(self, tmp_path):
        runner = FakeRunner()
        make_experiment(parse(tmp_path), runner)[0].run("data")
        assert runner.commands("sample_vllm.py") and not runner.commands("--stage train")

    def test_stages_compose_to_the_full_run(self, tmp_path):
        settings = parse(tmp_path)
        runner = FakeRunner()
        for stage in ("data", "train", "eval"):
            assert make_experiment(settings, runner)[0].run(stage) == 0
        assert len(runner.commands("run_eval.py")) == 3 and len(runner.commands("--stage train")) == 3


class TestRateLimit:
    def test_a_rate_limited_launch_is_retried_without_rerunning_finished_steps(self, tmp_path):
        settings = parse(tmp_path)
        runner = FakeRunner(rate_limit="--config-name sft_rft")
        experiment, messages = make_experiment(settings, runner)
        assert experiment.run("all") == 0, messages
        assert len(runner.commands("--config-name sft_rft")) == 2
        assert len(runner.commands("--stage train")) == 4
        assert len(runner.commands("sample_vllm.py")) == len(runner.commands("score_batch.py")) == 1
        assert len(runner.commands("--stage merge")) == len(runner.commands("run_eval.py")) == 3
        assert exp.RATE_LIMIT_BACKOFF_SECONDS in experiment_sleeps
        assert any("retry train-rft" in message for message in messages)
        assert (settings.results_dir / "eval_rft.json").is_file()

    def test_the_retries_are_bounded_and_wait_longer_each_time(self, tmp_path):
        runner = FakeRunner(rate_limit="--stage train", rate_limit_times=99)
        experiment, messages = make_experiment(parse(tmp_path, methods=("ref",)), runner)
        assert experiment.run("all") == 1
        assert len(runner.commands("--stage train")) == exp.RATE_LIMIT_RETRIES + 1
        backoffs = [wait for wait in experiment_sleeps if wait >= exp.RATE_LIMIT_BACKOFF_SECONDS]
        assert backoffs == [exp.RATE_LIMIT_BACKOFF_SECONDS * 2**attempt for attempt in range(exp.RATE_LIMIT_RETRIES)]
        assert any("FAILED ref" in message for message in messages)
        assert not runner.commands("--stage merge")

    def test_another_failure_is_not_retried(self, tmp_path):
        runner = FakeRunner(fail_on="--stage merge")
        experiment, _ = make_experiment(parse(tmp_path, methods=("ref",)), runner)
        assert experiment.run("all") == 1
        assert len(runner.commands("--stage merge")) == 1
        assert not [wait for wait in experiment_sleeps if wait >= exp.RATE_LIMIT_BACKOFF_SECONDS]

    def test_a_rate_limit_message_left_by_an_earlier_run_does_not_trigger_a_retry(self, tmp_path):
        settings = parse(tmp_path, methods=("ref",))
        log = settings.results_dir / "logs" / "train-ref.log"
        log.parent.mkdir(parents=True)
        log.write_text(f"Error: {RATE_LIMIT_TEXT}\n", encoding="utf-8")
        runner = FakeRunner(fail_on="--stage train")
        assert make_experiment(settings, runner)[0].run("all") == 1
        assert len(runner.commands("--stage train")) == 1

    def test_app_launches_are_spaced_and_other_commands_are_not(self, tmp_path):
        runner = FakeRunner()
        assert make_experiment(parse(tmp_path), runner)[0].run("all") == 0
        apps = (
            len(runner.commands("sample_vllm.py"))
            + len(runner.commands("score_batch.py"))
            + len(runner.commands("--stage train"))
            + len(runner.commands("--stage merge"))
            + len(runner.commands("run_eval.py"))
        )
        assert len(experiment_sleeps) == apps - 1
        assert all(0 < wait <= exp.APP_LAUNCH_GAP_SECONDS for wait in experiment_sleeps)

    def test_launches_from_several_threads_take_separate_slots(self, tmp_path):
        experiment, _ = make_experiment(parse(tmp_path), FakeRunner())
        threads = [threading.Thread(target=experiment._wait_for_launch_slot) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(experiment_sleeps) == 2


class TestReplayInRun:
    def test_replay_rows_are_mixed_into_supervised_datasets_only(self, tmp_path):
        replay = write_replay(tmp_path / "replay.jsonl", 40)
        settings = parse(tmp_path, "--extra-sft", str(replay), "--replay-fraction", "0.5")
        make_experiment(settings, FakeRunner())[0].run("data")
        folder = settings.results_dir
        reference = read_jsonl(folder / "datasets" / "reference_sft.jsonl")
        task_rows = read_jsonl(folder / "pipeline" / "reference_sft.jsonl")
        assert len(reference) == 2 * len(task_rows)
        general = [row for row in reference if row["prompt"][1]["content"].startswith("general task")]
        assert len(general) == len(task_rows)
        grpo = read_jsonl(folder / "datasets" / "offline_grpo.jsonl")
        assert grpo == read_jsonl(folder / "pipeline" / "offline_grpo.jsonl")

    def test_changed_replay_file_changes_the_manifest(self, tmp_path):
        replay = write_replay(tmp_path / "replay.jsonl", 3)
        first = parse(tmp_path, "--extra-sft", str(replay)).manifest()
        write_replay(replay, 4)
        assert parse(tmp_path, "--extra-sft", str(replay)).manifest() != first


class TestCostGuard:
    def test_estimate_is_printed_before_gpu_work(self, tmp_path):
        runner = FakeRunner()
        experiment, messages = make_experiment(parse(tmp_path), runner)
        experiment.run("all")
        first_gpu = next(i for i, message in enumerate(messages) if "start sample" in message)
        assert any("estimated cost" in message and "USD" in message for message in messages[:first_gpu])

    def test_a_large_estimate_without_consent_stops_everything(self, tmp_path):
        settings = parse(tmp_path, "--eval-n", "128", "--cua-n", "150")
        big = replace(settings, items_per_level=2000, max_steps=0)
        runner = FakeRunner()
        experiment, _ = make_experiment(big, runner)
        with pytest.raises(exp.ExperimentError, match="cost guard"):
            experiment.run("all")
        assert runner.calls == []

    def test_interactive_confirmation_lets_a_large_run_start(self, tmp_path):
        settings = parse(tmp_path)
        big = replace(settings, items_per_level=2000, max_steps=0)
        asked = []
        experiment, _ = make_experiment(big, FakeRunner(), confirm=lambda question: asked.append(question) or True)
        lines = experiment.estimate(True, True, True)
        assert sum(line.usd for line in lines) > exp.CONFIRM_ABOVE_USD
        experiment._guard_cost(lines)
        assert len(asked) == 1

    def test_yes_skips_the_question(self, tmp_path):
        settings = parse(tmp_path)
        big = replace(settings, items_per_level=2000, max_steps=0, assume_yes=True)
        asked = []
        experiment, _ = make_experiment(big, FakeRunner(), confirm=lambda question: asked.append(question) or False)
        experiment._guard_cost(experiment.estimate(True, True, True))
        assert asked == []

    def test_the_small_pilot_stays_under_the_threshold(self, tmp_path):
        experiment, _ = make_experiment(parse(tmp_path, methods=("rft",)), FakeRunner())
        assert sum(line.usd for line in experiment.estimate(True, True, True)) < exp.CONFIRM_ABOVE_USD

    def test_finished_stages_are_not_counted_again(self, tmp_path):
        settings = parse(tmp_path)
        make_experiment(settings, FakeRunner())[0].run("all")
        experiment, _ = make_experiment(settings, FakeRunner())
        assert experiment.estimate(True, True, True) == []

    def test_max_steps_caps_the_training_estimate(self, tmp_path):
        settings = parse(tmp_path, "--items-per-level", "500", methods=("grpo",))
        capped, _ = make_experiment(settings, FakeRunner())
        uncapped, _ = make_experiment(replace(settings, max_steps=0), FakeRunner())
        assert capped.estimate(False, True, False) == [exp.CostLine("train-grpo", 316.0)]
        assert uncapped.estimate(False, True, False) == [exp.CostLine("train-grpo", 2300.0)]


class TestCuaSamples:
    def test_the_sample_count_is_part_of_the_manifest_and_defaults_for_old_folders(self, tmp_path):
        make_experiment(parse(tmp_path), FakeRunner())[0].run("data")
        saved = tmp_path / "unit" / "experiment.json"
        payload = json.loads(saved.read_text(encoding="utf-8"))
        del payload["manifest"]["cua_samples"]
        saved.write_text(json.dumps(payload), encoding="utf-8")
        assert make_experiment(parse(tmp_path), FakeRunner())[0].run("data") == 0
        with pytest.raises(exp.ExperimentError, match="cua_samples"):
            make_experiment(parse(tmp_path, "--cua-samples", "4"), FakeRunner())[0].run("data")

    def test_the_samples_reach_the_eval_only_when_there_are_several(self, tmp_path):
        runner = FakeRunner(external="ok")
        make_experiment(parse(tmp_path, methods=("base",)), runner)[0].run("eval")
        assert "--cua-samples" not in runner.commands("run_eval.py")[0]

    def test_a_sample_count_above_one_is_forwarded_and_checked_in_the_result(self, tmp_path):
        settings = parse(tmp_path, "--cua-samples", "4", methods=("base",))
        runner = FakeRunner(external="ok")
        experiment, messages = make_experiment(settings, runner)
        assert experiment.run("eval") == 1  # the fixture result holds no `samples` block, as if the flag were dropped
        assert option(runner.commands("run_eval.py")[0], "--cua-samples") == "4"
        assert any("1 CodeUpdateArena samples per item, not 4" in message for message in messages)

    def test_the_result_check_accepts_the_requested_sample_count(self, tmp_path):
        target = tmp_path / "eval_x.json"
        result = eval_fixture()
        result["external"][exp.EXTERNAL_EVAL]["samples"] = {"per_item": 4}
        target.write_text(json.dumps(result), encoding="utf-8")
        exp.verify_eval_result(target, True, expect_samples=4)
        with pytest.raises(exp.StepFailed, match="not 5"):
            exp.verify_eval_result(target, True, expect_samples=5)

    def test_the_eval_estimate_grows_with_the_samples(self, tmp_path):
        def eval_seconds(*extra: str) -> float:
            experiment, _ = make_experiment(parse(tmp_path, *extra, methods=("base",)), FakeRunner())
            return experiment.estimate(False, False, True)[0].gpu_seconds

        assert eval_seconds("--cua-samples", "5") == pytest.approx(
            eval_seconds() + exp.EVAL_SECONDS_PER_CUA_ITEM * 20 * 4
        )

    def test_fewer_than_one_sample_is_refused(self, tmp_path):
        with pytest.raises(exp.ExperimentError, match="--cua-samples"):
            parse(tmp_path, "--cua-samples", "0")


class TestEvalVerification:
    @pytest.mark.parametrize("resume", [False, True])
    def test_failed_modal_eval_preserves_diagnostics_but_does_not_complete_the_step(
        self, tmp_path, modal_eval, monkeypatch, capsys, resume
    ):
        result = eval_fixture()
        settings = parse(tmp_path, methods=("base",))
        if resume:
            assert make_experiment(settings, FakeRunner())[0].run("eval") == 0
            (settings.results_dir / "eval_base.json").unlink()

        def remote_eval(model, arguments, submitted_at):
            assert option(arguments, "--completions-out").startswith(f"{tmp_path.as_posix()}/eval_out/")
            return {
                "returncode": 7,
                "stdout": "partial scores",
                "stderr_tail": "external eval failed",
                "result": result,
            }

        monkeypatch.setattr(modal_eval["evaluate"], "remote", remote_eval)
        runner = FakeRunner()
        run_other_commands = runner.modal

        def run_modal(argv):
            if not any(arg.endswith("run_eval.py") for arg in argv):
                return run_other_commands(argv)
            try:
                modal_eval["main"](
                    stage="eval", out=option(argv, "--out"), completions_out=option(argv, "--completions-out")
                )
            except SystemExit as error:
                return error.code
            return 0

        monkeypatch.setattr(runner, "modal", run_modal)
        experiment, messages = make_experiment(settings, runner)

        assert experiment.run("eval") == 1
        assert any("eval-base exited with code 7" in message for message in messages)
        assert json.loads(capsys.readouterr().out) == {
            "returncode": 7,
            "stdout": "partial scores",
            "stderr_tail": "external eval failed",
        }
        assert json.loads(experiment.workspace.path("eval_base.json").read_text(encoding="utf-8")) == result
        assert not experiment.workspace.is_done("eval-base", settings.output_name("base"))
        assert not any("compare with:" in message for message in messages)
        assert not runner.fetched

    def test_failed_modal_cua_references_print_diagnostics_and_exit_nonzero(self, modal_eval, monkeypatch, capsys):
        result = {"returncode": 4, "stdout": "reference summary", "stderr": "reference check failed"}
        monkeypatch.setattr(modal_eval["cua_references"], "remote", lambda count: result)

        with pytest.raises(SystemExit) as raised:
            modal_eval["main"](stage="cua-references")

        assert raised.value.code == 4
        assert json.loads(capsys.readouterr().out) == result

    def test_failed_modal_worker_cannot_read_another_invocations_result(self, modal_eval, monkeypatch):
        paths = []

        def run_module(module, arguments, timeout=None):
            path = Path(option(arguments, "--out"))
            paths.append(path)
            if len(paths) == 1:
                path.write_text('{"slices": {}}', encoding="utf-8")
                return CompletedProcess(arguments, 0, "", "")
            return CompletedProcess(arguments, 7, "", "worker failed before writing")

        monkeypatch.setitem(modal_eval, "time", SimpleNamespace(time=lambda: 10, monotonic=lambda: 0))
        monkeypatch.setitem(modal_eval, "run_module", run_module)
        monkeypatch.setitem(modal_eval, "sample_gpu_memory", lambda stop, peaks, errors: None)

        first = modal_eval["evaluate"]("base", [], 0)
        second = modal_eval["evaluate"]("base", [], 0)

        assert first["result"] == {"slices": {}}
        assert second["returncode"] == 7
        assert second["result"] is None
        assert paths[0] != paths[1]

    @pytest.mark.parametrize(
        ("scorable", "missing_condition", "message"),
        [(0, None, "scorable"), (143, "documented", "documented"), (143, "undocumented", "undocumented")],
    )
    def test_incomplete_cua_result_fails_the_eval_step(
        self, tmp_path, monkeypatch, scorable, missing_condition, message
    ):
        result = eval_fixture()
        cua = result["external"][exp.EXTERNAL_EVAL]
        cua["references"]["scorable"] = scorable
        if missing_condition:
            del cua["conditions"][missing_condition]
        runner = FakeRunner()
        run_modal = runner.modal

        def write_eval_result(argv):
            if any(arg.endswith("run_eval.py") for arg in argv):
                Path(option(argv, "--out")).write_text(json.dumps(result), encoding="utf-8")
                return 0
            return run_modal(argv)

        monkeypatch.setattr(runner, "modal", write_eval_result)
        settings = parse(tmp_path, methods=("base",))
        experiment, messages = make_experiment(settings, runner)

        assert experiment.run("eval") == 1
        assert any(message in line and "FAILED base" in line for line in messages)
        assert not experiment.workspace.is_done("eval-base", settings.output_name("base"))
        assert not runner.fetched

    def test_a_skipped_external_eval_fails_the_step(self, tmp_path):
        settings = parse(tmp_path, methods=("base",))
        experiment, messages = make_experiment(settings, FakeRunner(external="skipped"))
        assert experiment.run("eval") == 1
        assert any("did not run" in message for message in messages)
        assert not experiment.workspace.is_done("eval-base", "unit-base")

    def test_a_result_scored_on_another_presentation_fails_the_step(self, tmp_path):
        target = tmp_path / "eval_x.json"
        target.write_text(json.dumps(eval_fixture(presentation="module")), encoding="utf-8")
        exp.verify_eval_result(target, True)
        with pytest.raises(exp.StepFailed, match="'module' items, not 'mixed'"):
            exp.verify_eval_result(target, True, "mixed")

    def test_every_eval_stage_asks_for_the_natural_slice_beside_codeupdatearena(self, tmp_path):
        runner = FakeRunner()
        assert make_experiment(parse(tmp_path, "--external-natural"), runner)[0].run("all") == 0
        evals = runner.commands("run_eval.py")
        assert len(evals) == 3
        for argv in evals:
            assert option(argv, "--external") == "code_update_arena,natural" and option(argv, "--cua-n") == "20"
            result = json.loads(Path(option(argv, "--out")).read_text(encoding="utf-8"))
            assert result["external"]["natural"]["status"] == "ok"

    def test_the_natural_slice_alone_needs_no_cua_items(self, tmp_path):
        settings = parse(tmp_path, "--cua-n", "0", "--external-natural", methods=("base",))
        runner = FakeRunner(external=None)
        assert make_experiment(settings, runner)[0].run("eval") == 0
        argv = runner.commands("run_eval.py")[0]
        assert option(argv, "--external") == "natural" and "--cua-n" not in argv

    def test_the_natural_slice_is_off_by_default(self, tmp_path):
        runner = FakeRunner()
        make_experiment(parse(tmp_path, methods=("base",)), runner)[0].run("eval")
        assert option(runner.commands("run_eval.py")[0], "--external") == "code_update_arena"

    def test_a_broken_natural_slice_fails_the_step(self, tmp_path):
        settings = parse(tmp_path, "--external-natural", methods=("base",))
        experiment, messages = make_experiment(settings, FakeRunner(natural="skipped"))
        assert experiment.run("eval") == 1
        assert any("natural did not run" in message for message in messages)
        assert not experiment.workspace.is_done("eval-base", "unit-base")

    def test_the_natural_slice_makes_the_eval_estimate_larger(self, tmp_path):
        def eval_seconds(*extra: str) -> float:
            experiment, _ = make_experiment(parse(tmp_path, *extra, methods=("base",)), FakeRunner())
            return experiment.estimate(False, False, True)[0].gpu_seconds

        assert eval_seconds("--external-natural") == eval_seconds() + exp.EVAL_SECONDS_NATURAL

    def test_the_modal_wrapper_splits_a_comma_or_space_list_into_one_flag_each(self, modal_eval):
        split = modal_eval["external_arguments"]
        both = ["--external", "code_update_arena", "--external", "natural"]
        assert split("code_update_arena,natural") == both
        assert split("code_update_arena natural") == both
        assert split(" natural,natural ") == ["--external", "natural"]
        assert split("") == []
        with pytest.raises(SystemExit, match="bogus"):
            split("natural,bogus")
        assert set(modal_eval["EXTERNAL_EVALS"]) == set(EXTERNAL_EVALS)

    def test_modal_passes_libevol_limits_and_uses_the_volume_cache(self, modal_eval, monkeypatch, tmp_path):
        def remote(model, flags, submitted_at):
            assert model == modal_eval["MODEL_ID"]
            assert option(flags, "--external") == "libevol"
            assert "--external-only" in flags
            assert option(flags, "--libevol-per-category") == "0"
            assert option(flags, "--libevol-max-new-tokens") == "80"
            revision = modal_eval["libevol"].REVISION
            assert option(flags, "--libevol-cache-dir") == f"{tmp_path.as_posix()}/external/libevol/{revision}"
            return {"returncode": 0, "result": None}

        monkeypatch.setattr(modal_eval["evaluate"], "remote", remote)
        modal_eval["main"](
            stage="eval", external="libevol", external_only=True, libevol_per_category=0, libevol_max_new_tokens=80
        )

    def test_modal_private_adapter_uses_the_bounded_remote_and_fetched_checkpoint(
        self, modal_eval, tmp_path, monkeypatch
    ):
        uri = "hf://datasets/owner/workspace/runs/example-0123456789ab/outputs/adapter"
        path = "runs/example-0123456789ab/outputs/adapter"
        seen = {}

        def snapshot(repo, **options):
            seen["snapshot"] = (repo, options)
            for file in options["allow_patterns"]:
                target = options["local_dir"] / file
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()

        def remote(model, flags, submitted_at, adapter):
            seen["remote"] = (model, flags, adapter)
            return {"returncode": 0, "result": None}

        def with_options(**options):
            seen["options"] = options
            return SimpleNamespace(remote=remote)

        bounded = modal_eval["evaluate_bounded"]
        monkeypatch.setattr(bounded, "with_options", with_options, raising=False)
        monkeypatch.setattr(sys.modules["modal"], "Secret", SimpleNamespace(from_dict=lambda env: env), raising=False)
        monkeypatch.setitem(modal_eval, "snapshot_download", snapshot)
        monkeypatch.setenv("HF_TOKEN", "fixture")
        modal_eval["main"](
            stage="eval", external="mbpp_test,gsm8k", external_only=True, gsm8k_n=500, adapter=uri, bounded=True
        )
        model, flags, adapter = seen["remote"]
        assert model == modal_eval["MODEL_ID"] and adapter == uri
        assert seen["options"] == {"secrets": [{"HF_TOKEN": "fixture"}]}
        assert "--external-only" in flags and option(flags, "--gsm8k-n") == "500"
        assert [flags[i + 1] for i, flag in enumerate(flags) if flag == "--external"] == ["mbpp_test", "gsm8k"]
        assert modal_eval["fetch_adapter"](uri, tmp_path) == [
            "--adapter",
            str(tmp_path / path),
            "--adapter-label",
            uri,
        ]
        assert seen["snapshot"] == (
            "owner/workspace",
            {
                "repo_type": "dataset",
                "token": "fixture",
                "local_dir": tmp_path,
                "allow_patterns": [f"{path}/adapter_config.json", f"{path}/adapter_model.safetensors"],
            },
        )

    def test_modal_volume_adapter_is_read_from_the_mount_without_a_hub_token(self, modal_eval, tmp_path, monkeypatch):
        uri = "vol://checkpoints/queue-rc-strict/checkpoint-227"
        seen = {}

        def remote(model, flags, submitted_at, adapter):
            seen["remote"] = (model, adapter)
            return {"returncode": 0, "result": None}

        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(modal_eval["evaluate"], "remote", remote)
        modal_eval["main"](stage="eval", external="safety", external_only=True, adapter=uri)
        assert seen["remote"] == (modal_eval["MODEL_ID"], uri)

        checkpoint = tmp_path / "checkpoints/queue-rc-strict/checkpoint-227"
        checkpoint.mkdir(parents=True)
        monkeypatch.setitem(modal_eval, "VOLUME_MOUNT", tmp_path.as_posix())
        with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
            modal_eval["fetch_adapter"](uri, tmp_path)
        (checkpoint / "adapter_config.json").touch()
        (checkpoint / "adapter_model.safetensors").touch()
        assert modal_eval["fetch_adapter"](uri, tmp_path) == [
            "--adapter",
            str(checkpoint),
            "--adapter-label",
            uri,
        ]
        for bad in ("vol://../x", "vol:///abs", "vol://a/../b", "vol://"):
            with pytest.raises(ValueError, match="plain relative path"):
                modal_eval["volume_adapter_path"](bad)

    def test_modal_eval_subprocess_runs_without_hub_credentials(self, modal_eval, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "fixture")

        def subprocess_run(command, *, env, **kwargs):
            assert "HF_TOKEN" not in env
            assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
            return CompletedProcess(command, 0)

        monkeypatch.setitem(modal_eval, "subprocess", SimpleNamespace(run=subprocess_run))
        assert modal_eval["run_module"]("eval", []).returncode == 0

    def test_cua_zero_needs_no_external_result(self, tmp_path):
        settings = parse(tmp_path, "--cua-n", "0", methods=("base",))
        runner = FakeRunner(external=None)
        assert make_experiment(settings, runner)[0].run("eval") == 0
        assert "--external" not in runner.commands("run_eval.py")[0]


class TestReport:
    def test_pooled_cua_rates_replace_the_sample_zero_ones_when_there_are_several_samples(self):
        result = eval_fixture()
        pooled = {"upass": {"rate": 0.31}, "pass": {"rate": 0.45}}
        result["external"][exp.EXTERNAL_EVAL]["samples"] = {
            "per_item": 5,
            "conditions": {"documented": pooled, "undocumented": {"upass": {"rate": 0.05}, "pass": {"rate": 0.2}}},
        }
        metrics = report.extract_metrics(result)
        assert (metrics["CUA doc UPass"].value, metrics["CUA doc pass"].value) == (0.31, 0.45)
        assert report.extract_metrics(eval_fixture())["CUA doc UPass"].value == 0.4

    def write(self, tmp_path: Path, name: str, result: dict) -> Path:
        path = tmp_path / name
        path.write_text(json.dumps(result), encoding="utf-8")
        return path

    def test_cells_show_the_change_in_points(self):
        base = eval_fixture()
        table = report.format_table(("base", base), [("trained", eval_fixture(0.1))])
        trained = next(line for line in table.splitlines() if line.startswith("trained"))
        assert "60.0 +-2.0 (+10.0)" in trained
        assert "50.0 (+10.0)" in trained
        baseline = next(line for line in table.splitlines() if line.startswith("base"))
        assert "50.0 +-2.0" in baseline and "(+" not in baseline

    def test_a_skipped_external_eval_shows_na(self):
        table = report.format_table(("base", eval_fixture()), [("trained", eval_fixture(external="skipped"))])
        assert next(line for line in table.splitlines() if line.startswith("trained")).count("n/a") == 3

    def test_presentation_columns_appear_only_when_a_result_has_them(self):
        plain = report.format_table(("base", eval_fixture()), [("trained", eval_fixture(0.1))])
        assert "in_place" not in plain and "primary unseen" not in plain
        newer = eval_fixture(0.1, presentation="mixed")
        newer["slices"] |= {
            "primary_unseen_family_mutated": {"mean": 0.3, "std": 0.01},
            "mutated_in_place": {"mean": 0.35, "std": 0.02},
            "mutated_module": {"mean": None, "std": None},
        }
        table = report.format_table(("base", eval_fixture()), [("trained", newer)])
        header, _, base_row, trained_row = table.splitlines()[:4]
        assert "primary unseen mut" in header and "mut in_place" in header and "mut module" not in header
        assert "30.0 +-1.0" in trained_row and "35.0 +-2.0" in trained_row
        assert base_row.count("n/a") == 2

    def test_the_natural_column_appears_only_when_a_result_has_it(self):
        plain = report.format_table(("base", eval_fixture()), [("trained", eval_fixture(0.1))])
        assert "natural" not in plain
        table = report.format_table(
            ("base", eval_fixture(natural="ok")),
            [("trained", eval_fixture(0.1, natural="ok")), ("old", eval_fixture())],
        )
        header, _, base_row, trained_row, old_row = table.splitlines()[:5]
        assert header.endswith("natural pass")
        assert trained_row.endswith("45.0 +-7.0 (+10.0)") and base_row.endswith("35.0 +-7.0")
        assert old_row.endswith("n/a")
        assert "trained: natural slice items 18" in table and "old: natural slice items" not in table

    def test_a_failed_natural_slice_shows_na(self):
        table = report.format_table(
            ("base", eval_fixture(natural="ok")), [("trained", eval_fixture(natural="skipped"))]
        )
        assert next(line for line in table.splitlines() if line.startswith("trained")).endswith("n/a")
        assert "trained: natural slice items" not in table

    def test_main_prints_one_row_per_file(self, tmp_path, capsys):
        base = self.write(tmp_path, "base.json", eval_fixture())
        first = self.write(tmp_path, "eval_ref.json", eval_fixture(0.2))
        assert report.main(["--baseline", str(base), str(first), "--labels", "reference"]) == 0
        output = capsys.readouterr().out
        assert "reference" in output and "base" in output and "(+20.0)" in output

    def test_main_refuses_a_file_that_is_not_an_eval_result(self, tmp_path, capsys):
        base = self.write(tmp_path, "base.json", eval_fixture())
        junk = self.write(tmp_path, "junk.json", {"hello": 1})
        assert report.main(["--baseline", str(base), str(junk)]) == 2
        assert "not an eval result" in capsys.readouterr().err

    def test_label_drops_the_eval_prefix(self):
        assert report.label_for(Path("eval_rft400.json")) == "rft400"


@pytest.fixture(scope="module")
def in_place_rows():
    """A few real in-place items of each split, built exactly as `docs_over_priors.build` builds them."""
    train, _ = generate_dataset("train", 5, 0, 2, 2, False, "in_place")
    held_out, _ = generate_dataset("eval", 3, 0, 2, 2, False, "in_place")
    return train, held_out


def judge_locally(items: list[dict], samples: dict[str, list[str]]) -> list[dict]:
    """The rows `modal/score_batch.py` returns, from the same `score_response` call it makes in its containers."""
    scored = []
    for row in scoring_rows(items, samples):
        for index, completion in enumerate(row["completions"]):
            result = score_response(completion, row["shim_source"], row["tests"])
            scored.append({"id": row["id"], "index": index, "passed": result.passed, "status": result.status})
    return scored


class TestInPlaceItemsThroughThePipeline:
    def test_reference_solutions_pass_and_naive_ones_fail_in_the_scoring_path(self, in_place_rows):
        train, _ = in_place_rows
        samples = {
            item["id"]: [reference_answer(item["reference_solution"]), reference_answer(item["naive_solution"])]
            for item in train
        }
        outcomes = {(row["id"], row["index"]): row["passed"] for row in judge_locally(train, samples)}
        assert len(outcomes) == 2 * len(train)
        assert all(outcomes[item["id"], 0] and not outcomes[item["id"], 1] for item in train)

    def test_solutions_define_the_named_function_and_never_solve(self, in_place_rows):
        for item in in_place_rows[0]:
            entry_point = item["meta"]["entry_point"]
            assert item["meta"]["presentation"] == "in_place" and item["tests"]["entry_point"] == entry_point
            for solution in (item["reference_solution"], item["naive_solution"]):
                assert f"def {entry_point}(" in solution and "def solve(" not in solution
                assert "lib_api" not in solution

    def test_the_three_datasets_are_built_from_scored_samples(self, in_place_rows, tmp_path):
        train, held_out = in_place_rows
        samples = {
            item["id"]: [reference_answer(item["reference_solution"]), reference_answer(item["naive_solution"])]
            for item in train
        }
        write_jsonl(tmp_path / "items.jsonl", train)
        write_jsonl(tmp_path / "eval.jsonl", held_out)
        write_jsonl(tmp_path / "samples.jsonl", [{"id": i, "completions": texts} for i, texts in samples.items()])
        write_jsonl(tmp_path / "scores.jsonl", judge_locally(train, samples))
        argv = [
            "datasets", "--items", str(tmp_path / "items.jsonl"), "--samples", str(tmp_path / "samples.jsonl"),
            "--scores", str(tmp_path / "scores.jsonl"), "--out-dir", str(tmp_path / "out"),
            "--eval-items", str(tmp_path / "eval.jsonl"),
        ]  # fmt: skip
        assert data_pipeline_main(argv) == 0
        by_prompt = {item["prompt"][1]["content"]: item for item in train}

        reference_rows = read_jsonl(tmp_path / "out" / "reference_sft.jsonl")
        assert len(reference_rows) == len(train)
        for row in reference_rows:
            item = by_prompt[row["prompt"][1]["content"]]
            answer = row["prompt"][-1]
            assert answer["role"] == "assistant"
            assert answer["content"] == reference_answer(item["reference_solution"])
            assert answer["content"].rsplit("def ", 1)[-1].startswith(f"{item['meta']['entry_point']}(")

        grpo_rows = read_jsonl(tmp_path / "out" / "offline_grpo.jsonl")
        assert len(grpo_rows) == len(train)
        for row in grpo_rows:
            item = by_prompt[row["prompt"][1]["content"]]
            assert row["rewards"] == [1.0, 0.0]
            assert [turn[0]["content"] for turn in row["completions"]] == [
                reference_answer(item["reference_solution"]),
                reference_answer(item["naive_solution"]),
            ]

        rft_rows = read_jsonl(tmp_path / "out" / "rft_sft.jsonl")
        assert len(rft_rows) == len(train)
        assert all(
            row["prompt"][-1]["content"]
            == reference_answer(by_prompt[row["prompt"][1]["content"]]["reference_solution"])
            for row in rft_rows
        )
        report_file = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
        assert report_file["leakage_checked_against_eval_items"] == len(held_out)

    def test_in_place_eval_items_are_refused_as_training_data(self, in_place_rows):
        train, held_out = in_place_rows
        check_train_items(train, held_out)
        with pytest.raises(LeakageError):
            check_train_items(held_out)


class TestTrainOverrides:
    def test_overrides_reach_every_train_call_as_one_comma_list_and_never_the_merge(self, tmp_path):
        runner = FakeRunner()
        settings = parse(tmp_path, "--train-override", "learning_rate=3e-6", "--train-override", "kl_beta=0.05")
        make_experiment(settings, runner)[0].run("all")
        train = runner.commands("--stage train")
        assert len(train) == 3
        assert {option(argv, "--overrides") for argv in train} == {"kl_beta=0.05,learning_rate=3e-6"}
        assert all("--overrides" not in argv for argv in runner.commands("--stage merge"))

    def test_no_override_leaves_the_train_command_unchanged(self, tmp_path):
        runner = FakeRunner()
        make_experiment(parse(tmp_path), runner)[0].run("all")
        assert all("--overrides" not in argv for argv in runner.commands("--stage train"))

    def test_the_manifest_records_the_sorted_overrides(self, tmp_path):
        first = parse(tmp_path, "--train-override", "learning_rate=3e-6", "--train-override", "kl_beta=0.05")
        second = parse(tmp_path, "--train-override", "kl_beta=0.05", "--train-override", "learning_rate=3e-6")
        assert first.manifest()["train_overrides"] == ["kl_beta=0.05", "learning_rate=3e-6"]
        assert first.manifest() == second.manifest()
        assert parse(tmp_path).manifest()["train_overrides"] == []

    def test_a_folder_started_with_other_overrides_is_refused(self, tmp_path):
        make_experiment(parse(tmp_path, "--train-override", "kl_beta=0.05"), FakeRunner())[0].run("data")
        for changed in (parse(tmp_path), parse(tmp_path, "--train-override", "kl_beta=0.1")):
            with pytest.raises(exp.ExperimentError, match="train_overrides"):
                make_experiment(changed, FakeRunner())[0].run("data")

    def test_a_folder_from_before_the_overrides_continues_without_them_and_refuses_new_ones(self, tmp_path):
        make_experiment(parse(tmp_path), FakeRunner())[0].run("data")
        saved = tmp_path / "unit" / "experiment.json"
        payload = json.loads(saved.read_text(encoding="utf-8"))
        del payload["manifest"]["train_overrides"]
        saved.write_text(json.dumps(payload), encoding="utf-8")
        assert make_experiment(parse(tmp_path), FakeRunner())[0].run("data") == 0
        with pytest.raises(exp.ExperimentError, match="train_overrides"):
            make_experiment(parse(tmp_path, "--train-override", "kl_beta=0.05"), FakeRunner())[0].run("data")

    @pytest.mark.parametrize(
        "override", ["kl_beta", "kl_beta=0.05;id", "kl_beta=$(id)", "output_dir=x", "kl_beta=0.05 --x=1"]
    )
    def test_a_malformed_or_reserved_override_is_refused_before_any_work(self, tmp_path, override):
        with pytest.raises(exp.ExperimentError, match="--train-override"):
            parse(tmp_path, "--train-override", override)

    def test_a_repeated_override_key_is_refused(self, tmp_path):
        with pytest.raises(exp.ExperimentError, match="distinct"):
            parse(tmp_path, "--train-override", "kl_beta=0.05", "--train-override", "kl_beta=0.1")

    def test_the_summary_names_the_overrides(self, tmp_path):
        settings = parse(tmp_path, "--train-override", "kl_beta=0.05")
        make_experiment(settings, FakeRunner())[0].run("all")
        summary = json.loads((settings.results_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["train_overrides"] == ["kl_beta=0.05"]
