"""The experiment orchestrator and its report, driven by a fake command runner: no Modal, no network, no GPU."""

import json
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from docs_over_priors.build.splits import SEED_RANGES, SEEDS_PER_RUN, split_pairs
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.cli import main as data_pipeline_main
from docs_over_priors.data_pipeline.records import read_jsonl
from docs_over_priors.modal import experiment as exp
from docs_over_priors.modal import experiment_report as report

REPO_ROOT = Path(__file__).resolve().parents[2]
KEYS = "keys-wrapper.ps1"
SLICE_NAMES = ("unseen_family_mutated", "seen_family_mutated", "mutated", "control")
PARALLEL_WAIT_SECONDS = 20


def eval_fixture(offset: float = 0.0, external: str | None = "ok") -> dict:
    """A result JSON shaped like `run_eval`'s: four slices and the CodeUpdateArena conditions."""
    result = {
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

    def __init__(self, fail_on: str | None = None, external: str | None = "ok", barrier_parties: int = 0):
        self.calls: list[list[str]] = []
        self.fail_on, self.external = fail_on, external
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(barrier_parties) if barrier_parties else None
        self.prompts_file: Path | None = None
        self.samples_per_prompt = 0

    def __call__(self, argv, log_path: Path) -> int:
        argv = list(argv)
        with self.lock:
            self.calls.append(argv)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("fake log\n", encoding="utf-8")
        if self.fail_on and self.fail_on in " ".join(argv):
            return 1
        if argv[0] == sys.executable:
            return self.local(argv)
        return self.modal(argv)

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
        elif "volume get" in joined:
            self.write_samples(Path(argv[argv.index("get") + 3]))
        elif "score_batch.py" in joined:
            self.write_scores(Path(option(argv, "--input-path")), Path(option(argv, "--output-path")))
        elif "--stage train" in joined and self.barrier is not None:
            self.barrier.wait(timeout=PARALLEL_WAIT_SECONDS)
        elif "run_eval.py" in joined:
            target = Path(option(argv, "--out"))
            target.write_text(json.dumps(eval_fixture(external=self.external)), encoding="utf-8")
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


def parse(tmp_path: Path, *extra: str, methods: tuple[str, ...] = ("ref", "rft", "grpo")) -> exp.Settings:
    argv = [
        "--name", "unit", "--items-per-level", "4", "--levels", "2", "3", "--seed-base", "7", "--k", "4",
        "--methods", *methods, "--results-root", str(tmp_path), "--keys-script", KEYS, "--cua-n", "20",
        "--eval-seeds", "0", "1", "--eval-n", "6", "--max-steps", "4", *extra,
    ]  # fmt: skip
    return exp.settings_from_args(exp.build_parser().parse_args(argv))


def make_experiment(settings: exp.Settings, runner: FakeRunner, confirm=lambda question: False):
    messages: list[str] = []
    return exp.Experiment(settings, runner, confirm=confirm, out=messages.append), messages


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
        mixed = exp.mix_replay(self.rows(30), [{"replay": index} for index in range(40)], 0.25, seed=1)
        replay = [row for row in mixed if "replay" in row]
        assert len(mixed) == 40 and len(replay) == 10

    def test_without_a_fraction_every_replay_row_is_appended(self):
        mixed = exp.mix_replay(self.rows(5), [{"replay": index} for index in range(3)], None, seed=1)
        assert len(mixed) == 8 and sum("replay" in row for row in mixed) == 3

    def test_mix_is_deterministic_and_shuffled(self):
        replay = [{"replay": index} for index in range(20)]
        first, second = (exp.mix_replay(self.rows(20), replay, 0.5, seed=3) for _ in range(2))
        assert first == second
        assert first != [*self.rows(20), *replay[:20]]

    def test_too_few_replay_rows_raise(self):
        with pytest.raises(exp.ExperimentError, match="needs 30 replay rows"):
            exp.mix_replay(self.rows(30), [{"replay": 0}], 0.5, seed=1)

    def test_rows_must_start_with_the_fixed_system_message(self, tmp_path):
        path = write_replay(tmp_path / "other.jsonl", 1, system="You are helpful.")
        with pytest.raises(exp.ExperimentError, match="fixed system message"):
            exp.load_replay_rows([path], set())

    def test_rows_must_end_with_an_assistant_answer(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        row = {"prompt": [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": "a"}] * 2}
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(exp.ExperimentError, match="assistant"):
            exp.load_replay_rows([path], set())

    def test_a_row_equal_to_an_eval_prompt_is_refused(self, tmp_path):
        path = write_replay(tmp_path / "replay.jsonl", 1)
        row = read_jsonl(path)[0]
        fingerprint = exp.prompt_fingerprint(row)
        with pytest.raises(exp.ExperimentError, match="identical to an eval item"):
            exp.load_replay_rows([path], {fingerprint})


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
        for needle in ("sample_vllm.py", "score_batch.py", "volume get"):
            assert not runner.commands(needle)
        assert (settings.results_dir / "datasets" / "reference_sft.jsonl").is_file()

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
        capped, _ = make_experiment(parse(tmp_path, methods=("grpo",)), FakeRunner())
        full = replace(parse(tmp_path, methods=("grpo",)), max_steps=0, items_per_level=500)
        uncapped, _ = make_experiment(full, FakeRunner())
        assert (
            capped.estimate(False, True, False)[0].gpu_seconds < uncapped.estimate(False, True, False)[0].gpu_seconds
        )


class TestEvalVerification:
    def test_a_skipped_external_eval_fails_the_step(self, tmp_path):
        settings = parse(tmp_path, methods=("base",))
        experiment, messages = make_experiment(settings, FakeRunner(external="skipped"))
        assert experiment.run("eval") == 1
        assert any("did not run" in message for message in messages)
        assert not experiment.workspace.is_done("eval-base", "unit-base")

    def test_cua_zero_needs_no_external_result(self, tmp_path):
        settings = parse(tmp_path, "--cua-n", "0", methods=("base",))
        runner = FakeRunner(external=None)
        assert make_experiment(settings, runner)[0].run("eval") == 0
        assert "--external" not in runner.commands("run_eval.py")[0]


class TestReport:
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
