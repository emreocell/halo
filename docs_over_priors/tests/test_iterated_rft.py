"""The iterated RFT recipe driven by a fake command runner: no Modal, no Hugging Face, no network, no GPU."""

import itertools
import json
from pathlib import Path

import pytest

from docs_over_priors.data_pipeline.cli import REJECTION_SFT_FILE
from docs_over_priors.data_pipeline.records import read_jsonl
from docs_over_priors.eval.run_eval import EXTERNAL_EVALS
from docs_over_priors.modal import experiment as exp
from docs_over_priors.modal import iterated_rft as rft
from docs_over_priors.tests.test_experiment import KEYS, FakeRunner, eval_fixture, option, write_replay

HF_MODULE = "docs_over_priors.hf_jobs"


class RecipeRunner(FakeRunner):
    """The experiment's fake runner plus the HF Jobs CLI: each train prints a fresh adapter URI, as the CLI does."""

    # Shared by every runner, so a retrain in a later run of the same test never repeats an earlier URI.
    train_ids = itertools.count(1)

    def __init__(self, fail_on: str | None = None, broken_external: str | None = None):
        super().__init__(fail_on=fail_on)
        self.broken_external = broken_external

    def __call__(self, argv, log_path: Path, environment) -> int:
        code = super().__call__(argv, log_path, environment)
        if not code and hf_stage(argv) == "train":
            run = f"{option(list(argv), '--output-name')}-{next(self.train_ids):012x}"
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"hf://datasets/someone/halo-dop-work/runs/{run}/outputs/adapter\n")
        return code

    def modal(self, argv: list[str]) -> int:
        stage = hf_stage(argv)
        if stage is None:
            return super().modal(argv)
        out = Path(option(argv, "--out"))
        assert not out.exists(), "the HF CLI refuses an existing output"
        if stage == "sample":
            ids = [row["id"] for row in read_jsonl(Path(option(argv, "--input-path")))]
            completions = [
                f"```python\ndef solve():\n    return {i}\n```" for i in range(int(option(argv, "--num-samples")))
            ]
            out.write_text("".join(json.dumps({"id": i, "completions": completions}) + "\n" for i in ids), "utf-8")
        elif stage == "train":
            out.write_text(json.dumps({"config": option(argv, "--config-name")}), encoding="utf-8")
        else:
            self.write_eval(argv, out)
        return 0

    def write_eval(self, argv: list[str], out: Path) -> None:
        result = eval_fixture(presentation=option(argv, "--presentation"), pools=option(argv, "--pools"), natural="ok")
        result["external"][exp.EXTERNAL_EVAL]["samples"] = {"per_item": int(option(argv, "--cua-samples"))}
        for name in option(argv, "--external").split(","):
            result["external"].setdefault(name, {"status": "ok"})
        if self.broken_external:
            result["external"][self.broken_external] = {"status": "skipped", "reason": "no network"}
        out.write_text(json.dumps(result), encoding="utf-8")
        tuned = "--adapter" in argv
        rows = [
            {
                "seed": 0,
                "id": f"m{i}",
                "control": False,
                "presentation": "module",
                "outcomes": [float(tuned or i == 0)],
            }
            for i in range(4)
        ]
        rows += [{"benchmark": "humaneval", "id": f"HumanEval/{i}", "sample": 0, "passed": tuned} for i in range(3)]
        rows += [{"benchmark": "general", "seed": 0, "id": f"g{i}", "passed": i == 0} for i in range(3)]
        Path(option(argv, "--completions-out")).write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")


def hf_stage(argv) -> str | None:
    argv = list(argv)
    return argv[argv.index(HF_MODULE) + 1] if HF_MODULE in argv else None


def parse(tmp_path: Path, *extra: str, replay: Path | list[Path] | None = None) -> rft.RecipeSettings:
    replay = replay or write_replay(tmp_path / "replay.jsonl", 3)
    return rft.settings_from_args(rft.build_parser().parse_args(arguments(tmp_path, replay, *extra)))


def arguments(tmp_path: Path, replay: Path | list[Path] | None, *extra: str) -> list[str]:
    argv = [
        "--name", "unit", "--results-root", str(tmp_path / "results"), "--keys-script", KEYS,
        "--items-per-level", "4", "--levels", "2", "3", "--seed-base", "7", "--k", "4",
        "--eval-seeds", "0", "1", "--eval-n", "6", "--cua-n", "20", *extra,
    ]  # fmt: skip
    if replay is None:
        return argv
    files = replay if isinstance(replay, list) else [replay]
    return ["--replay", *map(str, files), *argv]


def make_recipe(settings: rft.RecipeSettings, runner: RecipeRunner, confirm=lambda question: False):
    messages: list[str] = []
    recipe = rft.IteratedRft(settings, runner, confirm=confirm, out=messages.append, sleep=lambda seconds: None)
    return recipe, messages


def run(settings: rft.RecipeSettings, runner: RecipeRunner | None = None) -> tuple[int, RecipeRunner, list[str]]:
    runner = runner or RecipeRunner()
    recipe, messages = make_recipe(settings, runner)
    return recipe.run_recipe(), runner, messages


def stage_of(argv: list[str]) -> str:
    """A readable name for a command: the HF stage with its output name, the Modal script, or the pipeline step."""
    joined = " ".join(argv)
    if HF_MODULE in argv:
        return f"hf-{hf_stage(argv)}:{option(argv, '--output-name')}"
    for script in ("sample_vllm.py", "score_batch.py"):
        if script in joined:
            return script
    if "volume get" in joined:
        return "fetch"
    if "docs_over_priors.data_pipeline" in argv:
        return argv[argv.index("docs_over_priors.data_pipeline") + 1]
    return "build"


def adapter_of(settings: rft.RecipeSettings, number: int) -> str:
    folder = settings.experiment.results_dir / f"round{number}"
    return (folder / "adapter.txt").read_text(encoding="utf-8").strip()


class TestStages:
    def test_the_recipe_runs_its_stages_in_order(self, tmp_path):
        code, runner, _ = run(parse(tmp_path))
        assert code == 0
        stages = [stage_of(argv) for argv in runner.calls if stage_of(argv) != "hf-eval:unit-eval-base"]
        assert stages[:-2] == [
            *["build"] * 4,
            "prompts",
            "sample_vllm.py", "fetch", "score-input", "score_batch.py", "datasets", "hf-train:unit-r1",
            "hf-sample:unit-r2-sample", "score-input", "score_batch.py", "datasets", "hf-train:unit-r2",
        ]  # fmt: skip
        assert sorted(stages[-2:]) == ["hf-eval:unit-eval-r1", "hf-eval:unit-eval-r2"]
        assert [stage_of(argv) for argv in runner.calls].count("hf-eval:unit-eval-base") == 1

    def test_round_two_samples_the_round_one_adapter_on_the_same_prompts(self, tmp_path):
        settings = parse(tmp_path)
        _, runner, _ = run(settings)
        (modal_sample,) = runner.commands("sample_vllm.py")
        (hf_sample,) = runner.commands(f"{HF_MODULE} sample")
        assert option(hf_sample, "--input-path") == option(modal_sample, "--input-path")
        assert option(hf_sample, "--adapter") == adapter_of(settings, 1)
        assert option(hf_sample, "--model") == "base"
        assert option(hf_sample, "--num-samples") == option(modal_sample, "--num-samples") == "4"

    def test_every_round_trains_the_rft_recipe_from_the_base_model_on_its_own_rows(self, tmp_path):
        settings = parse(tmp_path)
        _, runner, _ = run(settings)
        trains = runner.commands(f"{HF_MODULE} train")
        assert [option(argv, "--config-name") for argv in trains] == ["sft_rft", "sft_rft"]
        assert all("--adapter" not in argv and "--model" not in argv for argv in trains)
        folder = settings.experiment.results_dir
        assert [option(argv, "--dataset-path") for argv in trains] == [
            str(folder / f"round{number}" / "datasets" / REJECTION_SFT_FILE) for number in (1, 2)
        ]
        assert adapter_of(settings, 1) != adapter_of(settings, 2)

    def test_the_base_and_every_round_are_evaluated_through_the_adapter_path(self, tmp_path):
        settings = parse(tmp_path)
        _, runner, _ = run(settings)
        evals = {option(argv, "--output-name"): argv for argv in runner.commands(f"{HF_MODULE} eval")}
        assert sorted(evals) == ["unit-eval-base", "unit-eval-r1", "unit-eval-r2"]
        assert "--adapter" not in evals["unit-eval-base"]
        for number in (1, 2):
            assert option(evals[f"unit-eval-r{number}"], "--adapter") == adapter_of(settings, number)
        for argv in evals.values():
            assert option(argv, "--model") == "base"
            assert option(argv, "--external") == "code_update_arena,natural,general,humaneval"
            assert (option(argv, "--presentation"), option(argv, "--pools")) == ("mixed", "all")
            assert (option(argv, "--cua-n"), option(argv, "--cua-samples")) == ("20", "3")
            assert argv[argv.index("--seeds") + 1 : argv.index("--seeds") + 3] == ["0", "1"]

    def test_hf_jobs_run_through_the_key_wrapper_and_write_inside_the_results_folder(self, tmp_path):
        settings = parse(tmp_path, "--hf-repo", "someone/halo-dop-work")
        _, runner, _ = run(settings)
        for argv in runner.commands(HF_MODULE):
            assert argv[2:5] == ["-File", KEYS, "run"]
            assert option(argv, "--repo") == "someone/halo-dop-work"
            assert Path(option(argv, "--out")).is_relative_to(settings.experiment.results_dir)

    def test_the_first_round_can_sample_on_hf_without_an_adapter(self, tmp_path):
        _, runner, _ = run(parse(tmp_path, "--first-sampler", "hf"))
        assert runner.commands("sample_vllm.py") == []
        first, second = runner.commands(f"{HF_MODULE} sample")
        assert "--adapter" not in first and "--adapter" in second

    def test_the_paired_report_compares_each_round_with_the_base_and_the_round_before(self, tmp_path):
        settings = parse(tmp_path)
        run(settings)
        report = (settings.experiment.results_dir / "report" / "paired.txt").read_text(encoding="utf-8")
        assert "== r1 vs base" in report and "== r2 vs base" in report and "== r2 vs r1" in report
        reports = json.loads((settings.experiment.results_dir / "report" / "paired.json").read_text("utf-8"))
        assert reports["r1 vs base"]["humaneval"]["difference"] == 1.0
        assert reports["r2 vs r1"]["humaneval"]["difference"] == 0.0
        assert reports["r1 vs base"]["mutated"]["n"] == 4

    def test_a_requested_external_eval_that_did_not_run_fails_its_stage(self, tmp_path):
        settings = parse(tmp_path)
        code, _, messages = run(settings, RecipeRunner(broken_external="humaneval"))
        assert code == 1
        assert any("FAILED eval-base" in message and "humaneval" in message for message in messages)
        assert not (settings.experiment.results_dir / "report").exists()


class TestReplay:
    def test_the_replay_rows_are_mixed_whole_into_every_round(self, tmp_path):
        replay = write_replay(tmp_path / "replay.jsonl", 3)
        settings = parse(tmp_path, replay=replay)
        run(settings)
        replay_prompts = [row["prompt"] for row in read_jsonl(replay)]
        for number in (1, 2):
            folder = settings.experiment.results_dir / f"round{number}"
            task_rows = read_jsonl(folder / "pipeline" / REJECTION_SFT_FILE)
            final = [row["prompt"] for row in read_jsonl(folder / "datasets" / REJECTION_SFT_FILE)]
            assert task_rows and len(final) == len(task_rows) + len(replay_prompts)
            assert all(prompt in final for prompt in replay_prompts)

    def test_the_command_refuses_to_start_without_a_replay_file(self, tmp_path, capsys):
        with pytest.raises(SystemExit):
            rft.main(arguments(tmp_path, None), runner=RecipeRunner())
        assert "--replay" in capsys.readouterr().err

    @pytest.mark.parametrize("problem", ["missing", "empty", "foreign system message"])
    def test_an_unusable_replay_file_stops_before_any_command(self, tmp_path, problem):
        replay = tmp_path / "replay.jsonl"
        if problem == "empty":
            replay.write_text("", encoding="utf-8")
        elif problem == "foreign system message":
            write_replay(replay, 2, system="You are a pirate.")
        runner = RecipeRunner()
        assert rft.main(arguments(tmp_path, replay), runner=runner) == 2
        assert runner.calls == []
        assert not (tmp_path / "results").exists()

    def test_a_changed_replay_file_refuses_to_continue_the_results_folder(self, tmp_path):
        replay = write_replay(tmp_path / "replay.jsonl", 3)
        run(parse(tmp_path, replay=replay))
        write_replay(replay, 4)
        with pytest.raises(exp.ExperimentError, match="extra_sft"):
            make_recipe(parse(tmp_path, replay=replay), RecipeRunner())[0].run_recipe()


def two_replays(tmp_path: Path) -> tuple[Path, Path]:
    """Two replay files with different sizes and prompts, so a round's dataset shows which one it mixed in."""
    small = write_replay(tmp_path / "small.jsonl", 2)
    large = write_replay(tmp_path / "large.jsonl", 5)
    return small, large


def user_texts(path: Path) -> list[str]:
    return [row["prompt"][1]["content"] for row in read_jsonl(path)]


class TestReplayPerRound:
    def test_round_one_mixes_the_first_file_and_round_two_the_second(self, tmp_path):
        small, large = two_replays(tmp_path)
        settings = parse(tmp_path, replay=[small, large])
        assert settings.replays == (small.resolve(), large.resolve())
        assert (settings.replay_for(1), settings.replay_for(2)) == settings.replays
        assert run(settings)[0] == 0
        folder = settings.experiment.results_dir
        for number, path in ((1, small), (2, large)):
            task_rows = read_jsonl(folder / f"round{number}" / "pipeline" / REJECTION_SFT_FILE)
            final = user_texts(folder / f"round{number}" / "datasets" / REJECTION_SFT_FILE)
            expected = user_texts(path)
            assert len(final) == len(task_rows) + len(expected)
            assert all(text in final for text in expected)
            # The large file's extra prompts reach round 2 only.
            assert ("general task 4" in final) is (number == 2)
            report = json.loads((folder / f"round{number}" / "datasets" / "dataset_report.json").read_text("utf-8"))
            assert report["extra_sft"] == [path.name]
            assert report["replay_rows_available"] == len(expected)

    def test_a_single_file_is_used_by_every_round_and_the_manifest_is_unchanged(self, tmp_path):
        replay = write_replay(tmp_path / "replay.jsonl", 3)
        settings = parse(tmp_path, replay=replay)
        assert settings.replays == (replay.resolve(),) * 2
        assert not settings.replay_differs_by_round
        manifest = settings.manifest()
        assert "replay_by_round" not in manifest
        assert [entry["name"] for entry in manifest["extra_sft"]] == ["replay.jsonl"]
        run(settings)
        folder = settings.experiment.results_dir
        assert "replay_by_round" not in json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        assert "replay by round" not in (folder / "report" / "paired.txt").read_text(encoding="utf-8")

    def test_the_same_file_repeated_for_every_round_counts_as_one_file(self, tmp_path):
        replay = write_replay(tmp_path / "replay.jsonl", 3)
        repeated = parse(tmp_path, replay=[replay, replay])
        assert repeated.manifest() == parse(tmp_path, replay=replay).manifest()

    def test_the_manifest_summary_and_report_record_each_rounds_file(self, tmp_path):
        small, large = two_replays(tmp_path)
        settings = parse(tmp_path, replay=[small, large])
        run(settings)
        manifest = settings.manifest()
        assert [(row["round"], row["name"]) for row in manifest["replay_by_round"]] == [
            (1, "small.jsonl"),
            (2, "large.jsonl"),
        ]
        folder = settings.experiment.results_dir
        saved = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))["manifest"]
        assert saved["replay_by_round"] == manifest["replay_by_round"]
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        assert summary["replay_by_round"] == manifest["replay_by_round"]
        report = (folder / "report" / "paired.txt").read_text(encoding="utf-8")
        assert "replay by round: r1=small.jsonl, r2=large.jsonl" in report

    def test_three_files_for_two_rounds_are_refused_naming_both_numbers(self, tmp_path):
        files = [write_replay(tmp_path / f"replay{index}.jsonl", 2) for index in range(3)]
        with pytest.raises(exp.ExperimentError, match=r"got 3 files for --rounds 2"):
            parse(tmp_path, replay=files)
        runner = RecipeRunner()
        assert rft.main(arguments(tmp_path, files), runner=runner) == 2
        assert runner.calls == [] and not (tmp_path / "results").exists()

    def test_the_count_follows_the_rounds_option(self, tmp_path):
        files = [write_replay(tmp_path / f"replay{index}.jsonl", 2 + index) for index in range(3)]
        settings = parse(tmp_path, "--rounds", "3", replay=files)
        assert [settings.replay_for(number) for number in settings.round_numbers] == [path.resolve() for path in files]
        with pytest.raises(exp.ExperimentError, match=r"got 3 files for --rounds 4"):
            parse(tmp_path, "--rounds", "4", replay=files)

    def test_every_file_is_checked_before_any_command(self, tmp_path):
        good = write_replay(tmp_path / "good.jsonl", 2)
        bad = write_replay(tmp_path / "bad.jsonl", 2, system="You are a pirate.")
        empty = tmp_path / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        for files in ([good, bad], [bad, good], [good, empty], [empty, good], [good, tmp_path / "absent.jsonl"]):
            runner = RecipeRunner()
            assert rft.main(arguments(tmp_path, files), runner=runner) == 2
            assert runner.calls == [] and not (tmp_path / "results").exists()

    def test_the_estimate_counts_each_rounds_own_replay_rows(self, tmp_path):
        small, large = two_replays(tmp_path)
        per_round, _ = make_recipe(parse(tmp_path, replay=[small, large]), RecipeRunner())
        assert per_round._train_rows(2, None) - per_round._train_rows(1, None) == 5 - 2
        uniform, _ = make_recipe(parse(tmp_path, replay=large), RecipeRunner())
        assert uniform._train_rows(1, None) == per_round._train_rows(2, None)
        costs = {line.label: line for line in per_round.pending_costs()}
        assert costs["train-r2"].gpu_seconds - costs["train-r1"].gpu_seconds == pytest.approx(
            rft.HF_TRAIN_SECONDS_PER_ROW * 3
        )

    @pytest.mark.parametrize("change", ["swapped", "second file replaced", "one file for both rounds"])
    def test_resuming_with_other_replay_files_is_refused(self, tmp_path, change):
        small, large = two_replays(tmp_path)
        run(parse(tmp_path, replay=[small, large]))
        files = {
            "swapped": [large, small],
            "second file replaced": [small, write_replay(tmp_path / "other.jsonl", 6)],
            "one file for both rounds": [small],
        }[change]
        runner = RecipeRunner()
        recipe, _ = make_recipe(parse(tmp_path, replay=files), runner)
        with pytest.raises(exp.ExperimentError, match="different"):
            recipe.run_recipe()
        assert runner.calls == []

    def test_a_per_round_folder_resumes_with_the_same_files_and_runs_nothing(self, tmp_path):
        small, large = two_replays(tmp_path)
        settings = parse(tmp_path, replay=[small, large])
        run(settings)
        code, runner, _ = run(settings)
        assert code == 0 and runner.calls == []

    def test_a_folder_started_with_one_file_refuses_a_per_round_resume(self, tmp_path):
        small, large = two_replays(tmp_path)
        run(parse(tmp_path, replay=small))
        recipe, _ = make_recipe(parse(tmp_path, replay=[small, large]), RecipeRunner())
        with pytest.raises(exp.ExperimentError, match="replay_by_round"):
            recipe.run_recipe()


class TestResume:
    def test_a_rerun_after_success_runs_nothing(self, tmp_path):
        settings = parse(tmp_path)
        run(settings)
        code, runner, messages = run(settings)
        assert code == 0
        assert runner.calls == []
        assert not any("estimated cost" in message for message in messages)

    def test_a_failed_round_resumes_without_repeating_finished_gpu_stages(self, tmp_path):
        settings = parse(tmp_path)
        code, first, _ = run(settings, RecipeRunner(fail_on="--output-name unit-r2 "))
        assert code == 1
        assert len(first.commands(f"{HF_MODULE} train")) == 2
        assert [option(argv, "--output-name") for argv in first.commands(f"{HF_MODULE} eval")] == ["unit-eval-base"]
        code, second, _ = run(settings)
        assert code == 0
        assert {stage_of(argv) for argv in second.calls} == {
            "hf-train:unit-r2",
            "hf-eval:unit-eval-r1",
            "hf-eval:unit-eval-r2",
        }

    def test_a_retrained_round_one_redoes_round_two_and_its_evals_but_not_the_base_eval(self, tmp_path):
        settings = parse(tmp_path)
        run(settings)
        old = adapter_of(settings, 1)
        (settings.experiment.results_dir / "markers" / "train-r1.json").unlink()
        _, runner, _ = run(settings)
        new = adapter_of(settings, 1)
        assert new != old
        (sample,) = runner.commands(f"{HF_MODULE} sample")
        assert option(sample, "--adapter") == new
        assert runner.commands("sample_vllm.py") == []
        assert sorted(option(argv, "--output-name") for argv in runner.commands(f"{HF_MODULE} eval")) == [
            "unit-eval-r1",
            "unit-eval-r2",
        ]


class TestCost:
    def test_the_estimate_prices_each_stage_on_its_hardware_before_any_command(self, tmp_path):
        settings = parse(tmp_path)
        recipe, _ = make_recipe(settings, RecipeRunner())
        lines = {line.label: line for line in recipe.pending_costs()}
        assert sorted(lines) == sorted(
            ["sample-r1", "sample-r2", "train-r1", "train-r2", "eval-base", "eval-r1", "eval-r2"]
        )
        assert (lines["sample-r1"].gpu, lines["sample-r1"].usd_per_hour) == ("H100", exp.H100_USD_PER_HOUR)
        assert {(line.gpu, line.usd_per_hour) for name, line in lines.items() if name != "sample-r1"} == {
            ("H200", 5.0)
        }
        code, runner, messages = run(settings)
        first_command = next(i for i, message in enumerate(messages) if message.split()[1] == "start")
        assert any("estimated cost" in message for message in messages[:first_command])

    def test_l40s_jobs_take_longer_and_cost_less_per_hour(self, tmp_path):
        h200, _ = make_recipe(parse(tmp_path), RecipeRunner())
        l40s, _ = make_recipe(parse(tmp_path, "--eval-flavor", "l40sx1"), RecipeRunner())
        fast = {line.label: line for line in h200.pending_costs()}["eval-base"]
        slow = {line.label: line for line in l40s.pending_costs()}["eval-base"]
        assert slow.gpu == "L40S" and slow.gpu_seconds > fast.gpu_seconds and slow.usd_per_hour == 1.8

    def test_estimate_only_prints_and_touches_nothing(self, tmp_path):
        runner = RecipeRunner()
        recipe, messages = make_recipe(parse(tmp_path, "--estimate-only"), runner)
        assert recipe.run_recipe() == 0
        assert runner.calls == [] and not (tmp_path / "results").exists()
        assert "eval-r2" in messages[0] and "total" in messages[0]

    def test_a_large_estimate_without_consent_stops_everything(self, tmp_path):
        runner = RecipeRunner()
        recipe, _ = make_recipe(parse(tmp_path, "--items-per-level", "2000", "--rounds", "4"), runner)
        with pytest.raises(exp.ExperimentError, match="cost guard"):
            recipe.run_recipe()
        assert runner.calls == []

    def test_a_timeout_the_job_cap_cannot_cover_is_refused_up_front(self, tmp_path):
        with pytest.raises(exp.ExperimentError, match="eval timeout"):
            parse(tmp_path, "--eval-timeout", "36000")

    def test_the_external_timings_cover_every_recipe_external_eval_but_code_update_arena(self):
        # Side-effect benchmarks (mbpp_test, gsm8k, ...) are registered evals the recipe does not run.
        assert set(rft.RECIPE_EXTERNAL) <= set(EXTERNAL_EVALS)
        assert set(rft.HF_EVAL_SECONDS_PER_EXTERNAL) == set(rft.RECIPE_EXTERNAL) - {exp.EXTERNAL_EVAL}

    def test_the_summary_prices_the_finished_stages(self, tmp_path):
        settings = parse(tmp_path)
        run(settings)
        summary = json.loads((settings.experiment.results_dir / "summary.json").read_text(encoding="utf-8"))
        assert set(summary["approx_gpu_usd"]) == {
            "sample-r1",
            "sample-r2",
            "train-r1",
            "train-r2",
            "eval-base",
            "eval-r1",
            "eval-r2",
        }
