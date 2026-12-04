"""The recipe's final stage: teacher rows and rationale comments from published files, with fake rows and no network."""

import hashlib
import json
from pathlib import Path

import pytest

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.cli import REJECTION_SFT_FILE
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.data_pipeline.leakage import prompt_fingerprint
from docs_over_priors.data_pipeline.sft_rows import build_sft_row
from docs_over_priors.distill import cli as distill_cli
from docs_over_priors.distill import rationale
from docs_over_priors.modal import experiment as exp
from docs_over_priors.modal import final_rows
from docs_over_priors.modal import iterated_rft as rft
from docs_over_priors.modal.replay_datasets import finalize_datasets
from docs_over_priors.tests.test_experiment import write_replay
from docs_over_priors.tests.test_iterated_rft import HF_MODULE, RecipeRunner, arguments, make_recipe, parse, run

COMMENT = "# Docs: solve now returns the item; call follows it."


def make_items(count: int = 3) -> list[dict]:
    return [
        {
            "id": f"item-{number}",
            "control": False,
            "split": "train",
            "prompt": [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": f"update {number}"},
            ],
        }
        for number in range(count)
    ]


def answer(number: int) -> str:
    return f"```python\ndef solve():\n    return {number}\n```"


def teacher_record(item: dict, number: int = 0, teacher: str = "mistral-large-4-0") -> dict:
    return {"id": item["id"], "teacher": teacher, "prompt": build_sft_row(item["prompt"], answer(number))["prompt"]}


def write_records(path: Path, records: list[dict]) -> Path:
    write_jsonl(path, records)
    return path


def annotation(row: dict, item: dict, comment: str = COMMENT) -> dict:
    return {
        "id": item["id"],
        "prompt_sha256": prompt_fingerprint(item),
        "row_sha256": final_rows.row_sha256(row),
        "comment": comment,
    }


class TestTeacherRows:
    def test_rows_are_returned_as_sft_rows_in_file_order(self, tmp_path):
        items = make_items()
        records = [teacher_record(items[2]), teacher_record(items[0], 1), teacher_record(items[1], 2)]
        rows = final_rows.load_teacher_rows(write_records(tmp_path / "t.jsonl", records), items)
        assert rows == [{"prompt": record["prompt"]} for record in records]

    def test_rows_match_by_prompt_fingerprint_not_by_position(self, tmp_path):
        items = make_items()
        shuffled = list(reversed(items))
        records = [teacher_record(item) for item in items]
        assert len(final_rows.load_teacher_rows(write_records(tmp_path / "t.jsonl", records), shuffled)) == 3

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ("foreign prompt", "not one of this run's train items"),
            ("other id", "not one of this run's train items"),
            ("extra field", "fields must be exactly"),
            ("missing teacher", "fields must be exactly"),
            ("foreign system message", "fixed system message"),
            ("empty teacher", "must name the model"),
            ("repeated row", "repeats an earlier row"),
        ],
    )
    def test_a_file_made_for_other_items_is_refused(self, tmp_path, change, message):
        items = make_items()
        first, second = teacher_record(items[0]), teacher_record(items[1])
        records = {
            "foreign prompt": [
                {**first, "prompt": [*first["prompt"][:1], {"role": "user", "content": "other"}, first["prompt"][-1]]}
            ],
            "other id": [{**first, "id": items[1]["id"]}],
            "extra field": [{**first, "sample": 0}],
            "missing teacher": [{key: value for key, value in first.items() if key != "teacher"}],
            "foreign system message": [
                {**first, "prompt": [{"role": "system", "content": "pirate"}, *first["prompt"][1:]]}
            ],
            "empty teacher": [{**first, "teacher": ""}],
            "repeated row": [first, second, first],
        }[change]
        with pytest.raises(exp.ExperimentError, match=message):
            final_rows.load_teacher_rows(write_records(tmp_path / "t.jsonl", records), items)

    def test_an_empty_or_unreadable_file_is_refused(self, tmp_path):
        (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
        (tmp_path / "broken.jsonl").write_text("{not json\n", encoding="utf-8")
        for name, message in (("empty.jsonl", "holds no rows"), ("broken.jsonl", "not valid JSON Lines")):
            with pytest.raises(exp.ExperimentError, match=message):
                final_rows.load_teacher_rows(tmp_path / name, make_items())


class TestAnnotations:
    def test_comments_load_by_row_hash(self, tmp_path):
        items = make_items()
        row = {"prompt": teacher_record(items[0])["prompt"]}
        path = write_records(tmp_path / "r.jsonl", [annotation(row, items[0])])
        assert final_rows.load_annotations(path, items) == {final_rows.row_sha256(row): COMMENT}

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ("foreign prompt", "not one of this run's train items"),
            ("other id", "not one of this run's train items"),
            ("not a comment", "one or two `# ` lines"),
            ("three lines", "one or two `# ` lines"),
            ("repeated row", "repeats an earlier row"),
        ],
    )
    def test_a_file_made_for_other_items_or_with_bad_comments_is_refused(self, tmp_path, change, message):
        items = make_items()
        row = {"prompt": teacher_record(items[0])["prompt"]}
        good = annotation(row, items[0])
        records = {
            "foreign prompt": [{**good, "prompt_sha256": "0" * 64}],
            "other id": [{**good, "id": items[1]["id"]}],
            "not a comment": [{**good, "comment": "Docs: no hash"}],
            "three lines": [{**good, "comment": "\n".join([COMMENT] * 3)}],
            "repeated row": [good, good],
        }[change]
        with pytest.raises(exp.ExperimentError, match=message):
            final_rows.load_annotations(write_records(tmp_path / "r.jsonl", records), items)


def rows_with_replay(items: list[dict]) -> tuple[list[dict], list[dict]]:
    task = [{"prompt": teacher_record(item, number)["prompt"]} for number, item in enumerate(items)]
    replay = [{"prompt": [task[0]["prompt"][0], {"role": "user", "content": "general"}, task[0]["prompt"][-1]]}]
    return [task[0], replay[0], *task[1:]], replay


class TestAnnotateRows:
    def test_known_answers_get_their_comment_and_nothing_else_changes(self):
        items = make_items()
        rows, replay = rows_with_replay(items)
        annotations = {final_rows.row_sha256(rows[0]): COMMENT, final_rows.row_sha256(rows[2]): COMMENT}
        annotated, report = final_rows.annotate_rows(rows, replay, annotations, 0.5)
        assert [row["prompt"][-1]["content"] for row in annotated] == [
            f"```python\n{COMMENT}\ndef solve():\n    return 0\n```",
            rows[1]["prompt"][-1]["content"],
            f"```python\n{COMMENT}\ndef solve():\n    return 1\n```",
            rows[3]["prompt"][-1]["content"],
        ]
        assert [row["prompt"][:-1] for row in annotated] == [row["prompt"][:-1] for row in rows]
        assert report == {
            "task_rows": 3,
            "annotated": 2,
            "without_comment": 1,
            "coverage": 0.6667,
            "annotations_unused": 0,
        }

    def test_a_replay_row_is_never_annotated_and_an_unmatched_entry_is_counted(self):
        items = make_items()
        rows, replay = rows_with_replay(items)
        stray = {"prompt": [*rows[0]["prompt"][:-1], {"role": "assistant", "content": answer(99)}]}
        annotations = {final_rows.row_sha256(row): COMMENT for row in (*replay, stray, *rows[2:])}
        annotated, report = final_rows.annotate_rows(rows, replay, annotations, 0.5)
        assert annotated[1] == rows[1]
        assert report["annotated"] == 2 and report["annotations_unused"] == 2

    def test_a_file_written_for_other_answers_is_refused_below_the_coverage_bound(self):
        items = make_items()
        rows, replay = rows_with_replay(items)
        annotations = {final_rows.row_sha256(rows[0]): COMMENT}
        with pytest.raises(exp.ExperimentError, match=r"matches 1 of 3 answers.*--rationale-min-coverage 97%"):
            final_rows.annotate_rows(rows, replay, annotations, final_rows.DEFAULT_MIN_COVERAGE)
        assert final_rows.annotate_rows(rows, replay, annotations, 0.3)[1]["annotated"] == 1

    def test_the_records_written_from_comments_annotate_the_same_rows(self, tmp_path):
        items = make_items()
        rows, replay = rows_with_replay(items)
        comments = {0: COMMENT, 2: "# Docs: a\n# Docs: b", 3: COMMENT}
        records = final_rows.annotation_records(rows, comments, items)
        assert [record["id"] for record in records] == ["item-0", "item-1", "item-2"]
        loaded = final_rows.load_annotations(write_records(tmp_path / "r.jsonl", records), items)
        annotated, _ = final_rows.annotate_rows(rows, replay, loaded, 1.0)
        assert annotated == rationale.apply_comments(rows, comments)

    def test_one_row_with_two_comments_is_refused(self):
        items = make_items(1)
        row = {"prompt": teacher_record(items[0])["prompt"]}
        with pytest.raises(exp.ExperimentError, match="another comment"):
            final_rows.annotation_records([row, row], {0: COMMENT, 1: "# Docs: other"}, items)


def round_two_rows(tmp_path: Path) -> tuple[Path, list[dict], list[dict]]:
    """A default run's folder, its train items and its round-2 RFT rows."""
    tmp_path.mkdir(exist_ok=True)
    settings = parse(tmp_path)
    assert run(settings)[0] == 0
    folder = settings.experiment.results_dir
    items = [row for path in sorted((folder / "items").glob("items_d*.jsonl")) for row in read_jsonl(path)]
    return folder, items, read_jsonl(folder / "round2" / "pipeline" / REJECTION_SFT_FILE)


def final_files(tmp_path: Path, items: list[dict], rft_rows: list[dict], *, comment_rft: bool = True):
    """A teacher-rows file for three items and a rationale file for those rows and, optionally, the RFT rows."""
    teacher = [teacher_record(item, 7) for item in items[:3]]
    teacher_path = write_records(tmp_path / "teacher_rows.jsonl", teacher)
    commented = [*(rft_rows if comment_rft else []), *({"prompt": t["prompt"]} for t in teacher)]
    records = final_rows.annotation_records(commented, dict.fromkeys(range(len(commented)), COMMENT), items)
    return teacher_path, write_records(tmp_path / "rationale_annotations.jsonl", records), teacher


def with_final_stage(tmp_path: Path, teacher: Path, rationale_file: Path | None, *extra: str) -> rft.RecipeSettings:
    flags = ["--name", "stage", "--teacher-rows", str(teacher), *extra]
    if rationale_file:
        flags += ["--rationale", str(rationale_file)]
    return parse(tmp_path, *flags)


class TestRecipeStage:
    def test_without_the_flags_the_recipe_is_unchanged(self, tmp_path):
        settings = parse(tmp_path)
        assert "final_stage" not in settings.manifest()
        assert settings.teacher_rows is None and settings.rationale is None
        code, runner, _ = run(settings)
        folder = settings.experiment.results_dir
        assert code == 0
        assert not (folder / "round2" / "teachers").exists() and not (folder / "round2" / "final").exists()
        assert not list((folder / "markers").glob("teachers-*")) and not list((folder / "markers").glob("rationale-*"))
        rebuilt = tmp_path / "rebuilt"
        finalize_datasets(
            folder / "round2" / "pipeline",
            rebuilt,
            [REJECTION_SFT_FILE],
            eval_files=sorted((folder / "eval_items").glob("*.jsonl")),
            extra_sft=[settings.replay_for(2)],
            fraction=None,
            seed=settings.experiment.seed_base,
        )
        assert (rebuilt / REJECTION_SFT_FILE).read_bytes() == (
            folder / "round2/datasets" / REJECTION_SFT_FILE
        ).read_bytes()
        trains = runner.commands(f"{HF_MODULE} train")
        assert [argv[argv.index("--dataset-path") + 1] for argv in trains] == [
            str(folder / f"round{number}" / "datasets" / REJECTION_SFT_FILE) for number in (1, 2)
        ]
        assert json.loads((folder / "experiment.json").read_text(encoding="utf-8"))["manifest"].keys() == (
            settings.manifest().keys()
        )

    def test_the_last_round_trains_on_teacher_rows_and_comments_and_the_first_is_untouched(self, tmp_path):
        base_folder, items, rft_rows = round_two_rows(tmp_path / "base")
        teacher, rationale_file, teacher_records = final_files(tmp_path, items, rft_rows)
        replay = write_replay(tmp_path / "replay.jsonl", 3)
        settings = with_final_stage(tmp_path, teacher, rationale_file)
        code, runner, _ = run(settings)
        folder = settings.experiment.results_dir
        assert code == 0

        # Round 1 is the default run's round 1; round 2 is the documented composition, byte for byte.
        assert (folder / "round1/datasets" / REJECTION_SFT_FILE).read_bytes() == (
            base_folder / "round1/datasets" / REJECTION_SFT_FILE
        ).read_bytes()
        expected = tmp_path / "expected"
        write_jsonl(expected / "pipeline.jsonl", [*rft_rows, *({"prompt": t["prompt"]} for t in teacher_records)])
        (expected / "pipeline").mkdir()
        (expected / "pipeline.jsonl").rename(expected / "pipeline" / REJECTION_SFT_FILE)
        finalize_datasets(
            expected / "pipeline",
            expected / "datasets",
            [REJECTION_SFT_FILE],
            eval_files=sorted((folder / "eval_items").glob("*.jsonl")),
            extra_sft=[replay],
            fraction=None,
            seed=settings.experiment.seed_base,
        )
        mixed = read_jsonl(expected / "datasets" / REJECTION_SFT_FILE)
        assert read_jsonl(folder / "round2/datasets" / REJECTION_SFT_FILE) == mixed
        final = folder / "round2" / "final" / REJECTION_SFT_FILE
        commented = [row for row in read_jsonl(final) if COMMENT in row["prompt"][-1]["content"]]
        assert len(read_jsonl(final)) == len(mixed) == len(rft_rows) + 3 + 3
        assert len(commented) == len(rft_rows) + 3
        trains = runner.commands(f"{HF_MODULE} train")
        assert [argv[argv.index("--dataset-path") + 1] for argv in trains] == [
            str(folder / "round1/datasets" / REJECTION_SFT_FILE),
            str(final),
        ]

    def test_the_manifest_and_the_report_record_the_hash_of_each_file(self, tmp_path):
        _, items, rft_rows = round_two_rows(tmp_path / "base")
        teacher, rationale_file, _ = final_files(tmp_path, items, rft_rows)
        settings = with_final_stage(tmp_path, teacher, rationale_file, "--rationale-min-coverage", "0.9")
        run(settings)
        folder = settings.experiment.results_dir
        expected = {
            "teacher_rows": {"name": "teacher_rows.jsonl", "sha256": hashlib.sha256(teacher.read_bytes()).hexdigest()},
            "rationale": {
                "name": "rationale_annotations.jsonl",
                "sha256": hashlib.sha256(rationale_file.read_bytes()).hexdigest(),
                "min_coverage": 0.9,
            },
        }
        saved = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))["manifest"]
        assert saved["final_stage"] == expected
        report = json.loads((folder / "round2/final/final_stage.json").read_text(encoding="utf-8"))
        assert report["teacher_rows"] == expected["teacher_rows"]
        assert report["rationale"] == expected["rationale"]
        final = folder / "round2/final" / REJECTION_SFT_FILE
        assert report["sha256"] == hashlib.sha256(final.read_bytes()).hexdigest()
        assert report["rows"] == len(read_jsonl(final)) and report["without_comment"] == 0

    def test_teacher_rows_alone_skip_the_comments(self, tmp_path):
        _, items, rft_rows = round_two_rows(tmp_path / "base")
        teacher, _, _ = final_files(tmp_path, items, rft_rows)
        settings = with_final_stage(tmp_path, teacher, None)
        code, runner, _ = run(settings)
        folder = settings.experiment.results_dir
        assert code == 0 and not (folder / "round2" / "final").exists()
        assert settings.manifest()["final_stage"].keys() == {"teacher_rows"}
        assert len(read_jsonl(folder / "round2/datasets" / REJECTION_SFT_FILE)) == len(rft_rows) + 3 + 3
        last = runner.commands(f"{HF_MODULE} train")[-1]
        assert last[last.index("--dataset-path") + 1] == str(folder / "round2/datasets" / REJECTION_SFT_FILE)

    def test_a_teacher_file_for_other_items_stops_before_any_gpu_stage(self, tmp_path):
        _, items, rft_rows = round_two_rows(tmp_path / "base")
        foreign = make_items()
        path = write_records(tmp_path / "foreign.jsonl", [teacher_record(item) for item in foreign])
        runner = RecipeRunner()
        settings = with_final_stage(tmp_path, path, None)
        with pytest.raises(exp.ExperimentError, match="not one of this run's train items"):
            make_recipe(settings, runner)[0].run_recipe()
        assert runner.commands(HF_MODULE) == [] and runner.commands("sample_vllm.py") == []
        assert not (settings.experiment.results_dir / "round1").exists()

    def test_a_rationale_file_for_other_items_is_refused_up_front_by_the_command(self, tmp_path, capsys):
        _, items, rft_rows = round_two_rows(tmp_path / "base")
        teacher, _, _ = final_files(tmp_path, items, rft_rows)
        foreign = make_items()
        row = {"prompt": teacher_record(foreign[0])["prompt"]}
        bad = write_records(tmp_path / "bad.jsonl", [annotation(row, foreign[0])])
        runner = RecipeRunner()
        replay = write_replay(tmp_path / "replay.jsonl", 3)
        argv = arguments(tmp_path, replay, "--name", "stage", "--teacher-rows", str(teacher), "--rationale", str(bad))
        assert rft.main(argv, runner=runner) == 2
        assert "not one of this run's train items" in capsys.readouterr().err
        assert runner.commands(HF_MODULE) == [] and runner.commands("sample_vllm.py") == []

    def test_a_rationale_file_for_other_answers_fails_the_round_before_it_trains(self, tmp_path):
        _, items, rft_rows = round_two_rows(tmp_path / "base")
        teacher, rationale_file, _ = final_files(tmp_path, items, rft_rows, comment_rft=False)
        code, runner, messages = run(with_final_stage(tmp_path, teacher, rationale_file))
        assert code == 1
        assert any(
            "answers of this round" in message and "--rationale-min-coverage" in message for message in messages
        )
        assert [argv[argv.index("--output-name") + 1] for argv in runner.commands(f"{HF_MODULE} train")] == [
            "stage-r1"
        ]
        lowered = with_final_stage(
            tmp_path, teacher, rationale_file, "--name", "lowered", "--rationale-min-coverage", "0.01"
        )
        assert run(lowered)[0] == 0

    @pytest.mark.parametrize("flag", ["--teacher-rows", "--rationale"])
    def test_a_missing_or_non_jsonl_file_stops_before_any_command(self, tmp_path, flag):
        replay = write_replay(tmp_path / "replay.jsonl", 3)
        (tmp_path / "rows.txt").write_text("x", encoding="utf-8")
        for name in ("absent.jsonl", "rows.txt"):
            runner = RecipeRunner()
            assert rft.main(arguments(tmp_path, replay, flag, str(tmp_path / name)), runner=runner) == 2
            assert runner.calls == [] and not (tmp_path / "results").exists()

    def test_resuming_with_other_files_or_without_them_is_refused(self, tmp_path):
        _, items, rft_rows = round_two_rows(tmp_path / "base")
        teacher, rationale_file, records = final_files(tmp_path, items, rft_rows)
        settings = with_final_stage(tmp_path, teacher, rationale_file)
        assert run(settings)[0] == 0
        assert run(settings)[1].calls == []
        for changed in (
            parse(tmp_path, "--name", "stage"),
            with_final_stage(tmp_path, teacher, None),
        ):
            with pytest.raises(exp.ExperimentError, match="final_stage"):
                make_recipe(changed, RecipeRunner())[0].run_recipe()
        write_records(teacher, records[:2])
        with pytest.raises(exp.ExperimentError, match="final_stage"):
            make_recipe(with_final_stage(tmp_path, teacher, rationale_file), RecipeRunner())[0].run_recipe()

    def test_the_estimate_counts_the_teacher_rows_of_the_last_round_only(self, tmp_path):
        _, items, rft_rows = round_two_rows(tmp_path / "base")
        teacher, _, _ = final_files(tmp_path, items, rft_rows)
        plain, _ = make_recipe(parse(tmp_path), RecipeRunner())
        staged, _ = make_recipe(with_final_stage(tmp_path, teacher, None), RecipeRunner())
        assert staged._train_rows(1, None) == plain._train_rows(1, None)
        assert staged._train_rows(2, None) == plain._train_rows(2, None) + 3


class TestExportRelease:
    def test_the_exported_files_reproduce_the_annotated_dataset_through_the_loaders(self, tmp_path):
        items = make_items()
        rows, replay = rows_with_replay(items)
        teacher_rows = [{"prompt": teacher_record(items[2], 5)["prompt"]}]
        inputs = tmp_path / "in"
        write_jsonl(inputs / "items.jsonl", items)
        write_jsonl(inputs / "teacher_rows_all.jsonl", teacher_rows)
        write_jsonl(inputs / "dataset.jsonl", [*rows, *teacher_rows])
        comments = {0: COMMENT, 2: COMMENT, 4: "# Docs: a\n# Docs: b"}
        (inputs / "annotations.json").write_text(
            json.dumps({str(number): comment for number, comment in comments.items()}), encoding="utf-8"
        )
        write_jsonl(inputs / "training.jsonl", rationale.apply_comments([*rows, *teacher_rows], comments))
        write_jsonl(inputs / "replay.jsonl", replay)
        out = tmp_path / "release"
        distill_cli.main(
            [
                "export-release", "--items", str(inputs / "items.jsonl"),
                "--teacher-rows", str(inputs / "teacher_rows_all.jsonl"),
                "--dataset", str(inputs / "dataset.jsonl"), "--annotations", str(inputs / "annotations.json"),
                "--training-file", str(inputs / "training.jsonl"), "--replay", str(inputs / "replay.jsonl"),
                "--out-dir", str(out),
            ]
        )  # fmt: skip
        (record,) = read_jsonl(out / final_rows.TEACHER_ROWS_FILE)
        assert (record["id"], record["teacher"]) == ("item-2", "mistral-large-4-0")
        loaded = final_rows.load_annotations(out / final_rows.RATIONALE_FILE, items)
        annotated, _ = final_rows.annotate_rows([*rows, *teacher_rows], replay, loaded, 0.5)
        assert annotated == read_jsonl(out / "rft_sft.jsonl")
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["files"]["rft_sft.jsonl"]["rows"] == 5 and manifest["teachers"] == {"mistral-large-4-0": 1}
        for name, entry in manifest["files"].items():
            assert entry["sha256"] == hashlib.sha256((out / name).read_bytes()).hexdigest()
        assert manifest["sources"]["annotations"] == str(inputs / "annotations.json")
