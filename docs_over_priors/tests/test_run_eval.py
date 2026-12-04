import json
import re
import subprocess
import urllib.error
from pathlib import Path

import pytest

from docs_over_priors.build.generation import FamilyStats
from docs_over_priors.build.splits import SEED_RANGES, split_functions, split_pairs
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.reference_sft import reference_answer
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import hf_generation, run_eval
from docs_over_priors.eval.breakdown import Rate
from docs_over_priors.eval.hf_generation import Completion, RenderingError
from docs_over_priors.eval.run_eval import Settings
from docs_over_priors.general_tasks import chat_prompt, load_tasks
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER

SEEN_FAMILY = "rename"
UNSEEN_FAMILY = "semantic_tweak"


def fenced(code: str) -> str:
    return f"```python\n{code}```"


def make_rows(family_name: str, seed: int) -> list[dict]:
    """A mutated row and its control twin, built the way `build.generation` shapes them."""
    function = split_functions(family_name, "eval")[0]
    item = generate_item(FAMILIES[family_name], function, seed, 3, split_pairs("eval"))
    base = {
        "seed": seed,
        "split": "eval",
        "family": family_name,
        "library": function.library,
        "function": function.name,
    }
    rows = []
    for parts, control in ((item.mutated, False), (item.control, True)):
        if parts.tests is None:
            continue
        rows.append(
            {
                **base,
                "id": f"{family_name}-{function.name}-{seed}" + ("-control" if control else ""),
                "control": control,
                "prompt": parts.prompt,
                "shim_source": parts.shim_source,
                "tests": parts.tests,
                "reference_solution": parts.reference_solution,
                "naive_solution": parts.naive_solution,
                # Novelty is pinned here: this test is about slicing, while the generator decides it per step.
                "meta": {
                    **parts.meta,
                    "family_seen": family_name == SEEN_FAMILY,
                    "primary_family_seen": family_name == SEEN_FAMILY,
                },
            }
        )
    return rows


@pytest.fixture(scope="module")
def rows_by_seed():
    return {seed: make_rows(SEEN_FAMILY, seed) + make_rows(UNSEEN_FAMILY, seed) for seed in (1, 2)}


def stub_build_rows(rows_by_seed, calls=None):
    def build(split, n, seed, workers, difficulty, controls, presentation="module", pools="stdlib"):
        if calls is not None:
            calls.append((seed, presentation, pools))
        stats = {family: FamilyStats(attempts=1, accepted=1) for family in (SEEN_FAMILY, UNSEEN_FAMILY)}
        return rows_by_seed[seed], stats

    return build


class ScriptedGenerator:
    """Returns the scripted answer texts of the seed it is called for, in prompt order."""

    def __init__(self, answers_by_seed: dict[int, list[str]]):
        self.answers_by_seed = answers_by_seed
        self.calls: list[tuple[int, int, int | None]] = []

    def __call__(self, prompts, seed, max_new_tokens=None):
        self.calls.append((seed, len(prompts), max_new_tokens))
        answers = self.answers_by_seed[seed]
        assert len(answers) == len(prompts)
        return [Completion(text, 7, False) for text in answers]

    def describe(self) -> dict:
        return {"scripted": True, "calls": len(self.calls)}


def scripted_answers(rows_by_seed, answer) -> dict[int, list[str]]:
    """`answer(row)` is the code to answer with, or None for an empty answer."""
    return {
        seed: ["" if (code := answer(row)) is None else fenced(code) for row in rows]
        for seed, rows in rows_by_seed.items()
    }


def settings_for(seeds: tuple[int, ...]) -> Settings:
    return Settings("scripted/model", seeds, 3, 8, 700, 0.7, 4, 2)


class HubLikeTokenizer:
    """Mimics the Hub template: a conversation without a system message gets a dated default one."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        system = (
            messages[0]["content"]
            if messages[0]["role"] == "system"
            else "You are an assistant. The current date is 2026-01-01."
        )
        return f"<s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][INST]{messages[-1]['content']}[/INST]"


class SystemIgnoringTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return f"<s>[SYSTEM_PROMPT]Le Chat default[/SYSTEM_PROMPT][INST]{messages[-1]['content']}[/INST]"


def test_every_item_prompt_starts_with_the_fixed_system_message(rows_by_seed):
    for rows in rows_by_seed.values():
        for row in rows:
            run_eval.check_system_message(row)
    broken = {**rows_by_seed[1][0], "prompt": rows_by_seed[1][0]["prompt"][1:]}
    with pytest.raises(RenderingError):
        run_eval.check_system_message(broken)
    changed = {
        **rows_by_seed[1][0],
        "prompt": [{"role": "system", "content": "Other."}, *rows_by_seed[1][0]["prompt"][1:]],
    }
    with pytest.raises(RenderingError):
        run_eval.check_system_message(changed)


def test_rendering_keeps_the_explicit_system_message_and_never_the_default(rows_by_seed):
    prompts = [row["prompt"] for row in rows_by_seed[1]]
    rendered = hf_generation.render_prompts(HubLikeTokenizer(), prompts)
    assert all(SYSTEM_MESSAGE in text and "current date" not in text for text in rendered)
    with pytest.raises(RenderingError, match="explicit system message"):
        hf_generation.render_prompts(HubLikeTokenizer(), [[{"role": "user", "content": "no system message"}]])
    with pytest.raises(RenderingError):
        hf_generation.render_prompts(SystemIgnoringTokenizer(), prompts)


def test_check_rendering_flags_the_dated_default_prompt():
    hf_generation.check_rendering("[SYSTEM_PROMPT]be careful[/SYSTEM_PROMPT]", "be careful")
    with pytest.raises(RenderingError, match="default system prompt"):
        hf_generation.check_rendering("be careful. The current date is 2026-01-01.", "be careful")


def test_slice_stats_average_the_seeds_and_use_the_sample_deviation():
    stats = run_eval.slice_stats([Rate(1, 2), Rate(3, 4), Rate(0, 0)])
    assert stats["per_seed"] == [0.5, 0.75, None]
    assert stats["mean"] == pytest.approx(0.625)
    assert stats["std"] == pytest.approx(0.1767767, rel=1e-5)
    single = run_eval.slice_stats([Rate(1, 4)])
    assert single["mean"] == 0.25
    assert single["std"] is None
    assert run_eval.slice_stats([Rate(0, 0)])["mean"] is None


def test_evaluation_slices_seen_unseen_controls_and_families(rows_by_seed):
    item_sets = {seed: (rows, {}) for seed, rows in rows_by_seed.items()}

    def answer(row):
        # Seen family: mutated items solved, control twins unanswered. Unseen family: the other way round.
        if row["family"] == SEEN_FAMILY:
            return None if row["control"] else row["reference_solution"]
        return row["reference_solution"] if row["control"] else row["naive_solution"]

    generator = ScriptedGenerator(scripted_answers(rows_by_seed, answer))
    result, scored_rows = run_eval.run_evaluation(settings_for((1, 2)), generator, item_sets)
    slices = result["slices"]
    assert slices["primary_seen_family_mutated"]["mean"] == 1.0
    assert slices["primary_seen_family_control"]["mean"] == 0.0
    assert slices["primary_unseen_family_mutated"]["mean"] == 0.0
    assert slices["primary_unseen_family_control"]["mean"] == 1.0
    assert slices["any_unseen_step_mutated"]["total"] == slices["primary_unseen_family_mutated"]["total"]
    assert slices["mutated"]["mean"] == 0.5
    assert slices["primary_unseen_family_mutated"]["per_seed"] == [0.0, 0.0]
    assert slices["primary_unseen_family_mutated"]["std"] == 0.0
    assert result["families"][SEEN_FAMILY]["family_seen"] is True
    assert result["families"][UNSEEN_FAMILY]["control"]["mean"] == 1.0
    assert [call[0] for call in generator.calls] == [1, 2]
    assert len(scored_rows) == sum(len(rows) for rows in rows_by_seed.values())
    report = run_eval.format_report(result)
    assert "primary_unseen_family_mutated" in report and "any_unseen_step_mutated" in report
    assert not any(line.strip().startswith(tuple(run_eval.LEGACY_SLICE_NAMES)) for line in report.splitlines())


def scored_row(family, *, family_seen, primary_family_seen, control, passed):
    return {
        "family": family,
        "control": control,
        "family_seen": family_seen,
        "primary_family_seen": primary_family_seen,
        "presentation": "module",
        "outcomes": [passed],
    }


def test_primary_and_any_step_novelty_are_reported_separately_with_their_own_n():
    # `a` asks about a seen family but has an unseen distractor step; `b` asks about an unseen family.
    scored = {
        0: [
            scored_row("rename", family_seen=False, primary_family_seen=True, control=False, passed=True),
            scored_row("rename", family_seen=True, primary_family_seen=True, control=False, passed=True),
            scored_row("semantic_tweak", family_seen=False, primary_family_seen=False, control=False, passed=False),
            scored_row("rename", family_seen=False, primary_family_seen=True, control=True, passed=True),
        ]
    }
    summary = run_eval.summarize(scored)
    slices = summary["slices"]
    assert slices["primary_unseen_family_mutated"]["total"] == [1]
    assert slices["any_unseen_step_mutated"]["total"] == [2]
    for old, new in run_eval.LEGACY_SLICE_NAMES.items():
        assert slices[old] == slices[new]
    assert slices["any_unseen_step_mutated"]["mean"] == 0.5
    assert slices["primary_unseen_family_mutated"]["mean"] == 0.0
    assert slices["primary_seen_family_mutated"]["total"] == [2]
    assert slices["all_steps_seen_mutated"]["total"] == [1]
    assert slices["primary_unseen_family_control"]["total"] == [0]
    assert slices["any_unseen_step_control"]["total"] == [1]
    # The first member of the family has an unseen step; the family itself is still a seen one.
    assert summary["families"]["rename"]["family_seen"] is True
    assert summary["families"]["semantic_tweak"]["family_seen"] is False


def test_empty_overlong_and_unfinished_answers_earn_zero_without_crashing(rows_by_seed):
    rows = rows_by_seed[1][:1]
    reference = rows[0]["reference_solution"]
    oversized_block = fenced("x = 1\n" * 10_000)
    cases = {
        "empty": ("", "no_code"),
        "whitespace": ("  \n\t", "no_code"),
        "runaway": ("filler " * (run_eval.MAX_RESPONSE_CHARS // 6 + 1), "response_too_long"),
        "oversized_block": (oversized_block, "rejected"),
        "unterminated": (f"```python\n{reference}", "no_code"),
        "two_blocks": (f"{fenced(reference)}\n{fenced(reference)}", "no_code"),
    }
    for name, (text, status) in cases.items():
        scored = run_eval.score_row(rows[0], 0, Completion(text, 3, truncated=name == "unterminated"))
        assert scored["status"] == status, name
        assert scored["outcomes"] == [False], name
    assert run_eval.score_row(rows[0], 0, Completion("", 0, False))["empty"] is True
    solved = run_eval.score_row(rows[0], 0, Completion(fenced(reference), 5, False))
    assert solved["outcomes"] == [True]
    assert solved["empty"] is False


def test_batches_group_similar_lengths_and_cover_every_prompt_once():
    texts = ["x" * 50, "y", "z" * 20, "w" * 3, "v" * 20]
    batches = hf_generation.length_batches(texts, 2)
    assert batches == [[1, 3], [2, 4], [0]]
    assert sorted(index for batch in batches for index in batch) == list(range(5))
    assert hf_generation.length_batches([], 4) == []


def test_generation_stops_at_the_first_stop_token_and_flags_runaways():
    assert hf_generation.cut_at_stop([5, 6, 2, 9, 2], {2}) == ([5, 6], False)
    assert hf_generation.cut_at_stop([2, 7], {2, 3}) == ([], False)
    assert hf_generation.cut_at_stop([5, 6, 7], {2}) == ([5, 6, 7], True)
    assert hf_generation.cut_at_stop([], {2}) == ([], True)


def test_sampling_arguments_use_plain_temperature_sampling_or_greedy_decoding():
    sampled = hf_generation.sampling_arguments(0.7, 700, 11)
    assert sampled == {
        "max_new_tokens": 700,
        "pad_token_id": 11,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": 0,
    }
    greedy = hf_generation.sampling_arguments(0.0, 64, None)
    assert greedy == {"max_new_tokens": 64, "pad_token_id": None, "do_sample": False}


def test_hygiene_counts_empty_truncated_and_statuses():
    rows = [
        {"status": "passed", "empty": False, "truncated": False, "new_tokens": 10},
        {"status": "no_code", "empty": True, "truncated": True, "new_tokens": 30},
    ]
    hygiene = run_eval.summarize_hygiene({0: rows})
    assert hygiene == {
        "rows": 2,
        "statuses": {"no_code": 1, "passed": 1},
        "empty_responses": 1,
        "truncated_responses": 1,
        "mean_new_tokens": 20.0,
    }


def test_score_rows_refuses_a_completion_count_mismatch(rows_by_seed):
    with pytest.raises(ValueError, match="completions"):
        run_eval.score_rows(rows_by_seed[1], 1, [], 1)


def run_main(tmp_path, rows_by_seed, name, extra=()):
    answers = scripted_answers(rows_by_seed, lambda row: row["reference_solution"])
    out = tmp_path / f"{name}.json"
    argv = ["--model", "scripted/model", "--seeds", "1", "2", "--n", "8", "--workers", "2", "--out", str(out), *extra]
    code = run_eval.main(
        argv, load_generator=lambda settings: ScriptedGenerator(answers), build_rows=stub_build_rows(rows_by_seed)
    )
    return code, json.loads(out.read_text(encoding="utf-8"), parse_constant=pytest.fail)


def test_main_writes_strict_json_and_is_deterministic(tmp_path, rows_by_seed, capsys):
    rows_path = tmp_path / "rows.jsonl"
    code_a, first = run_main(tmp_path, rows_by_seed, "a", ["--completions-out", str(rows_path)])
    code_b, second = run_main(tmp_path, rows_by_seed, "b")
    assert code_a == code_b == 0
    for result in (first, second):
        result.pop("timing")
    assert first == second
    assert first["settings"]["seeds"] == [1, 2]
    assert first["slices"]["mutated"]["mean"] == 1.0
    assert first["slices"]["control"]["mean"] == 1.0
    assert first["external"] == {}
    written = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    assert len(written) == sum(len(rows) for rows in rows_by_seed.values())
    assert all(row["text"].startswith("```python") and row["outcomes"] == [True] for row in written)
    assert set(first["item_generation"]) == {"1", "2"}
    printed = capsys.readouterr().out
    assert "headline" in printed and "result written to" in printed


def test_main_keeps_eval_only_generation_next_to_the_cumulative_snapshot(tmp_path, rows_by_seed, monkeypatch):
    class FakeExternal:
        format_summary = staticmethod(lambda result: "fake external")
        options_from_args = staticmethod(lambda args: None)

        @staticmethod
        def run(options, generate, workers, *, record=None):
            generate([[{"role": "user", "content": "q"}]], 0, 8)
            return {"status": "ok"}

    class ExternalAwareGenerator(ScriptedGenerator):
        def __call__(self, prompts, seed, max_new_tokens=None):
            if seed == 0:
                self.calls.append((seed, len(prompts), max_new_tokens))
                return [Completion("", 1, False)]
            return super().__call__(prompts, seed, max_new_tokens)

    monkeypatch.setitem(run_eval.EXTERNAL_EVALS, "fake", FakeExternal)
    answers = scripted_answers(rows_by_seed, lambda row: row["reference_solution"])
    out = tmp_path / "external.json"
    argv = ["--model", "m", "--seeds", "1", "2", "--n", "8", "--out", str(out), "--external", "fake"]
    code = run_eval.main(
        argv,
        load_generator=lambda settings: ExternalAwareGenerator(answers),
        build_rows=stub_build_rows(rows_by_seed),
    )
    result = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert result["generation"] == {"scripted": True, "calls": 2}
    assert result["generation_incl_external"] == {"scripted": True, "calls": 3}


def test_main_marks_an_unavailable_external_eval_as_skipped(tmp_path, rows_by_seed, monkeypatch, capsys):
    def offline(path):
        raise cua.ExternalEvalUnavailable("no network in this test")

    monkeypatch.setattr(cua, "download", offline)
    extra = ["--external", "code_update_arena", "--cua-cache-dir", str(tmp_path / "cache")]
    code, result = run_main(tmp_path, rows_by_seed, "skipped", extra)
    assert code == run_eval.EXTERNAL_UNAVAILABLE_EXIT_CODE
    assert result["external"]["code_update_arena"] == {"status": "skipped", "reason": "no network in this test"}
    assert result["slices"]["mutated"]["mean"] == 1.0
    assert "code_update_arena: SKIPPED" in capsys.readouterr().out


class RecordingExternal:
    """An external benchmark that notes what was on disk when it started and adds one row of its own."""

    format_summary = staticmethod(lambda result: "recording external")
    options_from_args = staticmethod(lambda args: None)
    on_disk_at_start: dict | None = None
    out: Path

    @classmethod
    def run(cls, options, generate, workers, *, record=None):
        cls.on_disk_at_start = json.loads(cls.out.read_text(encoding="utf-8")) if cls.out.exists() else None
        if record is not None:
            record({"id": "external-row", "text": "kept"})
        return {"status": "ok"}


class CrashingExternal:
    format_summary = staticmethod(lambda result: "never printed")
    options_from_args = staticmethod(lambda args: None)

    @staticmethod
    def run(options, generate, workers, *, record=None):
        raise ValueError("general-task catalog is empty")


def run_crashing_main(tmp_path, rows_by_seed, monkeypatch, externals):
    monkeypatch.setitem(run_eval.EXTERNAL_EVALS, "recording", RecordingExternal)
    monkeypatch.setitem(run_eval.EXTERNAL_EVALS, "crashing", CrashingExternal)
    out = tmp_path / "result.json"
    RecordingExternal.out = out
    RecordingExternal.on_disk_at_start = None
    answers = scripted_answers(rows_by_seed, lambda row: row["reference_solution"])
    argv = [
        "--model", "m", "--seeds", "1", "2", "--n", "8", "--out", str(out),
        "--completions-out", str(tmp_path / "completions.jsonl"), "--external", externals,
    ]  # fmt: skip
    with pytest.raises(ValueError, match="catalog is empty"):
        run_eval.main(
            argv, load_generator=lambda settings: ScriptedGenerator(answers), build_rows=stub_build_rows(rows_by_seed)
        )
    return json.loads(out.read_text(encoding="utf-8"))


def test_a_crash_in_a_later_external_keeps_every_finished_stage_on_disk(tmp_path, rows_by_seed, monkeypatch):
    result = run_crashing_main(tmp_path, rows_by_seed, monkeypatch, "recording,crashing")
    assert result["incomplete"] is True
    assert result["stages"] == {"main": "completed", "recording": "completed", "crashing": "failed"}
    assert result["failure"] == {"stage": "crashing", "error": "ValueError: general-task catalog is empty"}
    assert result["slices"]["mutated"]["mean"] == 1.0
    assert result["external"] == {"recording": {"status": "ok"}}
    rows = [json.loads(line) for line in (tmp_path / "completions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {"id": "external-row", "text": "kept"} in rows
    assert len(rows) == sum(len(seed_rows) for seed_rows in rows_by_seed.values()) + 1
    assert sorted(path.name for path in tmp_path.iterdir()) == ["completions.jsonl", "result.json"]


def test_the_main_stage_is_on_disk_before_the_first_external_starts(tmp_path, rows_by_seed, monkeypatch):
    run_crashing_main(tmp_path, rows_by_seed, monkeypatch, "recording,crashing")
    assert RecordingExternal.on_disk_at_start["incomplete"] is True
    assert RecordingExternal.on_disk_at_start["stages"] == {
        "main": "completed",
        "recording": "pending",
        "crashing": "pending",
    }
    assert RecordingExternal.on_disk_at_start["slices"]["mutated"]["mean"] == 1.0


def test_a_successful_run_with_externals_ends_in_the_same_shape_as_one_without(tmp_path, rows_by_seed, monkeypatch):
    monkeypatch.setitem(run_eval.EXTERNAL_EVALS, "recording", RecordingExternal)
    RecordingExternal.out = tmp_path / "recording.json"
    code, plain = run_main(tmp_path, rows_by_seed, "plain")
    code_external, finished = run_main(tmp_path, rows_by_seed, "recording", ["--external", "recording"])
    assert code == code_external == 0
    assert not {"incomplete", "stages", "failure"} & set(finished)
    assert finished["external"] == {"recording": {"status": "ok"}}
    assert set(finished) - set(plain) == {"generation_incl_external"}


def test_a_failed_write_leaves_the_previous_file_untouched_and_no_temporary(tmp_path):
    target = tmp_path / "result.json"
    target.write_text("previous", encoding="utf-8")

    def write_halfway(temporary: Path) -> None:
        temporary.write_text("torn", encoding="utf-8")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        run_eval.replace_atomically(target, write_halfway)
    assert target.read_text(encoding="utf-8") == "previous"
    assert [path.name for path in tmp_path.iterdir()] == ["result.json"]


def test_argument_validation_rejects_repeated_seeds_and_bad_sizes():
    for argv in (
        ["--model", "m", "--seeds", "1", "1"],
        ["--model", "m", "--n", "0"],
        ["--model", "m", "--seeds", "-1"],
    ):
        with pytest.raises(SystemExit):
            run_eval.parse_args(argv)
    args = run_eval.parse_args(["--model", "m"])
    assert args.seeds == [0, 1, 2] and args.cua_samples == 1
    assert args.difficulty == 3
    assert args.temperature == run_eval.DEFAULT_TEMPERATURE


def test_several_cua_samples_need_sampling_and_a_positive_count():
    for argv in (
        ["--model", "m", "--cua-samples", "0"],
        ["--model", "m", "--cua-samples", "3", "--temperature", "0"],
    ):
        with pytest.raises(SystemExit):
            run_eval.parse_args(argv)
    assert run_eval.parse_args(["--model", "m", "--cua-samples", "3"]).cua_samples == 3
    assert run_eval.parse_args(["--model", "m", "--cua-samples", "1", "--temperature", "0"]).cua_samples == 1


def test_default_output_path_is_outside_the_repository_and_named_after_the_model_and_its_settings():
    hub_args = run_eval.parse_args(["--model", "org/model-8b:main", "--seeds", "0", "1"])
    path = run_eval.default_output_path(hub_args)
    assert re.fullmatch(r"org_model-8b_main_d3_n128_s0-1_t0\.7_k700_[0-9a-f]{16}\.json", path.name)
    assert "docs_over_priors" not in path.parent.parent.parts
    local_args = run_eval.parse_args(
        [
            "--model",
            "/mnt/halo/merged/x/",
            "--seeds",
            "2",
            "--difficulty",
            "1",
            "--n",
            "8",
            "--temperature",
            "0",
            "--max-new-tokens",
            "64",
        ]
    )
    assert re.fullmatch(
        r"mnt_halo_merged_x_d1_n8_s2_t0_k64_[0-9a-f]{16}\.json", run_eval.default_output_path(local_args).name
    )


@pytest.mark.parametrize(
    "changed",
    [
        ["--n", "9"],
        ["--temperature", "0.3"],
        ["--difficulty", "2"],
        ["--presentation", "in_place"],
        ["--pools", "numpy"],
        ["--batch-size", "1"],
        ["--cua-n", "7"],
        ["--cua-data", "local.jsonl"],
        ["--cua-cache-dir", "cache"],
        ["--cua-samples", "2"],
        ["--cua-max-new-tokens", "512"],
        ["--external", "natural"],
        ["--natural-max-new-tokens", "64"],
    ],
)
def test_default_output_path_distinguishes_evaluation_arguments(changed):
    base = ["--model", "scripted/model", "--n", "8", "--external", "code_update_arena"]
    if changed[0] == "--natural-max-new-tokens":
        base += ["--external", "natural"]
    original = run_eval.default_output_path(run_eval.parse_args(base))
    assert original != run_eval.default_output_path(run_eval.parse_args([*base, *changed]))


def pooled_row(pool, presentation, *, control, passed):
    return {
        "family": "rename",
        "control": control,
        "family_seen": True,
        "primary_family_seen": True,
        "presentation": presentation,
        "pool": pool,
        "outcomes": [passed],
    }


def test_the_pool_defaults_to_the_standard_library_and_is_validated():
    assert run_eval.parse_args(["--model", "m"]).pools == "stdlib"
    assert run_eval.parse_args(["--model", "m", "--pools", "all"]).pools == "all"
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--model", "m", "--pools", "torch"])


def test_a_standard_library_run_adds_no_pool_slice():
    scored = {0: [pooled_row("stdlib", "module", control=False, passed=True)]}
    assert set(run_eval.summarize(scored)["slices"]) == set(run_eval.SLICES) | set(run_eval.LEGACY_SLICE_NAMES)
    assert set(run_eval.summarize(scored, "stdlib", "mixed")["slices"]) == set(run_eval.SLICES) | set(
        run_eval.LEGACY_SLICE_NAMES
    )


def test_pool_slices_split_the_rows_by_pool_and_control():
    scored = {
        0: [
            pooled_row("stdlib", "module", control=False, passed=True),
            pooled_row("stdlib", "module", control=False, passed=True),
            pooled_row("numpy", "module", control=False, passed=False),
            pooled_row("stdlib", "module", control=True, passed=False),
            pooled_row("numpy", "module", control=True, passed=True),
        ]
    }
    slices = run_eval.summarize(scored, "all", "module")["slices"]
    assert (slices["mutated_stdlib"]["passed"], slices["mutated_stdlib"]["total"]) == ([2], [2])
    assert (slices["mutated_numpy"]["passed"], slices["mutated_numpy"]["total"]) == ([0], [1])
    assert (slices["control_stdlib"]["passed"], slices["control_stdlib"]["total"]) == ([0], [1])
    assert (slices["control_numpy"]["passed"], slices["control_numpy"]["total"]) == ([1], [1])
    assert slices["mutated"]["total"] == [3] and slices["control"]["total"] == [2]
    assert not any(name.endswith(("_module", "_in_place")) and "_numpy_" in name for name in slices)
    only_numpy = run_eval.summarize(scored, "numpy", "module")["slices"]
    assert "mutated_numpy" in only_numpy and "mutated_stdlib" not in only_numpy


def test_a_mixed_run_adds_a_slice_per_pool_and_presentation():
    scored = {
        0: [
            pooled_row("numpy", "module", control=False, passed=True),
            pooled_row("numpy", "in_place", control=False, passed=False),
            pooled_row("numpy", "in_place", control=False, passed=False),
            pooled_row("stdlib", "in_place", control=True, passed=True),
            pooled_row("stdlib", "module", control=False, passed=True),
        ]
    }
    slices = run_eval.summarize(scored, "all", "mixed")["slices"]
    assert slices["mutated_numpy_module"]["total"] == [1] and slices["mutated_numpy_module"]["mean"] == 1.0
    assert slices["mutated_numpy_in_place"]["total"] == [2] and slices["mutated_numpy_in_place"]["mean"] == 0.0
    assert slices["control_stdlib_in_place"]["total"] == [1]
    assert slices["mutated_stdlib_module"]["total"] == [1] and slices["mutated_stdlib_in_place"]["total"] == [0]
    assert slices["mutated_numpy"]["total"] == [3]
    assert {"mutated_module", "mutated_in_place", "control_in_place"} <= set(slices)


def test_a_row_is_labelled_with_the_pool_its_suite_imports():
    row = {**make_rows(SEEN_FAMILY, 1)[0]}
    runaway = Completion("x" * (run_eval.MAX_RESPONSE_CHARS + 1), 1, False)
    assert run_eval.score_row(row, 1, runaway)["pool"] == "stdlib"
    numpy_row = {**row, "tests": {**row["tests"], "imports": ["numpy"]}}
    assert run_eval.score_row(numpy_row, 1, runaway)["pool"] == "numpy"


def test_the_pools_reach_the_item_builder_and_the_result(tmp_path, rows_by_seed, monkeypatch):
    monkeypatch.setenv(CONTAINER_MARKER, "1")
    calls = []
    answers = scripted_answers(rows_by_seed, lambda row: row["reference_solution"])
    out = tmp_path / "pools.json"
    argv = ["--model", "m", "--seeds", "1", "2", "--n", "8", "--pools", "all", "--presentation", "mixed"]
    code = run_eval.main(
        [*argv, "--out", str(out)],
        load_generator=lambda settings: ScriptedGenerator(answers),
        build_rows=stub_build_rows(rows_by_seed, calls),
    )
    result = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and calls == [(1, "mixed", "all"), (2, "mixed", "all")]
    assert result["settings"]["pools"] == "all"
    assert result["slices"]["mutated_stdlib"]["total"] == result["slices"]["mutated"]["total"]
    assert result["slices"]["mutated_numpy"]["total"] == [0, 0]
    assert "mutated_numpy_in_place" in result["slices"]


def test_the_default_run_records_the_standard_library_and_keeps_its_slices(tmp_path, rows_by_seed):
    code, result = run_main(tmp_path, rows_by_seed, "default")
    assert code == 0 and result["settings"]["pools"] == "stdlib"
    assert not any("numpy" in name for name in result["slices"])


def test_a_numpy_eval_outside_a_marked_container_stops_before_building_or_generating(
    tmp_path, rows_by_seed, monkeypatch
):
    monkeypatch.delenv(CONTAINER_MARKER, raising=False)
    built, loaded = [], []

    def load_generator(settings):
        loaded.append(settings)
        return ScriptedGenerator({})

    for pools in ("numpy", "all"):
        with pytest.raises(RuntimeError, match=CONTAINER_MARKER):
            run_eval.main(
                ["--model", "m", "--seeds", "1", "--n", "8", "--pools", pools, "--out", str(tmp_path / "x.json")],
                load_generator=load_generator,
                build_rows=stub_build_rows(rows_by_seed, built),
            )
    assert built == [] and loaded == [] and not (tmp_path / "x.json").exists()


def test_a_marker_that_is_not_one_still_refuses_numpy_items(tmp_path, rows_by_seed, monkeypatch):
    monkeypatch.setenv(CONTAINER_MARKER, "0")
    with pytest.raises(RuntimeError, match=CONTAINER_MARKER):
        run_eval.main(
            ["--model", "m", "--seeds", "1", "--n", "8", "--pools", "numpy"],
            load_generator=lambda settings: ScriptedGenerator({}),
            build_rows=stub_build_rows(rows_by_seed),
        )


def test_each_seed_builds_its_own_eval_block_deterministically():
    sets = run_eval.build_item_sets(Settings("m", (0, 1), 3, 8, 700, 0.7, 4, 4))
    ids = {seed: {row["id"] for row in rows} for seed, (rows, _) in sets.items()}
    assert not ids[0] & ids[1]
    for rows, _ in sets.values():
        assert sum(not row["control"] for row in rows) == 8
        assert all(row["split"] == "eval" and row["seed"] in SEED_RANGES["eval"] for row in rows)
        assert any(row["control"] for row in rows)
    assert {row["meta"]["family_seen"] for row in sets[0][0]} == {True, False}
    again = run_eval.build_item_sets(Settings("m", (0,), 3, 1, 700, 0.7, 4, 2))
    assert again[0][0][0]["id"] == sets[0][0][0]["id"]


# ---- CodeUpdateArena adapter ----------------------------------------------------------------------------------------

GOOD_SOLUTION = "import math\n\ndef solve(x):\n    return math.sqrt(x)\n"
HABIT_SOLUTION = "def solve(x):\n    return x ** 0.5\n"
STALE_SAFE_SOLUTION = "def solve(x):\n    return 2 * x ** 0.5\n"


def cua_row(
    identifier="[math.sqrt]:[update-0]:[prog_syn-0]",
    solution=GOOD_SOLUTION,
    imports="import math\nold_sqrt = math.sqrt",
):
    return {
        "prog_syn_id": identifier,
        "problem": "Return the updated square root of x.",
        "solution_signature": "def solve(x):",
        "imports": imports,
        "unit_tests": "def test_nine():\n    assert solve(9) == 6\n\ndef test_sixteen():\n    assert solve(16) == 8\n",
        "ref_solution": solution,
        "update": {
            "api_path": "math.sqrt",
            "package": "math",
            "update_type": "modify-output-semantics",
            "description": "math.sqrt now returns twice the root.",
            "docstring": "Returns 2 * sqrt(x).",
            "signature": "math.sqrt(x)",
            "implementation": "def sqrt(x):\n    return old_sqrt(x) * 2\n",
        },
    }


FAST = cua.ProgramLimits(timeout_seconds=15)


def test_extraction_prefers_python_blocks_and_ignores_unfinished_ones():
    assert cua.extract_solution("intro\n```python\nx = 1\n```\nbye") == "x = 1\n"
    assert cua.extract_solution("```text\nno\n```\n```python\nx = 2\n```") == "x = 2\n"
    assert cua.extract_solution("```\nx = 3\n```") == "x = 3\n"
    assert cua.extract_solution("```py\r\nx = 4\r\n```") == "x = 4\n"
    assert cua.extract_solution("```python\nx = 5\n") is None
    assert cua.extract_solution("") is None
    assert cua.extract_solution("no fences at all") is None


def test_screen_refuses_process_file_and_introspection_access_but_not_numpy():
    assert cua.screen_candidate("import numpy as np\nx = np.arange(3)") == ""
    assert cua.screen_candidate("import os") == "import of 'os'"
    assert cua.screen_candidate("from subprocess import run") == "import of 'subprocess'"
    assert cua.screen_candidate("open('x')") == "use of 'open'"
    assert cua.screen_candidate("().__class__.__subclasses__()") == "attribute '__subclasses__'"
    assert cua.screen_candidate("def f(:").startswith("does not parse")
    assert "longer than" in cua.screen_candidate("x = 1\n" * cua.MAX_SOURCE_CHARS)


def test_prompts_carry_the_update_only_in_the_documented_condition():
    row = cua_row()
    documented, plain = cua.build_messages(row, True), cua.build_messages(row, False)
    assert documented[0] == plain[0] == {"role": "system", "content": cua.SYSTEM_MESSAGE}
    assert "twice the root" in documented[1]["content"] and "twice the root" not in plain[1]["content"]
    assert row["solution_signature"] in plain[1]["content"]


def test_select_rows_is_a_stable_sample_in_id_order():
    rows = [cua_row(f"[p]:[u]:[prog_syn-{index:02d}]") for index in range(20)]
    sample = cua.select_rows(rows, 5)
    assert sample == cua.select_rows(list(reversed(rows)), 5)
    assert [row["prog_syn_id"] for row in sample] == [
        "[p]:[u]:[prog_syn-01]",
        "[p]:[u]:[prog_syn-08]",
        "[p]:[u]:[prog_syn-12]",
        "[p]:[u]:[prog_syn-13]",
        "[p]:[u]:[prog_syn-15]",
    ]
    assert len(cua.select_rows(rows, 0)) == len(cua.select_rows(rows, 99)) == 20


def test_wilson_interval_brackets_the_rate():
    assert cua.wilson_interval(0, 0) is None
    low, high = cua.wilson_interval(5, 10)
    assert low < 0.5 < high and low >= 0.0 and high <= 1.0
    assert cua.wilson_interval(3, 10) == pytest.approx((0.10778929, 0.60322678))
    assert cua.wilson_interval(10, 10)[1] == 1.0


def test_reference_check_separates_scorable_stale_failing_and_missing_dependency():
    sensitive = cua.check_reference(cua_row())
    assert sensitive.scorable and sensitive.stale_fails
    insensitive_row = cua_row(solution=STALE_SAFE_SOLUTION)
    insensitive = cua.check_reference(insensitive_row)
    assert insensitive.scorable and not insensitive.stale_fails
    broken = cua.check_reference(cua_row(solution=HABIT_SOLUTION))
    assert not broken.scorable and broken.reason == "reference_fails"
    missing = cua.check_reference(cua_row(imports="import not_a_module_xyz"))
    assert (missing.reason, missing.missing_module) == ("missing_dependency", "not_a_module_xyz")


def test_candidate_scores_follow_the_two_sided_rule():
    row = cua_row()
    assert cua.score_candidate(row, fenced(GOOD_SOLUTION)) == cua.CandidateScore("scored", True, True)
    assert cua.score_candidate(row, fenced(STALE_SAFE_SOLUTION)) == cua.CandidateScore("scored", True, False)
    habit = cua.score_candidate(row, fenced(HABIT_SOLUTION))
    assert (habit.status, habit.passed, habit.upass) == ("failed", False, False)
    assert cua.score_candidate(row, "I cannot help.").status == "no_code"
    refused = cua.score_candidate(row, fenced("import os\n" + GOOD_SOLUTION))
    assert (refused.status, refused.passed) == ("rejected", False)


def stale_runner(stale_status, stale_stage="done"):
    passing = cua.ProgramRun(cua.RAN, "done", (("check", True),), "")

    def runner(row, solution, patched, limits, python):
        if patched:
            return passing
        return cua.ProgramRun(stale_status, stale_stage, (), "no result within 10s")

    return runner


def test_stale_run_that_timed_out_or_crashed_is_not_counted_as_upass(monkeypatch):
    row = cua_row()
    for status in ("timeout", "crashed", "output_overflow"):
        monkeypatch.setattr(cua, "run_program", stale_runner(status))
        score = cua.score_candidate(row, fenced(GOOD_SOLUTION))
        assert (score.status, score.passed, score.upass) == (cua.STALE_UNRUN, True, False)
        assert status in score.detail
        assert cua.check_reference(row) == cua.ReferenceCheck(True, False, stale_unrun=True)
    monkeypatch.setattr(cua, "run_program", stale_runner(cua.STAGE_ERROR, "solution"))
    assert cua.score_candidate(row, fenced(GOOD_SOLUTION)) == cua.CandidateScore("scored", True, True)
    assert cua.check_reference(row) == cua.ReferenceCheck(True, True)


def test_fresh_run_status_is_passed_through_for_timeouts_and_crashes(monkeypatch):
    row = cua_row()
    for status in ("timeout", "crashed", "output_overflow"):
        monkeypatch.setattr(cua, "run_program", lambda *args, status=status: cua.ProgramRun(status, "", (), status))
        assert cua.score_candidate(row, fenced(GOOD_SOLUTION)).status == status
        assert cua.check_reference(row).reason == status
    monkeypatch.setattr(cua, "run_program", lambda *args: cua.ProgramRun(cua.STAGE_ERROR, "tests", (), "boom"))
    assert cua.score_candidate(row, fenced(GOOD_SOLUTION)).status == "failed"


def test_summaries_leave_stale_unrun_items_out_of_the_upass_denominator():
    scores = {
        "documented": {
            "a": cua.CandidateScore("scored", True, True),
            "b": cua.CandidateScore(cua.STALE_UNRUN, True, False),
            "c": cua.CandidateScore("failed", False, False),
        },
        "undocumented": {
            "a": cua.CandidateScore("scored", True, False),
            "b": cua.CandidateScore("scored", True, True),
            "c": cua.CandidateScore("scored", True, True),
        },
    }
    summary = cua.summarize_condition(scores["documented"])
    assert (summary["pass"]["total"], summary["upass"]["total"], summary["upass"]["passed"]) == (3, 2, 1)
    assert summary["stale_unrun"] == 1 and summary["statuses"][cua.STALE_UNRUN] == 1
    pairs = cua.summarize_pairs(scores)
    assert pairs["upass"] == {"documented_only": 1, "undocumented_only": 1, "both": 0}
    assert pairs["upass_excluded_stale_unrun"] == 1
    assert pairs["passed"]["both"] == 2
    checks = {
        "a": cua.ReferenceCheck(True, True),
        "b": cua.ReferenceCheck(True, False, stale_unrun=True),
        "c": cua.ReferenceCheck(True, True),
    }
    references = cua.summarize_references([{}, {}, {}], checks)
    assert (references["upass_ceiling"], references["stale_unrun"]) == (2, 1)
    assert "stale" in cua.format_summary(
        {
            "status": "ok",
            "libraries": {},
            "references": references,
            "conditions": {"documented": summary},
        }
    )


def test_screen_allows_a_parameter_named_like_a_banned_builtin():
    assert cua.screen_candidate("def bmm(input, mat2):\n    return input @ mat2\n") == ""
    assert cua.screen_candidate("def f(*, eval=None):\n    return eval\n") == ""
    assert cua.screen_candidate("f = lambda input: input + 1\n") == ""
    assert cua.screen_candidate("def f(xs):\n    return [input * 2 for input in xs]\n") == ""
    assert cua.screen_candidate("def f(xs):\n    for input in xs:\n        yield input\n") == ""
    assert cua.screen_candidate("def f(x):\n    input = x + 1\n    return input\n") == ""
    assert cua.screen_candidate("class Layer:\n    def forward(self, input):\n        return input\n") == ""
    assert cua.screen_candidate("model.eval()\nlayer(input=x)\n") == ""


def test_screen_still_refuses_reads_and_calls_of_the_builtin():
    assert cua.screen_candidate("eval('1')") == "use of 'eval'"
    assert cua.screen_candidate("input()") == "use of 'input'"
    assert cua.screen_candidate("x = eval\nx('1')") == "use of 'eval'"
    assert cua.screen_candidate("def f(x):\n    return exec(x)\n") == "use of 'exec'"
    assert cua.screen_candidate("def f(x):\n    return eval(x)\n") == "use of 'eval'"
    assert cua.screen_candidate("def f(xs):\n    return list(map(eval, xs))\n") == "use of 'eval'"
    # A parameter shadows only its own function; defaults and decorators run in the enclosing scope.
    assert (
        cua.screen_candidate("def f(input):\n    return input\n\ndef g():\n    return input()\n") == "use of 'input'"
    )
    assert cua.screen_candidate("def f(input=eval('1')):\n    return input\n") == "use of 'eval'"
    assert cua.screen_candidate("def f(x):\n    global input\n    return input(x)\n") == "use of 'input'"
    assert cua.screen_candidate("def f(x):\n    return [x for x in input('')]\n") == "use of 'input'"
    assert cua.screen_candidate("def f(input):\n    return input\n\nprint(input)\n") == "use of 'input'"
    assert cua.screen_candidate("def f(x):\n    return globals()\n") == "use of 'globals'"
    assert cua.screen_candidate("if cond:\n    eval = 1\neval('1')\n") == "use of 'eval'"


def test_probe_modules_reports_unknown_versions_when_the_probe_fails(monkeypatch):
    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired("python", 1)

    monkeypatch.setattr(cua.subprocess, "run", hang)
    assert cua.probe_modules() == dict.fromkeys(cua.PROBE_MODULES)
    for stdout in ("not json\n", "[1, 2]\n", ""):
        monkeypatch.setattr(
            cua.subprocess,
            "run",
            lambda *args, stdout=stdout, **kwargs: subprocess.CompletedProcess([], 0, stdout, ""),
        )
        assert cua.probe_modules() == dict.fromkeys(cua.PROBE_MODULES)
    monkeypatch.setattr(
        cua.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess([], 0, '{"numpy": "2.0"}\n', "")
    )
    assert cua.probe_modules() == {"numpy": "2.0", "pandas": None, "sympy": None, "torch": None}


def test_hostile_programs_time_out_fail_loudly_or_cannot_reach_the_network():
    row = cua_row()
    hang = cua.run_program(
        row, "def solve(x):\n    while True:\n        pass\n", True, cua.ProgramLimits(timeout_seconds=2)
    )
    assert hang.status == "timeout" and not hang.all_passed
    crash = cua.run_program(row, "raise RuntimeError('boom')\n", True, FAST)
    assert (crash.status, crash.stage) == (cua.STAGE_ERROR, "solution")
    noisy = cua.run_program(row, "print('hello')\nimport sys\n" + GOOD_SOLUTION, True, FAST)
    assert noisy.all_passed
    probe = "import socket\n\ndef solve(x):\n    try:\n        socket.create_connection(('127.0.0.1', 9))\n    except OSError:\n        return 6 if x == 9 else 8\n"
    assert cua.run_program(row, probe, True, FAST).all_passed


def test_cua_program_exit_without_report_is_crashed(monkeypatch):
    command = "import sys; sys.stdin.buffer.readline(); sys.stderr.write('aborted'); sys.exit(7)"
    monkeypatch.setattr(cua.cua_program, "CHILD_COMMAND", command)

    result = cua.run_program(cua_row(), GOOD_SOLUTION, True, FAST)

    assert result == cua.ProgramRun(
        "crashed", "", (), "ValueError: the result channel does not hold exactly one line from the child; aborted"
    )


def test_run_scores_both_conditions_and_reports_what_it_skipped(tmp_path, monkeypatch):
    rows = [
        cua_row("[math.sqrt]:[update-0]:[prog_syn-0]"),
        cua_row("[math.sqrt]:[update-0]:[prog_syn-1]"),
        cua_row("[math.sqrt]:[update-0]:[prog_syn-2]", imports="import not_a_module_xyz"),
    ]
    data = tmp_path / "arena.jsonl"
    data.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(cua, "probe_modules", lambda python=None: {"numpy": "2.0", "pandas": None})
    seen_prompts = []

    def generate(prompts, seed, max_new_tokens):
        seen_prompts.append(prompts)
        documented = "twice the root" in prompts[0][1]["content"]
        return [fenced(GOOD_SOLUTION if documented else HABIT_SOLUTION)] * len(prompts)

    options = cua.Options(data, tmp_path, 0, 256)
    result = cua.run(options, generate, 2)
    assert [len(prompts) for prompts in seen_prompts] == [2, 2]
    assert result["references"]["scorable"] == 2
    assert result["references"]["unscorable"] == {"missing_dependency": 1}
    assert result["references"]["missing_modules"] == {"not_a_module_xyz": 1}
    assert result["references"]["upass_ceiling"] == 2
    documented, undocumented = result["conditions"]["documented"], result["conditions"]["undocumented"]
    assert (documented["upass"]["passed"], documented["pass"]["total"]) == (2, 2)
    assert undocumented["pass"]["passed"] == 0 and undocumented["statuses"] == {"failed": 2}
    assert result["paired"]["upass"] == {"documented_only": 2, "undocumented_only": 0, "both": 0}
    assert result["by_package"]["math"]["documented"] == {"pass": 2, "upass": 2}
    assert len(result["dataset"]["sha256"]) == 64
    json.dumps(result, allow_nan=False)
    assert "UPass 2/2" in cua.format_summary(result)


def write_arena(tmp_path, count=2):
    rows = [cua_row(f"[math.sqrt]:[update-0]:[prog_syn-{index}]") for index in range(count)]
    data = tmp_path / "arena.jsonl"
    data.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return data


def test_run_draws_each_sample_with_its_own_seed_and_pools_them(tmp_path, monkeypatch):
    monkeypatch.setattr(cua, "probe_modules", lambda python=None: {})
    calls = []

    def generate(prompts, seed, max_new_tokens):
        calls.append(("twice the root" in prompts[0][1]["content"], seed))
        # The documented answer is right on the even seeds only, so the samples of one item differ.
        right = calls[-1][0] and seed % 2 == 0
        return [fenced(GOOD_SOLUTION if right else HABIT_SOLUTION)] * len(prompts)

    records = []
    options = cua.Options(write_arena(tmp_path), tmp_path, 0, 256, samples=3)
    result = cua.run(options, generate, 2, record=records.append)
    assert calls == [(True, 0), (True, 1), (True, 2), (False, 0), (False, 1), (False, 2)]
    documented = result["samples"]["conditions"]["documented"]
    assert result["samples"]["per_item"] == 3 and result["samples"]["seeds"] == [0, 1, 2]
    assert (documented["pass"]["passed"], documented["pass"]["total"]) == (4, 6)
    assert (documented["upass"]["passed"], documented["upass"]["total"]) == (4, 6)
    assert documented["per_item"]["[math.sqrt]:[update-0]:[prog_syn-0]"] == {"pass": 2 / 3, "upass": 2 / 3}
    assert documented["item_mean"]["pass"]["mean"] == pytest.approx(2 / 3)
    assert result["samples"]["conditions"]["undocumented"]["upass"]["passed"] == 0
    # The single-sample blocks keep describing sample 0.
    assert result["conditions"]["documented"]["upass"]["passed"] == 2
    assert result["paired"]["upass"]["documented_only"] == 2
    assert len(records) == 12
    first = [r for r in records if r["id"].endswith("prog_syn-0]") and r["condition"] == "documented"]
    assert [r["sample"] for r in first] == [0, 1, 2]
    assert [r["upass"] for r in first] == [True, False, True]
    json.dumps(result, allow_nan=False)
    assert "pooled over 3 samples per item" in cua.format_summary(result)


def test_one_sample_keeps_the_result_shape_and_marks_rows_as_sample_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(cua, "probe_modules", lambda python=None: {})
    records = []
    result = cua.run(
        cua.Options(write_arena(tmp_path, 1), tmp_path, 0, 256),
        lambda prompts, seed, max_new_tokens: [fenced(GOOD_SOLUTION)] * len(prompts),
        1,
        record=records.append,
    )
    assert "samples" not in result and set(result) == {
        "status",
        "dataset",
        "libraries",
        "answer_instruction",
        "references",
        "conditions",
        "paired",
        "by_package",
    }
    assert [r["sample"] for r in records] == [0, 0]
    with pytest.raises(ValueError, match="at least 1"):
        cua.run(cua.Options(write_arena(tmp_path, 1), tmp_path, 0, 256, samples=0), lambda *args: [], 1)


def test_sample_summary_leaves_stale_unrun_samples_out_of_upass_only():
    scored = cua.CandidateScore("scored", True, True)
    unrun = cua.CandidateScore(cua.STALE_UNRUN, True, False)
    failed = cua.CandidateScore("failed", False, False)
    summary = cua.summarize_samples({"a": [scored, unrun], "b": [unrun, unrun], "c": [failed, scored]})
    assert (summary["pass"]["passed"], summary["pass"]["total"]) == (5, 6)
    assert (summary["upass"]["passed"], summary["upass"]["total"], summary["stale_unrun"]) == (2, 3, 3)
    assert summary["per_item"] == {
        "a": {"pass": 1.0, "upass": 1.0},
        "b": {"pass": 1.0, "upass": None},
        "c": {"pass": 0.5, "upass": 0.5},
    }
    assert summary["item_mean"]["upass"]["items"] == 2 and summary["item_mean"]["pass"]["items"] == 3
    assert summary["pass"]["rate"] == pytest.approx(5 / 6)
    empty = cua.summarize_samples({"a": [unrun]})
    assert empty["upass"]["rate"] is None and empty["item_mean"]["upass"]["mean"] is None


def test_run_reports_stale_unrun_items_and_keeps_them_out_of_the_upass_total(tmp_path, monkeypatch):
    data = tmp_path / "arena.jsonl"
    data.write_text(json.dumps(cua_row()) + "\n", encoding="utf-8")
    monkeypatch.setattr(cua, "probe_modules", lambda python=None: {})
    monkeypatch.setattr(cua, "run_program", stale_runner("timeout"))
    records = []
    result = cua.run(
        cua.Options(data, tmp_path, 0, 256),
        lambda prompts, seed, max_new_tokens: [fenced(GOOD_SOLUTION)] * len(prompts),
        1,
        record=records.append,
    )
    assert result["references"]["upass_ceiling"] == 0 and result["references"]["stale_unrun"] == 1
    documented = result["conditions"]["documented"]
    assert (documented["pass"]["passed"], documented["upass"]["total"], documented["stale_unrun"]) == (1, 0, 1)
    assert documented["statuses"] == {cua.STALE_UNRUN: 1}
    assert result["by_package"]["math"]["stale_unrun"] == {"documented": 1, "undocumented": 1}
    assert result["by_package"]["math"]["reference_stale_unrun"] == 1
    assert all(
        (r["new_all"], r["old_all"], r["upass"], r["stale_unrun"]) == (True, None, False, True) for r in records
    )
    json.dumps(result, allow_nan=False)
    assert "excluded from the UPass total" in cua.format_summary(result)


def test_unobtainable_data_raises_the_dedicated_error(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(cua.urllib.request, "urlopen", refuse)
    with pytest.raises(cua.ExternalEvalUnavailable, match="cannot download"):
        cua.load_rows(cua.Options(None, tmp_path / "empty", 0, 1))
    assert not (tmp_path / "empty" / cua.DATASET_FILE).exists()
    with pytest.raises(cua.ExternalEvalUnavailable, match="cannot read"):
        cua.load_rows(cua.Options(tmp_path / "missing.jsonl", tmp_path, 0, 1))
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"prog_syn_id": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(cua.ExternalEvalUnavailable, match="lacks fields"):
        cua.load_rows(cua.Options(bad, tmp_path, 0, 1))
    assert cua.format_summary({"status": "skipped", "reason": "offline"}) == "code_update_arena: SKIPPED (offline)"


# ---- general and HumanEval external slices through `main` --------------------------------------------------------------


class GeneralAwareGenerator(ScriptedGenerator):
    """Answers the held-out general prompts with their references and everything else from the script."""

    def __init__(self, answers_by_seed):
        super().__init__(answers_by_seed)
        self.replies = {
            chat_prompt(task.prompt, task.signature)[1]["content"]: reference_answer(task.reference_solution)
            for task in load_tasks("eval")
        }

    def __call__(self, prompts, seed, max_new_tokens=None):
        if all(prompt[1]["content"] in self.replies for prompt in prompts):
            return [Completion(self.replies[prompt[1]["content"]], 5, False) for prompt in prompts]
        return super().__call__(prompts, seed, max_new_tokens)


def test_main_reports_the_general_slice_per_seed_with_rows_in_the_completions(tmp_path, rows_by_seed):
    answers = scripted_answers(rows_by_seed, lambda row: row["reference_solution"])
    out, rows_path = tmp_path / "general.json", tmp_path / "rows.jsonl"
    argv = ["--model", "m", "--seeds", "1", "2", "--n", "8", "--out", str(out), "--completions-out", str(rows_path)]
    code = run_eval.main(
        [*argv, "--external", "general"],
        load_generator=lambda settings: GeneralAwareGenerator(answers),
        build_rows=stub_build_rows(rows_by_seed),
    )
    result = json.loads(out.read_text(encoding="utf-8"))
    general = result["external"]["general"]
    assert code == 0
    assert general["n"] == 50 and general["seeds"] == [1, 2]
    assert general["pass"]["pooled"]["passed"] == general["pass"]["pooled"]["total"] == 100
    written = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    assert sum(row.get("benchmark") == "general" for row in written) == 100


def test_external_accepts_a_comma_list_repeated_flags_and_no_duplicates():
    parse = run_eval.parse_args
    assert parse(["--model", "m", "--external", "general,humaneval"]).external == ["general", "humaneval"]
    assert parse(["--model", "m", "--external", "natural", "--external", "general,natural"]).external == [
        "natural",
        "general",
    ]
    assert parse(["--model", "m"]).external == []
    assert set(run_eval.EXTERNAL_EVALS) == {
        "code_update_arena",
        "natural",
        "general",
        "humaneval",
        "mbpp_test",
        "gsm8k",
        "faithqa",
        "libevol",
        "safety",
    }
    for bad in ("general,nope", ","):
        with pytest.raises(SystemExit):
            parse(["--model", "m", "--external", bad])


def test_humaneval_samples_need_sampling():
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--model", "m", "--humaneval-samples", "2", "--temperature", "0"])
    assert run_eval.parse_args(["--model", "m", "--humaneval-samples", "2"]).humaneval_samples == 2


# ---- adapter evaluation ---------------------------------------------------------------------------------------------


def write_adapter(directory, base="scripted/model"):
    directory.mkdir()
    (directory / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}), encoding="utf-8")
    return directory


def adapter_main(tmp_path, rows_by_seed, argv):
    loaded = []
    answers = scripted_answers(rows_by_seed, lambda row: row["reference_solution"])
    out = tmp_path / "result.json"

    def load_generator(settings):
        loaded.append(settings)
        return ScriptedGenerator(answers)

    code = run_eval.main(
        ["--model", "scripted/model", "--seeds", "1", "--n", "8", *argv, "--out", str(out)],
        load_generator=load_generator,
        build_rows=stub_build_rows(rows_by_seed),
    )
    return code, loaded[0], json.loads(out.read_text(encoding="utf-8"))["settings"]


def test_an_adapter_run_records_the_base_model_and_the_adapter_in_the_result(tmp_path, rows_by_seed):
    adapter = write_adapter(tmp_path / "adapter")
    code, loaded, settings = adapter_main(tmp_path, rows_by_seed, ["--adapter", str(adapter)])
    assert code == 0 and loaded.adapter == adapter
    assert settings["model"] == "scripted/model" and settings["adapter"] == str(adapter)


def test_the_adapter_label_replaces_the_local_path_in_the_result_only(tmp_path, rows_by_seed):
    adapter = write_adapter(tmp_path / "adapter")
    uri = "hf://datasets/owner/halo-dop-work/runs/sft_reference-a1b2c3d4e5f6/outputs/adapter"
    _, loaded, settings = adapter_main(tmp_path, rows_by_seed, ["--adapter", str(adapter), "--adapter-label", uri])
    assert loaded.adapter == adapter
    assert settings["adapter"] == uri


def test_a_run_without_an_adapter_records_none_and_passes_none_to_the_loader(tmp_path, rows_by_seed):
    _, loaded, settings = adapter_main(tmp_path, rows_by_seed, [])
    assert loaded.adapter is None
    assert settings["adapter"] is None


def test_the_report_header_names_the_adapter_only_when_there_is_one():
    assert run_eval.adapter_suffix({"model": "m", "adapter": None}) == ""
    assert run_eval.adapter_suffix({"model": "m"}) == ""
    assert run_eval.adapter_suffix({"model": "m", "adapter": "a"}) == " adapter=a"


def test_an_adapter_is_refused_on_any_model_but_its_base(tmp_path, capsys):
    adapter = write_adapter(tmp_path / "adapter", base="scripted/model")
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--model", "/work/input/runs/sft-a1b2c3d4e5f6/outputs/model", "--adapter", str(adapter)])
    assert "so --model must name that base" in capsys.readouterr().err
    assert run_eval.parse_args(["--model", "scripted/model", "--adapter", str(adapter)]).adapter == adapter


def test_an_adapter_directory_without_its_config_is_refused(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--model", "m", "--adapter", str(tmp_path / "empty")])
    assert "adapter_config.json" in capsys.readouterr().err


def test_an_adapter_label_needs_an_adapter(capsys):
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--model", "m", "--adapter-label", "hf://datasets/x/y"])
    assert "--adapter-label needs --adapter" in capsys.readouterr().err


def test_the_default_output_path_tells_adapters_apart(tmp_path):
    first, second = write_adapter(tmp_path / "one"), write_adapter(tmp_path / "two")
    paths = {
        run_eval.default_output_path(run_eval.parse_args(["--model", "scripted/model", "--adapter", str(adapter)]))
        for adapter in (first, second)
    }
    paths.add(run_eval.default_output_path(run_eval.parse_args(["--model", "scripted/model"])))
    assert len(paths) == 3
