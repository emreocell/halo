import json
import urllib.error

import pytest

from docs_over_priors.build.generation import FamilyStats
from docs_over_priors.build.splits import SEED_RANGES, split_functions, split_pairs
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import run_eval
from docs_over_priors.eval.breakdown import Rate
from docs_over_priors.eval.run_eval import Completion, RenderingError, Settings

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
                "meta": {**parts.meta, "family_seen": family_name == SEEN_FAMILY},
            }
        )
    return rows


@pytest.fixture(scope="module")
def rows_by_seed():
    return {seed: make_rows(SEEN_FAMILY, seed) + make_rows(UNSEEN_FAMILY, seed) for seed in (1, 2)}


def stub_build_rows(rows_by_seed):
    def build(split, n, seed, workers, difficulty, controls, presentation="module"):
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
        return {"scripted": True}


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
    rendered = run_eval.render_prompts(HubLikeTokenizer(), prompts)
    assert all(SYSTEM_MESSAGE in text and "current date" not in text for text in rendered)
    with pytest.raises(RenderingError, match="explicit system message"):
        run_eval.render_prompts(HubLikeTokenizer(), [[{"role": "user", "content": "no system message"}]])
    with pytest.raises(RenderingError):
        run_eval.render_prompts(SystemIgnoringTokenizer(), prompts)


def test_check_rendering_flags_the_dated_default_prompt():
    run_eval.check_rendering("[SYSTEM_PROMPT]be careful[/SYSTEM_PROMPT]", "be careful")
    with pytest.raises(RenderingError, match="default system prompt"):
        run_eval.check_rendering("be careful. The current date is 2026-01-01.", "be careful")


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
    assert slices["seen_family_mutated"]["mean"] == 1.0
    assert slices["seen_family_control"]["mean"] == 0.0
    assert slices["unseen_family_mutated"]["mean"] == 0.0
    assert slices["unseen_family_control"]["mean"] == 1.0
    assert slices["mutated"]["mean"] == 0.5
    assert slices["unseen_family_mutated"]["per_seed"] == [0.0, 0.0]
    assert slices["unseen_family_mutated"]["std"] == 0.0
    assert result["families"][SEEN_FAMILY]["family_seen"] is True
    assert result["families"][UNSEEN_FAMILY]["control"]["mean"] == 1.0
    assert [call[0] for call in generator.calls] == [1, 2]
    assert len(scored_rows) == sum(len(rows) for rows in rows_by_seed.values())
    assert "unseen_family_mutated" in run_eval.format_report(result)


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
    batches = run_eval.length_batches(texts, 2)
    assert batches == [[1, 3], [2, 4], [0]]
    assert sorted(index for batch in batches for index in batch) == list(range(5))
    assert run_eval.length_batches([], 4) == []


def test_generation_stops_at_the_first_stop_token_and_flags_runaways():
    assert run_eval.cut_at_stop([5, 6, 2, 9, 2], {2}) == ([5, 6], False)
    assert run_eval.cut_at_stop([2, 7], {2, 3}) == ([], False)
    assert run_eval.cut_at_stop([5, 6, 7], {2}) == ([5, 6, 7], True)
    assert run_eval.cut_at_stop([], {2}) == ([], True)


def test_sampling_arguments_use_plain_temperature_sampling_or_greedy_decoding():
    sampled = run_eval.sampling_arguments(0.7, 700, 11)
    assert sampled == {
        "max_new_tokens": 700,
        "pad_token_id": 11,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": 0,
    }
    greedy = run_eval.sampling_arguments(0.0, 64, None)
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


def test_argument_validation_rejects_repeated_seeds_and_bad_sizes():
    for argv in (
        ["--model", "m", "--seeds", "1", "1"],
        ["--model", "m", "--n", "0"],
        ["--model", "m", "--seeds", "-1"],
    ):
        with pytest.raises(SystemExit):
            run_eval.parse_args(argv)
    args = run_eval.parse_args(["--model", "m"])
    assert args.seeds == [0, 1, 2]
    assert args.difficulty == 3
    assert args.temperature == run_eval.DEFAULT_TEMPERATURE


def test_default_output_path_is_outside_the_repository_and_named_after_the_model(tmp_path):
    path = run_eval.default_output_path("org/model-8b:main")
    assert path.name == "org_model-8b_main.json"
    assert "docs_over_priors" not in path.parent.parent.parts
    assert run_eval.default_output_path("/mnt/halo/merged/x/").name == "mnt_halo_merged_x.json"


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
    assert [row["prog_syn_id"] for row in sample] == sorted(row["prog_syn_id"] for row in sample)
    assert len(cua.select_rows(rows, 0)) == len(cua.select_rows(rows, 99)) == 20


def test_wilson_interval_brackets_the_rate():
    assert cua.wilson_interval(0, 0) is None
    low, high = cua.wilson_interval(5, 10)
    assert low < 0.5 < high and low >= 0.0 and high <= 1.0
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
