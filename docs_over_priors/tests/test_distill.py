import io
import json
import urllib.error
from pathlib import Path

import pytest

from docs_over_priors.data_pipeline.groups import ScoredGroup
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.distill import cli, fresh, selection
from docs_over_priors.distill.teachers import (
    TEACHERS,
    BudgetExhausted,
    Spend,
    final_text,
    query_teacher,
    write_answers,
)

KEY = "test-key-that-must-never-be-written"
MODEL = "openai/gpt-oss-120b"
FENCED = "```python\nimport lib_api\n\ndef solve(x):\n    return lib_api.f(x)\n```"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def reply(text, prompt_tokens=1000, completion_tokens=500, finish="stop") -> FakeResponse:
    body = {
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }
    return FakeResponse(json.dumps(body).encode("utf-8"))


def prompts(count):
    return [
        {"id": f"item-{n}", "prompt": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]}
        for n in range(count)
    ]


def group(item_id, completions, passed):
    return ScoredGroup(
        {"id": item_id}, tuple(completions), tuple(passed), tuple("passed" if p else "failed" for p in passed)
    )


def test_final_text_drops_reasoning_in_every_shape_a_teacher_sends_it():
    assert final_text("<think>plan</think>\n```x```") == "```x```"
    assert final_text("plan</think>answer") == "answer"
    assert final_text("<think>never finished") == ""
    chunks = [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    assert final_text(chunks) == "ab"
    assert final_text(None) == ""


def test_query_sends_the_students_messages_and_the_key_only_in_the_header(tmp_path):
    seen = []

    def send(request, timeout):
        seen.append((request.full_url, request.get_header("Authorization"), json.loads(request.data)))
        return reply(FENCED)

    summary = query_teacher(
        TEACHERS[MODEL],
        prompts(2),
        tmp_path / "j.jsonl",
        samples=2,
        temperature=0.7,
        max_tokens=100,
        budget=10,
        key=KEY,
        workers=1,
        send=send,
    )
    assert len(seen) == 4
    url, auth, body = seen[0]
    assert url == "https://api.tokenfactory.nebius.com/v1/chat/completions" and auth == f"Bearer {KEY}"
    assert body["messages"] == prompts(1)[0]["prompt"] and body["temperature"] == 0.7 and body["model"] == MODEL
    assert KEY not in (tmp_path / "j.jsonl").read_text(encoding="utf-8")
    assert summary["requests"] == 4 and summary["errors"] == 0 and summary["missing"] == 0
    assert summary["cost_usd"] == pytest.approx(4 * (1000 * 0.15 + 500 * 0.6) / 1e6)


def test_query_cli_sends_mistral_low_effort_with_unchanged_messages(tmp_path, monkeypatch):
    source = prompts(1)
    path = tmp_path / "prompts.jsonl"
    write_jsonl(path, source)
    monkeypatch.setenv("MISTRAL_API_KEY", KEY)

    def send(request, timeout):
        body = json.loads(request.data)
        assert body["reasoning_effort"] == "low"
        assert body["messages"] == source[0]["prompt"]
        assert body["temperature"] == 0.7
        return reply([{"type": "thinking", "thinking": "private"}, {"type": "text", "text": FENCED}])

    def query(*args, **kwargs):
        return query_teacher(*args, **kwargs, send=send)

    monkeypatch.setattr(cli, "query_teacher", query)
    model = "mistral-large-4-0"
    cli.main(
        [
            "query",
            "--teacher",
            model,
            "--prompts",
            str(path),
            "--out-dir",
            str(tmp_path),
            "--samples",
            "2",
            "--budget",
            "40",
            "--reasoning-effort",
            "low",
        ]
    )
    assert read_jsonl(cli.run_file(tmp_path, model, "answers")) == [
        {"id": source[0]["id"], "completions": [FENCED, FENCED]}
    ]


@pytest.mark.parametrize(("split", "field"), [("train", "id"), ("eval", "prompt")])
def test_fresh_checks_prior_ids_and_prompt_fingerprints(split, field):
    item = prompts(1)[0]
    train = {"id": "old-train", "prompt": [{"role": "user", "content": "old train"}]}
    evaluation = {"id": "old-eval", "prompt": [{"role": "user", "content": "old eval"}]}
    prior = train if split == "train" else evaluation
    prior[field] = item[field]
    with pytest.raises(ValueError, match=f"prior {split} overlap"):
        fresh.check_fresh_items([item], [train], [evaluation])


def test_fresh_selection_reports_scored_slots_and_keeps_distinct_style_guarded_rows():
    prompt = prompts(1)[0]["prompt"]
    item = {"id": "a", "family": "rename", "meta": {"difficulty": 2}, "prompt": prompt}
    groups = [
        ScoredGroup(item, (FENCED, FENCED), (True, True), ("pass", "pass")),
        ScoredGroup({**item, "id": "b"}, ("prose", ""), (True, False), ("pass", "blank")),
    ]
    rows, report = fresh.select_fresh_rows(groups, "teacher", 890)
    assert rows == [{"id": "a", "teacher": "teacher", "prompt": [*prompt, {"role": "assistant", "content": FENCED}]}]
    assert (report["scored_slots"], report["answers"], report["passed"], report["rows_kept"]) == (4, 3, 3, 1)
    assert report["dropped_format"] == 1
    assert report["by_family_difficulty"][0]["kept"] == 1


def test_query_resumes_from_the_journal_and_never_resends_a_finished_request(tmp_path):
    journal = tmp_path / "j.jsonl"
    calls = []

    def send(request, timeout):
        calls.append(1)
        return reply(FENCED)

    kwargs = {"temperature": 0.7, "max_tokens": 100, "budget": 10, "key": KEY, "workers": 1, "send": send}
    query_teacher(TEACHERS[MODEL], prompts(2), journal, samples=1, **kwargs)
    query_teacher(TEACHERS[MODEL], prompts(2), journal, samples=2, **kwargs)
    assert len(calls) == 4
    assert len(read_jsonl(journal)) == 4


def test_query_counts_earlier_charges_for_the_same_slot_against_budget(tmp_path):
    journal = tmp_path / "j.jsonl"
    write_jsonl(
        journal,
        [
            {"id": "item-0", "sample": 0, "text": "", "error": "truncated", "cost": 0.2},
            {"id": "item-0", "sample": 0, "text": FENCED, "error": "", "cost": 0.3},
        ],
    )
    calls = []

    def send(request, timeout):
        calls.append(request)
        return reply(FENCED)

    summary = query_teacher(
        TEACHERS[MODEL],
        prompts(1),
        journal,
        samples=2,
        temperature=0.7,
        max_tokens=100_000,
        budget=0.55,
        key=KEY,
        workers=1,
        send=send,
    )
    assert summary["cost_usd"] == 0.5
    assert summary["budget_stop"] and summary["missing"] == 1
    assert calls == []


def test_query_stops_at_the_budget_and_stays_sample_major(tmp_path):
    journal = tmp_path / "j.jsonl"
    # One request reserves 100 * 0.6 / 1e6 + a prompt estimate; a budget for about two requests stops the rest.
    one = TEACHERS[MODEL].cost(int(2 * 0.5), 1_000_000)
    summary = query_teacher(
        TEACHERS[MODEL],
        prompts(3),
        journal,
        samples=2,
        temperature=0.7,
        max_tokens=1_000_000,
        budget=one * 1.5,
        key=KEY,
        workers=1,
        send=lambda request, timeout: reply(FENCED, 1, 1_000_000),
    )
    assert summary["budget_stop"] is True
    done = read_jsonl(journal)
    assert len(done) == 1 and done[0]["sample"] == 0
    assert summary["missing"] == 5


def test_a_failing_request_is_journaled_with_its_error_and_no_text(tmp_path):
    def send(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "bad", {}, io.BytesIO(b"{}"))

    summary = query_teacher(
        TEACHERS[MODEL],
        prompts(1),
        tmp_path / "j.jsonl",
        samples=1,
        temperature=0.7,
        max_tokens=10,
        budget=10,
        key=KEY,
        workers=1,
        send=send,
        pause=lambda seconds: None,
    )
    row = read_jsonl(tmp_path / "j.jsonl")[0]
    assert row["text"] == "" and row["error"].startswith("RuntimeError: HTTP 400")
    assert summary["errors"] == 1


def test_a_rate_limit_is_retried_then_succeeds(tmp_path):
    attempts = []

    def send(request, timeout):
        attempts.append(1)
        if len(attempts) < 3:
            raise urllib.error.HTTPError(request.full_url, 429, "slow", {}, io.BytesIO(b"{}"))
        return reply(FENCED)

    summary = query_teacher(
        TEACHERS[MODEL],
        prompts(1),
        tmp_path / "j.jsonl",
        samples=1,
        temperature=0.7,
        max_tokens=10,
        budget=10,
        key=KEY,
        workers=1,
        send=send,
        pause=lambda seconds: None,
    )
    assert len(attempts) == 3 and summary["errors"] == 0
    assert summary["rate_limits"] == 2


def test_write_answers_keeps_slots_aligned_with_an_empty_string_for_a_missing_sample(tmp_path):
    journal = tmp_path / "j.jsonl"
    write_jsonl(journal, [{"id": "item-0", "sample": 1, "text": "x", "error": "", "cost": 0.0}])
    write_answers(journal, prompts(1), 2, tmp_path / "a.jsonl")
    assert read_jsonl(tmp_path / "a.jsonl") == [{"id": "item-0", "completions": ["", "x"]}]


def test_spend_refuses_a_reservation_that_would_pass_the_budget():
    spend = Spend(1.0, spent=0.6)
    spend.reserve(0.3)
    with pytest.raises(BudgetExhausted):
        spend.reserve(0.2)
    spend.settle(0.3, 0.1)
    spend.reserve(0.2)


def test_hard_ids_and_probe_are_fixed_by_the_seed():
    groups = [group(f"i{n}", ["a"], [n % 3 == 0]) for n in range(30)]
    hard = selection.hard_ids(groups)
    assert hard == [f"i{n}" for n in range(30) if n % 3 != 0]
    first = selection.probe_ids(hard, 5, 0)
    assert first == selection.probe_ids(list(reversed(hard)), 5, 0) or len(first) == 5
    assert first == selection.probe_ids(hard, 5, 0)
    assert len(set(first)) == 5 and set(first) <= set(hard)
    assert selection.probe_ids(hard, 500, 0) == hard


@pytest.mark.parametrize(
    ("text", "violation"),
    [
        (FENCED, None),
        ("Here:\n" + FENCED, "format"),
        (FENCED + "\nThis works because.", "format"),
        ("```python\na\n```\n```python\nb\n```", "format"),
        ("```\nx = 1\n```", "format"),
        ("x = 1", "format"),
        (FENCED.replace("return", "return " + "1 + " * 200 + "0 #"), "too_long"),
    ],
)
def test_style_guard_matches_the_student_answer_format_and_length(text, violation):
    assert selection.style_violation(text, 200) == violation


def test_passing_median_counts_only_passing_student_answers():
    groups = [group("a", ["xx", "y" * 100], [True, False]), group("b", ["zzzz"], [True])]
    assert selection.passing_median_length(groups) == 3


def verified(teacher, item_id, sample, text, passed=True, violation=None):
    return selection.Answer(teacher, item_id, sample, text, passed, violation)


def code(n, pad=0):
    return f"```python\ndef solve(x):\n    return {n}{' ' * pad}\n```"


def test_keep_answers_prefers_two_teachers_then_the_shorter_answer():
    answers = {
        "A": [verified("A", "p", 0, code(1, 30)), verified("A", "p", 1, code(2))],
        "B": [verified("B", "p", 0, code(3, 10))],
        "C": [verified("C", "p", 0, code(4, 5))],
    }
    kept = selection.keep_answers(answers)
    assert [(a.teacher, a.sample) for a in kept] == [("A", 1), ("C", 0)]


def test_keep_answers_takes_two_distinct_answers_from_a_lone_teacher_and_skips_duplicate_code():
    answers = {
        "A": [verified("A", "p", 0, code(1)), verified("A", "p", 1, code(1, 0) + "\n"), verified("A", "p", 2, code(2))]
    }
    kept = selection.keep_answers(answers)
    assert [a.sample for a in kept] == [0, 2]


def test_keep_answers_ignores_failed_and_guard_dropped_answers():
    answers = {
        "A": [verified("A", "p", 0, code(1), passed=False), verified("A", "p", 1, code(2), violation="too_long")],
        "B": [verified("B", "q", 0, code(3))],
    }
    assert [(a.teacher, a.item_id) for a in selection.keep_answers(answers)] == [("B", "q")]


def test_keep_answers_prioritizes_novel_code_and_deduplicates_normalized_code():
    answers = {
        "A": [
            verified("A", "p", 0, code(1)),
            verified("A", "p", 1, code(2, 40)),
            verified("A", "p", 2, code(2, 20)),
            verified("A", "p", 3, code(3, 10)),
        ],
    }
    student_codes = {"p": {selection.normalize_code(code(1, 7))}}
    kept = selection.keep_answers(answers, student_codes=student_codes)
    assert [a.sample for a in kept] == [3, 2]


def entry(prompts, verified_count):
    return {"prompts": prompts, "verified": verified_count}


def test_choose_teachers_takes_the_smallest_set_within_two_prompts_of_the_best_union():
    report = {
        "big": entry(list("abcdefghij"), 20),
        "small": entry(list("abcdefgh"), 14),
        "other": entry(list("jklmn"), 6),
    }
    assert selection.best_unions(report)[3]["union"] == 14
    assert selection.choose_teachers(report) == ["big", "other"]
    report["third"] = entry(list("xy"), 2)
    assert selection.choose_teachers(report) == ["big", "other"]


def test_choose_teachers_includes_the_preferred_one_only_within_ten_percent_of_the_best():
    report = {
        "best": entry(list("abcdef"), 20),
        "mistral-large-4-0": entry(list("abcde"), 18),
        "x": entry(list("abcdef"), 5),
    }
    assert "mistral-large-4-0" in selection.choose_teachers(report, "mistral-large-4-0")
    report["mistral-large-4-0"] = entry(list("abcde"), 17)
    assert selection.choose_teachers(report, "mistral-large-4-0") == ["best"]


def make_run(tmp_path: Path, answers: dict[str, list[str]], passed: dict[str, list[bool]], max_chars=1000) -> Path:
    items = [
        {"id": "p0", "control": False, "prompt": [{"role": "user", "content": "U"}], "shim_source": "", "tests": {}}
    ]
    write_jsonl(tmp_path / "items.jsonl", items)
    cli.write_json(tmp_path / cli.HARD_REPORT, {"max_chars": max_chars})
    for model, texts in answers.items():
        write_jsonl(cli.run_file(tmp_path, model, "answers"), [{"id": "p0", "completions": texts}])
        write_jsonl(
            cli.run_file(tmp_path, model, "scores"),
            [
                {"id": "p0", "index": i, "passed": ok, "status": "passed" if ok else "failed"}
                for i, ok in enumerate(passed[model])
            ],
        )
    return tmp_path


def test_select_writes_rows_a_sidecar_with_every_teacher_and_the_combined_file(tmp_path):
    base = [{"prompt": [{"role": "user", "content": "old"}, {"role": "assistant", "content": "ans"}]}]
    write_jsonl(tmp_path / "base.jsonl", base)
    models = ["openai/gpt-oss-120b", "mistral-large-4-0"]
    make_run(
        tmp_path,
        {models[0]: [code(1), "prose only"], models[1]: [code(2, 3)]},
        {models[0]: [True, True], models[1]: [True]},
    )
    out = tmp_path / "out"
    cli.main(
        [
            "select",
            "--items",
            str(tmp_path / "items.jsonl"),
            "--dir",
            str(tmp_path),
            "--teacher",
            *models,
            "--base-sft",
            str(tmp_path / "base.jsonl"),
            "--out-dir",
            str(out),
        ]
    )
    combined = read_jsonl(out / "pipeline" / "rft_sft.jsonl")
    sidecar = read_jsonl(out / "teacher_rows.jsonl")
    assert combined[0] == base[0] and len(combined) == 3
    assert [(r["teacher"], r["row"]) for r in sidecar] == [(models[0], 1), (models[1], 2)]
    assert combined[1]["prompt"][-1] == {"role": "assistant", "content": code(1)}
    assert combined[1]["prompt"][0] == {"role": "user", "content": "U"}
    report = json.loads((out / "select_report.json").read_text(encoding="utf-8"))
    assert report["dropped_format"] == 1 and report["kept_per_teacher"] == {models[0]: 1, models[1]: 1}


@pytest.mark.parametrize(("nonteacher_rows", "capped"), [(12, True), (30, False)])
def test_lowpass_preparation_and_merge_keep_exact_messages_and_high_priority_rows(tmp_path, nonteacher_rows, capped):
    run = tmp_path / "run"
    teacher = cli.PREFERRED_TEACHER
    source_prompts = prompts(4)
    write_jsonl(tmp_path / "prompts.jsonl", source_prompts)
    write_jsonl(
        tmp_path / "items.jsonl",
        (
            {
                "id": row["id"],
                "family": "index_base",
                "meta": {"difficulty": 3},
                "split": "train",
                "control": False,
                "prompt": [{"role": "user", "content": "stored prompt"}],
            }
            for row in source_prompts
        ),
    )
    samples = tmp_path / "samples.jsonl"
    scores = tmp_path / "scores.jsonl"
    write_jsonl(samples, ({"id": row["id"], "completions": [code(1)] * 8} for row in source_prompts))
    write_jsonl(
        scores,
        (
            {"id": row["id"], "index": i, "passed": i < passes, "status": "passed" if i < passes else "failed"}
            for row, passes in zip(source_prompts, (0, 1, 2, 3), strict=True)
            for i in range(8)
        ),
    )
    cli.main(
        [
            "lowpass",
            "--items",
            str(tmp_path / "items.jsonl"),
            "--prompts",
            str(tmp_path / "prompts.jsonl"),
            "--samples",
            str(samples),
            "--scores",
            str(scores),
            "--out-dir",
            str(run),
        ]
    )
    assert read_jsonl(run / "lowpass_prompts.jsonl") == source_prompts[1:3]
    report = json.loads((run / cli.LOWPASS_REPORT).read_text(encoding="utf-8"))
    assert [(cell["passes"], cell["prompts"]) for cell in report["counts"]] == [(1, 1), (2, 1)]

    write_jsonl(
        cli.run_file(run, teacher, "answers"),
        [
            {"id": "item-1", "completions": [code(2, 7), code(1), ""]},
            {"id": "item-2", "completions": [code(3), code(4), "prose only"]},
        ],
    )
    write_jsonl(
        cli.run_file(run, teacher, "scores"),
        (
            {"id": row["id"], "index": i, "passed": passed, "status": "passed" if passed else "failed"}
            for row, verdicts in zip(source_prompts[1:3], ([True, True, False], [True, False, True]), strict=True)
            for i, passed in enumerate(verdicts)
        ),
    )
    existing = {"prompt": [{"role": "user", "content": "previous prompt"}, {"role": "assistant", "content": code(0)}]}
    write_jsonl(tmp_path / "old.jsonl", [existing, existing])
    cli.main(
        [
            "select-lowpass",
            "--items",
            str(run / "lowpass_items.jsonl"),
            "--dir",
            str(run),
            "--teacher",
            teacher,
            "--samples",
            str(samples),
            "--scores",
            str(scores),
            "--existing-teachers",
            str(tmp_path / "old.jsonl"),
            "--nonteacher-rows",
            str(nonteacher_rows),
        ]
    )
    new = read_jsonl(run / "teacher_rows_lowpass.jsonl")
    assert [(r["id"], r["teacher"], r["prompt"][-1]["content"]) for r in new] == [
        ("item-2", teacher, code(3)),
        ("item-1", teacher, code(2, 7)),
        ("item-1", teacher, code(1)),
    ]
    assert read_jsonl(run / "teacher_rows_all.jsonl") == [existing, *new]
    capped_path = run / "teacher_rows_capped.jsonl"
    if capped:
        assert read_jsonl(capped_path) == [existing, new[0]]
    else:
        assert not capped_path.exists()


def test_a_rerun_sends_a_failed_request_again_and_the_success_replaces_the_error(tmp_path):
    journal = tmp_path / "j.jsonl"
    kwargs = {"temperature": 0.7, "max_tokens": 10, "budget": 10, "key": KEY, "workers": 1, "pause": lambda s: None}

    def overloaded(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "bad", {}, io.BytesIO(b"{}"))

    first = query_teacher(TEACHERS[MODEL], prompts(1), journal, samples=1, send=overloaded, **kwargs)
    second = query_teacher(
        TEACHERS[MODEL], prompts(1), journal, samples=1, send=lambda r, timeout: reply(FENCED), **kwargs
    )
    assert first["missing"] == 1 and second["missing"] == 0 and second["errors"] == 0
    write_answers(journal, prompts(1), 1, tmp_path / "a.jsonl")
    assert read_jsonl(tmp_path / "a.jsonl")[0]["completions"] == [FENCED]


def test_status_529_overloaded_is_retried(tmp_path):
    attempts = []

    def send(request, timeout):
        attempts.append(1)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(request.full_url, 529, "overloaded", {}, io.BytesIO(b"{}"))
        return reply(FENCED)

    query_teacher(
        TEACHERS[MODEL],
        prompts(1),
        tmp_path / "j.jsonl",
        samples=1,
        temperature=0.7,
        max_tokens=10,
        budget=10,
        key=KEY,
        workers=1,
        send=send,
        pause=lambda seconds: None,
    )
    assert len(attempts) == 2
