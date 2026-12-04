import io
import json
import re

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.distill import cli, rationale
from docs_over_priors.distill.teachers import TEACHERS

KEY = "test-key-that-must-never-be-written"
SYSTEM = "You are a careful Python programmer."
CODE = "import lib_api\n\ndef solve(x):\n    return lib_api.f(x)"
ANSWER = f"```python\n{CODE}\n```"
GOOD = "# Docs: f now takes (x); the call follows the new order."
PLAN = "# Docs: f now takes x.\n# Effect: pass x as the only argument.\n# Plan: return f(x)."


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def reply(content) -> FakeResponse:
    body = {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
    }
    return FakeResponse(json.dumps(body).encode("utf-8"))


def chat(user, answer=ANSWER):
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]
    }


def rows_and_replay():
    task = [chat("task one"), chat("task two"), chat("task three")]
    replay = [chat("replay one", "```python\nx = 1\n```")]
    return [task[0], replay[0], task[1], task[2]], replay


def responder(script):
    """A fake transport: `script[user text]` lists the replies to that row's requests in order."""
    seen = []

    def send(request, timeout):
        body = json.loads(request.data)
        assert request.get_header("Authorization") == f"Bearer {KEY}"
        assert body["reasoning_effort"] == "low" and body["model"] == rationale.ANNOTATOR
        text = next(name for name in script if name in body["messages"][1]["content"])
        seen.append(text)
        return reply(script[text].pop(0))

    return send, seen


def test_parse_comment_accepts_one_or_two_comment_lines_only():
    assert rationale.parse_comment(f"  {GOOD}\n") == GOOD
    assert rationale.parse_comment("# a\n# b") == "# a\n# b"
    for bad in (
        "",
        "no hash",
        "#nospace",
        "# a\n# b\n# c",
        "# " + "x" * 119,
        "# a\n\n# b",
        "# ok\nx = 1",
        "```\n# a\n```",
        "# ",
    ):
        assert rationale.parse_comment(bad) is None, bad
    assert rationale.parse_comment("# " + "x" * 118) is not None


def test_insert_comment_leaves_the_code_byte_identical():
    comment = "# a\n# b"
    out = rationale.insert_comment(ANSWER, comment)
    assert out == f"```python\n# a\n# b\n{CODE}\n```"
    assert out.replace("# a\n# b\n", "", 1) == ANSWER
    assert rationale.insert_comment("no fence here", comment) is None


def test_plan_validation_requires_labeled_comment_only_lines():
    assert rationale.parse_comment(PLAN, plan=True) == PLAN
    longest = PLAN + "\n# Another step.\n# " + "x" * 118
    assert rationale.parse_comment(longest, plan=True) == longest
    for bad in (
        GOOD,
        PLAN.replace("# Effect:", "# Result:"),
        PLAN.replace("return f(x).", " "),
        PLAN + "\n# ```",
        PLAN + "\nx = 1",
        longest + "x",
        longest + "\n# Too many lines.",
    ):
        assert rationale.parse_comment(bad, plan=True) is None
    assert rationale.parse_comment(PLAN) is None


def test_plan_prompt_asks_for_lines_below_the_character_limit():
    soft_limit = int(re.search(r"under (\d+) characters", rationale.PLAN_SYSTEM_MESSAGE).group(1))
    assert soft_limit < rationale.MAX_COMMENT_CHARS
    assert f"at most {rationale.MAX_COMMENT_CHARS} characters" in rationale.PLAN_SYSTEM_MESSAGE


def test_task_rows_exclude_replay_rows():
    rows, replay = rows_and_replay()
    assert rationale.task_row_numbers(rows, replay) == [0, 2, 3]


def test_annotate_retries_once_and_keeps_rows_without_a_valid_comment(tmp_path):
    rows, replay = rows_and_replay()
    numbers = rationale.task_row_numbers(rows, replay)
    thinking = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "# not me"}]},
        {"type": "text", "text": GOOD},
    ]
    send, seen = responder(
        {
            "task one": [thinking],
            "task two": ["```python\ncode\n```", GOOD],
            "task three": ["too\nmany\nlines", "# ok\nx = 1"],
        }
    )
    comments, summary = rationale.annotate(
        rows, numbers, tmp_path / "j.jsonl", budget=5, key=KEY, workers=1, send=send, pause=lambda s: None
    )
    assert comments == {0: GOOD, 2: GOOD}
    assert seen.count("task one") == 1 and seen.count("task two") == 2 and seen.count("task three") == 2
    assert "replay one" not in seen
    assert summary["annotated_first_try"] == 1 and summary["annotated"] == 2
    assert summary["failed_kept_without_comment"] == 1 and summary["budget_stop"] is False
    assert KEY not in (tmp_path / "j.jsonl").read_text(encoding="utf-8")


def test_annotation_prompt_shows_the_task_messages_and_the_answer():
    messages = rationale.annotation_prompt(chat("the docs"))
    assert messages[0]["role"] == "system" and "at most 120 characters" in messages[0]["content"]
    assert "[system]\n" + SYSTEM in messages[1]["content"] and "the docs" in messages[1]["content"]
    assert ANSWER in messages[1]["content"]


def test_plan_requests_retry_invalid_plans_and_keep_the_answer(tmp_path):
    rows = [chat("task one"), chat("task two")]
    original_send, seen = responder({"task one": [PLAN], "task two": [GOOD, PLAN]})

    def send(request, timeout):
        body = json.loads(request.data)
        assert body["messages"][0]["content"] == rationale.PLAN_SYSTEM_MESSAGE
        assert ANSWER in body["messages"][1]["content"]
        assert body["temperature"] == rationale.TEMPERATURE and body["max_tokens"] == rationale.MAX_TOKENS
        return original_send(request, timeout)

    comments, report = rationale.annotate(
        rows, [0, 1], tmp_path / "j.jsonl", budget=5, key=KEY, workers=1, plan=True, send=send
    )
    assert seen == ["task one", "task two", "task two"]
    assert comments == {0: PLAN, 1: PLAN} and report["annotated_first_try"] == 1
    for row in rationale.apply_comments(rows, comments):
        assert row["prompt"][-1]["content"].removeprefix(f"```python\n{PLAN}\n") == ANSWER.removeprefix("```python\n")


def test_apply_comments_keeps_order_replay_rows_and_code():
    rows, replay = rows_and_replay()
    out = rationale.apply_comments(rows, {0: "# a", 2: "# b", 3: "# c"})
    assert len(out) == len(rows)
    assert out[1] is rows[1] and out[1]["prompt"] == replay[0]["prompt"]
    for number, comment in ((0, "# a"), (2, "# b"), (3, "# c")):
        assert [m["content"] for m in out[number]["prompt"][:2]] == [m["content"] for m in rows[number]["prompt"][:2]]
        assert out[number]["prompt"][2]["content"].replace(f"{comment}\n", "", 1) == ANSWER
    assert rows[0]["prompt"][2]["content"] == ANSWER


def test_unannotated_rows_pass_through_unchanged():
    rows, _ = rows_and_replay()
    out = rationale.apply_comments(rows, {0: "# a"})
    assert out[2] is rows[2] and out[3] is rows[3]


def items_for(rows):
    return [
        {"id": f"item-{number}", "prompt": row["prompt"][:-1], "shim_source": "S", "tests": {"t": number}}
        for number, row in enumerate(rows)
    ]


def test_reverification_drops_only_rows_that_no_longer_pass(tmp_path):
    rows, replay = rows_and_replay()
    numbers = rationale.task_row_numbers(rows, replay)
    commented = rationale.apply_comments(rows, {number: GOOD for number in numbers})
    scoring, where = rationale.scoring_input(commented, numbers, items_for(rows))
    assert where == {0: ["item-0", 0], 2: ["item-2", 0], 3: ["item-3", 0]}
    assert {row["id"] for row in scoring} == {"item-0", "item-2", "item-3"}
    assert all(row["completions"][0].startswith(f"```python\n{GOOD}\n") for row in scoring)
    scores = [
        {"id": "item-0", "index": 0, "passed": True, "status": "passed"},
        {"id": "item-2", "index": 0, "passed": False, "status": "failed"},
        {"id": "item-3", "index": 0, "passed": True, "status": "passed"},
    ]
    write_jsonl(tmp_path / "scores.jsonl", scores)
    kept, dropped = rationale.drop_unverified(commented, where, tmp_path / "scores.jsonl")
    assert dropped == [2] and kept == [commented[0], commented[1], commented[3]]


def test_a_commented_row_without_a_score_is_dropped(tmp_path):
    rows, _ = rows_and_replay()
    commented = rationale.apply_comments(rows, {0: GOOD})
    write_jsonl(tmp_path / "scores.jsonl", [])
    kept, dropped = rationale.drop_unverified(commented, {0: ["item-0", 0]}, tmp_path / "scores.jsonl")
    assert dropped == [0] and len(kept) == 3


def test_strict_verification_requires_all_scores_and_keeps_only_commented_passes(tmp_path):
    rows, _ = rows_and_replay()
    commented = rationale.apply_comments(rows, {0: GOOD, 2: GOOD})
    where = {0: ["item-0", 0], 2: ["item-2", 0]}
    scores = [
        {"id": "item-0", "index": 0, "passed": True, "status": "passed"},
        {"id": "item-2", "index": 0, "passed": False, "status": "failed"},
    ]
    path = tmp_path / "scores.jsonl"
    write_jsonl(path, scores[:1])
    with pytest.raises(ValueError, match="score coverage"):
        rationale.drop_unverified(commented, where, path, only_verified=True)
    write_jsonl(path, scores)
    kept, dropped = rationale.drop_unverified(commented, where, path, only_verified=True)
    assert dropped == [2] and kept == [commented[0]]


def test_scoring_input_groups_two_answers_of_one_prompt_and_refuses_an_unknown_prompt():
    rows = [chat("same"), chat("same", "```python\nx = 2\n```")]
    item = {"id": "i", "prompt": rows[0]["prompt"][:-1], "shim_source": "S", "tests": {}}
    scoring, where = rationale.scoring_input(rows, [0, 1], [item])
    assert len(scoring) == 1 and len(scoring[0]["completions"]) == 2 and where == {0: ["i", 0], 1: ["i", 1]}
    try:
        rationale.scoring_input([chat("other")], [0], [item])
    except ValueError as error:
        assert "matches no item prompt" in str(error)
    else:
        raise AssertionError("an unknown prompt must be refused")


def test_cli_stage_and_finalize_keep_row_order(tmp_path):
    rows, replay = rows_and_replay()
    write_jsonl(tmp_path / "data.jsonl", rows)
    write_jsonl(tmp_path / "replay.jsonl", replay)
    write_jsonl(tmp_path / "items.jsonl", [{**item, "control": False} for item in items_for(rows)])
    out = tmp_path / "out"
    out.mkdir()
    (out / cli.ANNOTATIONS).write_text(json.dumps({"0": GOOD, "2": GOOD, "3": GOOD}), encoding="utf-8")
    cli.main(
        ["rationale-stage", "--dataset", str(tmp_path / "data.jsonl"), "--items", str(tmp_path / "items.jsonl")]
        + ["--out-dir", str(out)]
    )
    staged = read_jsonl(out / "annotated_rft_sft.jsonl")
    assert [r["prompt"][1]["content"] for r in staged] == [r["prompt"][1]["content"] for r in rows]
    scores = [{"id": f"item-{n}", "index": 0, "passed": n != 3, "status": "x"} for n in (0, 2, 3)]
    write_jsonl(tmp_path / "scores.jsonl", scores)
    target = tmp_path / "final" / "rft_sft.jsonl"
    cli.main(
        ["rationale-finalize", "--out-dir", str(out), "--scores", str(tmp_path / "scores.jsonl")]
        + ["--target", str(target)]
    )
    final = read_jsonl(target)
    assert [r["prompt"][1]["content"] for r in final] == ["task one", "replay one", "task two"]
    assert json.loads((out / "finalize_report.json").read_text(encoding="utf-8"))["dropped_rows"] == [3]


def test_the_annotator_is_a_registered_teacher_with_a_key_variable():
    assert TEACHERS[rationale.ANNOTATOR].key_env == "MISTRAL_API_KEY"


def test_reuse_comments_matches_on_messages_and_answer_only():
    prior = [chat("task one"), chat("task two"), chat("task three")]
    rows = [chat("task two"), chat("task one", "```python\nother = 1\n```"), chat("task three"), chat("new")]
    assert rationale.reuse_comments(rows, [0, 1, 2, 3], prior, {0: "# one", 1: "# two", 2: "# three"}) == {
        0: "# two",
        2: "# three",
    }


def test_annotate_sends_only_rows_without_a_known_comment(tmp_path):
    rows, replay = rows_and_replay()
    numbers = rationale.task_row_numbers(rows, replay)
    send, seen = responder({"task two": [GOOD], "task three": [GOOD]})
    comments, summary = rationale.annotate(
        rows,
        numbers,
        tmp_path / "j.jsonl",
        budget=5,
        key=KEY,
        workers=1,
        known={0: "# known", 1: "# replay row, not a task row"},
        send=send,
        pause=lambda s: None,
    )
    assert comments == {0: "# known", 2: GOOD, 3: GOOD}
    assert sorted(seen) == ["task three", "task two"]
    assert summary["reused"] == 1 and summary["annotated_first_try"] == 2 and summary["annotated"] == 3


def test_annotate_with_every_comment_known_sends_nothing(tmp_path):
    rows, replay = rows_and_replay()
    numbers = rationale.task_row_numbers(rows, replay)

    def refuse(request, timeout):
        raise AssertionError("no request expected")

    comments, summary = rationale.annotate(
        rows,
        numbers,
        tmp_path / "j.jsonl",
        budget=5,
        key=KEY,
        workers=1,
        known={n: GOOD for n in numbers},
        send=refuse,
    )
    assert comments == {n: GOOD for n in numbers} and summary["cost_usd"] == 0
