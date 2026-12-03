from collections import Counter

import pytest

from docs_over_priors.data_pipeline.reference_sft import reference_answer
from docs_over_priors.eval import general_slice
from docs_over_priors.general_tasks import chat_prompt, load_tasks

OPTIONS = general_slice.Options(seeds=(4, 9), max_new_tokens=256)


def reference_generator(calls):
    """Answers every held-out prompt with its task's reference; remembers (seed, prompt count, token limit)."""
    replies = {
        chat_prompt(task.prompt, task.signature)[1]["content"]: reference_answer(task.reference_solution)
        for task in load_tasks("eval")
    }

    def generate(prompts, seed, max_new_tokens):
        calls.append((seed, len(prompts), max_new_tokens))
        return [replies[prompt[1]["content"]] for prompt in prompts]

    return generate


def test_the_slice_asks_only_the_eval_split_and_never_loads_the_replay_split(monkeypatch):
    splits = []
    real = general_slice.load_tasks
    monkeypatch.setattr(general_slice, "load_tasks", lambda split=None: splits.append(split) or real(split))
    asked = []

    def generate(prompts, seed, max_new_tokens):
        asked.extend(prompt[1]["content"] for prompt in prompts)
        return [""] * len(prompts)

    general_slice.run(OPTIONS, generate, 2)
    replay_prompts = {chat_prompt(task.prompt, task.signature)[1]["content"] for task in load_tasks("replay")}
    eval_prompts = {chat_prompt(task.prompt, task.signature)[1]["content"] for task in load_tasks("eval")}
    assert splits == ["eval"]
    assert len(eval_prompts) == 50
    assert set(asked) == eval_prompts
    assert not set(asked) & replay_prompts


def test_reference_answers_pass_every_task_on_every_seed_and_rows_carry_the_benchmark():
    calls, rows = [], []
    result = general_slice.run(OPTIONS, reference_generator(calls), 4, record=rows.append)
    assert calls == [(4, 50, 256), (9, 50, 256)]
    assert result["n"] == 50 and result["split"] == "eval"
    assert result["pass"]["per_seed"] == [1.0, 1.0]
    pooled = result["pass"]["pooled"]
    assert (pooled["passed"], pooled["total"], pooled["rate"]) == (100, 100, 1.0)
    assert 0.9 < pooled["wilson95"][0] < 1.0
    assert pooled["wilson95"][1] == pytest.approx(1.0)
    assert result["statuses"] == {"passed": 100}
    assert len(rows) == 100 and {row["benchmark"] for row in rows} == {"general"}
    assert Counter(row["seed"] for row in rows) == {4: 50, 9: 50}
    assert all(row["passed"] and row["id"].startswith("general-") for row in rows)


def test_wrong_empty_and_failing_answers_score_zero_with_their_status():
    wrong = "```python\ndef solve(*args):\n    return None\n```"
    answers = iter([""] * 25 + [wrong] * 25)
    result = general_slice.run(
        general_slice.Options((0,), 64), lambda prompts, seed, limit: [next(answers) for _ in prompts], 2
    )
    assert result["pass"]["pooled"]["passed"] == 0
    assert result["statuses"]["no_code"] == 25
    assert result["statuses"]["failed"] + result["statuses"].get("error", 0) == 25


def test_a_wrong_number_of_answers_is_refused():
    with pytest.raises(ValueError, match="answers for 50 prompts"):
        general_slice.run(OPTIONS, lambda prompts, seed, limit: [], 1)
