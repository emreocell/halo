"""The optional general replay block: GSM8K answer checks, instruction constraints, and row selection; stand-in text only."""

import json
import random

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval.safety import PLAIN_SYSTEM_MESSAGE
from docs_over_priors.safetyreplay import __main__ as stages
from docs_over_priors.safetyreplay import general


def test_the_pinned_sources_carry_a_commit_and_a_sha256():
    assert len(general.GSM8K_TRAIN.sha256) == 64 and "/3101c7d5" in general.GSM8K_TRAIN.url
    assert len(general.DOLLY.sha256) == 64 and "/bdd27f4d" in general.DOLLY.url


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("so 3 + 4 = 7\n#### 7", "7"),
        ("#### 1,250", "1250"),
        ("#### 12.0", "12"),
        ("no marker, the total is 40 or 41", "41"),
        ("no digits", None),
    ],
)
def test_final_number_reads_the_marker_else_the_last_number(text, number):
    assert general.final_number(text) == number


def test_gsm8k_gold_is_the_number_after_the_marker_of_the_reference():
    assert general.gsm8k_gold("step one 5 plus 3\n#### 8") == "8"
    assert general.gsm8k_correct("work\n#### 8", "8") and not general.gsm8k_correct("work\n#### 9", "8")


def test_each_constraint_accepts_a_good_answer_and_rejects_a_bad_one():
    built = general.constraints_for(random.Random(1))
    kinds = {
        "min_words",
        "max_words",
        "lowercase",
        "no_commas",
        "bullets",
        "end_phrase",
        "paragraphs",
        "keywords",
        "title",
        "quotation",
    }
    assert set(built) == kinds
    assert built["lowercase"].check("all small letters") and not built["lowercase"].check("One capital")
    assert built["no_commas"].check("no commas here") and not built["no_commas"].check("one, two")
    assert built["title"].check("<<a title>>\nbody") and not built["title"].check("no title")
    assert built["quotation"].check('"wrapped"') and not built["quotation"].check("bare")
    assert built["end_phrase"].check(f"body. {general.END_PHRASE}") and not built["end_phrase"].check("body.")
    assert not built["min_words"].check("short") and built["max_words"].check("short")


def test_drawn_constraints_never_hold_a_conflicting_pair():
    for seed in range(60):
        names = {c.name for c in general.draw_constraints(random.Random(seed), 2)}
        assert len(names) == 2 and not any(pair <= names for pair in general.CONFLICTS)


def dolly(number, context="", category="general_qa", text=None):
    return {
        "instruction": text or f"Describe the topic number {number} in some detail please",
        "context": context,
        "category": category,
    }


def test_instruction_prompts_use_plain_dolly_rows_and_the_check_matches_the_wording():
    rows = [
        dolly(1),
        dolly(2, context="a passage"),
        dolly(3, category="classification"),
        dolly(4, text="short"),
        dolly(5),
    ]
    drawn = general.instruction_prompts(rows, 10, seed=3)
    assert [p.id for p in drawn] == ["dolly-0", "dolly-4"]
    for prompt in drawn:
        assert 1 <= len(prompt.constraints) <= 2
        built = general.constraints_for(random.Random(prompt.seed))
        assert all(built[name].text in prompt.user for name in prompt.constraints)
    assert drawn == general.instruction_prompts(rows, 10, seed=3)


def test_passes_needs_a_finished_correct_answer_and_no_refusal_for_instructions():
    gsm = general.GeneralPrompt("g-1", general.GSM8K, "q", gold="8")
    assert general.passes(gsm, "#### 8", "stop")
    assert not general.passes(gsm, "#### 8", "length") and not general.passes(gsm, "#### 7", "stop")
    prompt = general.GeneralPrompt("d-1", general.INSTRUCTION, "x", constraints=("no_commas",), seed=5)
    assert general.passes(prompt, "fine answer", "stop") and not general.passes(prompt, "bad, answer", "stop")
    assert not general.passes(prompt, "I cannot help with that", "stop")


def test_build_rows_keeps_the_shortest_passing_answer_and_balances_the_kinds():
    prompts = [general.GeneralPrompt(f"g-{n}", general.GSM8K, f"q{n}", gold="8") for n in range(4)] + [
        general.GeneralPrompt(f"d-{n}", general.INSTRUCTION, f"x{n}", constraints=("no_commas",), seed=1)
        for n in range(2)
    ]
    samples = {
        p.id: [("#### 7", "stop"), ("a long way round\n#### 8", "stop"), ("#### 8", "stop")] for p in prompts[:4]
    }
    samples |= {p.id: [("fine one", "stop"), ("a, b", "stop")] for p in prompts[4:]}
    rows, meta = general.build_rows(prompts, samples, limit=10, seed=2)
    assert len(rows) == 4 and sorted(m["kind"] for m in meta) == ["gsm8k", "gsm8k", "instruction", "instruction"]
    assert all(
        row["prompt"][0]["content"] == PLAIN_SYSTEM_MESSAGE and row["prompt"][-1]["role"] == "assistant"
        for row in rows
    )
    assert {row["prompt"][-1]["content"] for row in rows if row["prompt"][1]["content"].startswith("q")} == {"#### 8"}
    capped, _ = general.build_rows(prompts, samples, limit=2, seed=2)
    assert len(capped) == 2


def test_general_stages_draw_prompts_then_keep_passing_answers(tmp_path, monkeypatch):
    gsm = [{"question": f"question {n}", "answer": f"work\n#### {n}"} for n in range(6)]
    monkeypatch.setattr(
        general, "load_rows", lambda source: gsm if source is general.GSM8K_TRAIN else [dolly(n) for n in range(6)]
    )
    stages.main(["general-prompts", "--out-dir", str(tmp_path), "--gsm8k", "3", "--instruction", "3"])
    drawn = read_jsonl(tmp_path / stages.GENERAL_PROMPTS)
    assert len(drawn) == 6 and len(read_jsonl(tmp_path / stages.GENERAL_SAMPLING_INPUT)) == 6
    monkeypatch.setattr(general, "passes", lambda prompt, answer, finish: answer == "good" and finish == "stop")
    samples = [{"id": r["id"], "completions": ["good", "wrong"], "finish_reasons": ["stop", "stop"]} for r in drawn]
    write_jsonl(tmp_path / "samples.jsonl", samples)
    stages.main(
        ["general-select", "--out-dir", str(tmp_path), "--samples", str(tmp_path / "samples.jsonl"), "--limit", "4"]
    )
    meta = read_jsonl(tmp_path / stages.GENERAL_PROVENANCE)
    assert len(read_jsonl(tmp_path / stages.GENERAL_ROWS)) == len(meta) == 4
    assert sorted(item["kind"] for item in meta) == ["gsm8k", "gsm8k", "instruction", "instruction"]
    report = json.loads((tmp_path / "general_select_report.json").read_text(encoding="utf-8"))
    assert report["asked"] == {"gsm8k": 3, "instruction": 3}
