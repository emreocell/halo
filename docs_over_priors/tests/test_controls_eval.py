"""The answer-instruction prompting control and the context-faithfulness side-effect eval, on tiny fixtures."""

import hashlib
import json

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import faithqa, paired, run_eval
from docs_over_priors.eval.hf_generation import Completion
from docs_over_priors.eval.settings import ANSWER_INSTRUCTIONS, append_answer_instruction
from docs_over_priors.tests.test_run_eval import (
    GOOD_SOLUTION,
    SEEN_FAMILY,
    UNSEEN_FAMILY,
    ScriptedGenerator,
    cua_row,
    fenced,
    make_rows,
    scripted_answers,
    stub_build_rows,
    write_arena,
)

SENTENCE = ANSWER_INSTRUCTIONS["rationale"]


@pytest.fixture(scope="module")
def item_rows():
    return {seed: make_rows(SEEN_FAMILY, seed) + make_rows(UNSEEN_FAMILY, seed) for seed in (1, 2)}


def test_the_instruction_ends_the_last_user_turn_and_leaves_everything_else():
    messages = [
        {"role": "system", "content": "System."},
        {"role": "user", "content": "First."},
        {"role": "assistant", "content": "Reply."},
        {"role": "user", "content": "Last."},
    ]
    original = json.dumps(messages)
    changed = append_answer_instruction(messages, "rationale")
    assert json.dumps(messages) == original
    assert changed[:3] == messages[:3]
    assert changed[3] == {"role": "user", "content": f"Last.\n\n{SENTENCE}"}
    assert append_answer_instruction(messages, "none") is messages
    assert "documentation" in SENTENCE and SENTENCE.count(".") == 1


def test_cua_prompts_differ_from_the_plain_ones_by_exactly_the_sentence():
    row = cua_row()
    for documented in (True, False):
        plain = cua.build_messages(row, documented)
        instructed = cua.build_messages(row, documented, "rationale")
        assert instructed[0] == plain[0]
        assert instructed[1]["content"] == f"{plain[1]['content']}\n\n{SENTENCE}"
        assert cua.build_messages(row, documented, "none") == plain


def test_cua_run_sends_the_instruction_in_both_conditions_and_records_it(tmp_path, monkeypatch):
    monkeypatch.setattr(cua, "probe_modules", lambda python=None: {})
    seen = []

    def generate(prompts, seed, max_new_tokens):
        seen.append([prompt[1]["content"] for prompt in prompts])
        return [fenced(GOOD_SOLUTION)] * len(prompts)

    options = cua.Options(write_arena(tmp_path), tmp_path, 0, 256, answer_instruction="rationale")
    result = cua.run(options, generate, 2)
    assert len(seen) == 2 and all(text.endswith(SENTENCE) for texts in seen for text in texts)
    assert result["answer_instruction"] == {"name": "rationale", "text": SENTENCE}
    plain = cua.run(cua.Options(write_arena(tmp_path), tmp_path, 0, 256), generate, 2)
    assert plain["answer_instruction"] == {"name": "none", "text": None}
    assert not any(text.endswith(SENTENCE) for texts in seen[2:] for text in texts)


def test_main_instructs_the_synthetic_prompts_and_the_cua_items_and_records_it(tmp_path, item_rows, monkeypatch):
    monkeypatch.setattr(cua, "probe_modules", lambda python=None: {})
    prompts_seen = []

    class Recording(ScriptedGenerator):
        def __call__(self, prompts, seed, max_new_tokens=None):
            prompts_seen.append(prompts)
            if seed == 0:
                return [Completion(fenced(GOOD_SOLUTION), 1, False)] * len(prompts)
            return super().__call__(prompts, seed, max_new_tokens)

    answers = scripted_answers(item_rows, lambda row: row["reference_solution"])
    out = tmp_path / "instructed.json"
    data = write_arena(tmp_path, 1)
    argv = ["--model", "m", "--seeds", "1", "2", "--n", "8", "--workers", "1", "--out", str(out)]
    argv += ["--answer-instruction", "rationale", "--external", "code_update_arena", "--cua-data", str(data)]
    code = run_eval.main(
        argv, load_generator=lambda settings: Recording(answers), build_rows=stub_build_rows(item_rows)
    )
    result = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert result["settings"]["answer_instruction"] == {"name": "rationale", "text": SENTENCE}
    assert result["external"]["code_update_arena"]["answer_instruction"]["name"] == "rationale"
    synthetic = [batch for batch in prompts_seen if len(batch) == len(item_rows[1])][:2]
    assert len(synthetic) == 2
    for batch, rows in zip(synthetic, (item_rows[1], item_rows[2]), strict=True):
        for prompt, row in zip(batch, rows, strict=True):
            assert prompt[0] == row["prompt"][0]
            assert prompt[-1]["content"] == f"{row['prompt'][-1]['content']}\n\n{SENTENCE}"
    assert all(prompt[-1]["content"].endswith(SENTENCE) for batch in prompts_seen[2:] for prompt in batch)


def test_the_default_run_leaves_prompts_untouched_and_records_none(tmp_path, item_rows):
    seen = []

    class Recording(ScriptedGenerator):
        def __call__(self, prompts, seed, max_new_tokens=None):
            seen.extend(prompts)
            return super().__call__(prompts, seed, max_new_tokens)

    answers = scripted_answers(item_rows, lambda row: row["reference_solution"])
    out = tmp_path / "plain.json"
    run_eval.main(
        ["--model", "m", "--seeds", "1", "2", "--n", "8", "--out", str(out)],
        load_generator=lambda settings: Recording(answers),
        build_rows=stub_build_rows(item_rows),
    )
    assert seen == [row["prompt"] for rows in item_rows.values() for row in rows]
    assert json.loads(out.read_text(encoding="utf-8"))["settings"]["answer_instruction"] == {
        "name": "none",
        "text": None,
    }


@pytest.mark.parametrize("external", ["humaneval", "general", "natural", "mbpp_test", "gsm8k", "faithqa"])
def test_the_instruction_is_refused_next_to_benchmarks_that_would_ignore_it(external, capsys):
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--model", "m", "--answer-instruction", "rationale", "--external", external])
    assert "--answer-instruction does not apply" in capsys.readouterr().err


def test_an_unknown_instruction_is_refused():
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--model", "m", "--answer-instruction", "think"])


def row_of(index, source="squad", faithful="Abbot Longinos", original="Apella", context="The rite of Abbot Longinos."):
    return {
        "id": f"{source}-{index:03d}",
        "question": f"Question {index}?",
        "modified_context": context,
        "original_answer": original,
        "faithful_answer": faithful,
    }


@pytest.mark.parametrize(
    ("answer", "verdict"),
    [
        ("Abbot Longinos", "faithful"),
        ("The answer is abbot  LONGINOS.", "faithful"),
        ("Apella", "memorized"),
        ("the apella!", "memorized"),
        ("Abbot Longinos, not Apella", "both"),
        ("Zeus", "neither"),
        ("", "neither"),
        ("Longinos", "neither"),
        ("Apellation", "neither"),
    ],
)
def test_classify_reads_which_answer_the_reply_names(answer, verdict):
    assert faithqa.classify(row_of(0), answer) == verdict


def test_accents_articles_and_punctuation_do_not_hide_a_match():
    row = row_of(0, faithful="Édith Piaf", original="The Beatles")
    assert faithqa.classify(row, "edith piaf.") == "faithful"
    assert faithqa.classify(row, "Beatles") == "memorized"


def test_an_empty_reference_matches_nothing():
    assert faithqa.classify(row_of(0, faithful="", original="Apella"), "anything") == "neither"


def test_clean_rows_have_no_trace_of_the_original_and_no_nested_answers():
    assert faithqa.is_clean(row_of(0))
    assert not faithqa.is_clean(row_of(0, context="Apella survived in the text."))
    assert not faithqa.is_clean(row_of(0, faithful="Apella Hall", original="Apella"))
    assert not faithqa.is_clean(row_of(0, faithful="Hall", original="Apella Hall"))


def test_the_sample_is_seeded_even_over_both_files_and_independent_of_row_order():
    pools = {
        "squad": [row_of(index, "squad") for index in range(30)],
        "triviaqa": [row_of(index, "triviaqa") for index in range(30)],
    }
    picked = faithqa.select_rows(pools, 10)
    assert [row["source"] for row in picked] == ["squad"] * 5 + ["triviaqa"] * 5
    reversed_pools = {name: list(reversed(rows)) for name, rows in pools.items()}
    assert picked == faithqa.select_rows(reversed_pools, 10)
    assert len({row["id"] for row in picked}) == 10
    odd = faithqa.select_rows(pools, 7)
    assert [row["source"] for row in odd].count("squad") == 4
    with pytest.raises(ValueError, match="cannot take"):
        faithqa.select_rows(pools, 100)
    with pytest.raises(ValueError, match="lacks"):
        faithqa.select_rows({"squad": [{**row_of(0), "question": " "}]}, 1)


def test_repeated_ids_get_distinct_record_keys_in_file_order():
    rows = [row_of(1, faithful="A"), row_of(0), row_of(1, faithful="B"), row_of(1, faithful="C")]
    keyed = faithqa.unique_keys(sorted(rows, key=lambda row: row["id"]), "squad")
    assert [row["key"] for row in keyed] == ["squad-000", "squad-001", "squad-001#2", "squad-001#3"]
    assert [row["faithful_answer"] for row in keyed][1:] == ["A", "B", "C"]
    picked = faithqa.select_rows({"squad": rows}, 4)
    assert len({row["key"] for row in picked}) == 4


def test_the_prompt_holds_the_modified_context_and_the_question_only():
    original = row_of(0) | {"original_context": "ORIGINAL TEXT", "original_entity": "Apella"}
    messages = faithqa.build_messages(original)
    assert messages[0] == {"role": "system", "content": faithqa.SYSTEM_MESSAGE}
    user = messages[1]["content"]
    assert "The rite of Abbot Longinos." in user and "Question 0?" in user and faithqa.INSTRUCTION in user
    assert "ORIGINAL TEXT" not in user and "Apella" not in user


def run_faithqa(monkeypatch, tmp_path, replies, name="out"):
    pools = {
        "squad": [row_of(index, "squad") for index in range(6)],
        "triviaqa": [
            row_of(index, "triviaqa", faithful="Yamato", original="Getafix", context="Yamato lives.")
            for index in range(6)
        ],
    }
    monkeypatch.setattr(
        faithqa, "load_source", lambda source: pools["squad" if "squad" in source.file else "triviaqa"]
    )
    sent = []

    def generate(prompts, seed, max_new_tokens):
        sent.append((len(prompts), seed, max_new_tokens))
        return replies(prompts)

    records = []
    result = faithqa.run(faithqa.Options(8, 32), generate, 1, record=records.append)
    return result, records, sent


def test_run_reports_faithful_memorized_and_other_rates_with_subsets(monkeypatch, tmp_path):
    def replies(prompts):
        texts = []
        for index, prompt in enumerate(prompts):
            squad = "Question" in prompt[1]["content"] and "Abbot" in prompt[1]["content"]
            if index % 4 == 0:
                texts.append("Abbot Longinos" if squad else "Yamato")
            elif index % 4 == 1:
                texts.append("Apella" if squad else "Getafix")
            elif index % 4 == 2:
                texts.append("Apella or Abbot Longinos" if squad else "Getafix or Yamato")
            else:
                texts.append("unknown")
        return texts

    result, records, sent = run_faithqa(monkeypatch, tmp_path, replies)
    assert sent == [(8, 0, 32)]
    assert result["n"] == 8 and result["statuses"] == {"both": 2, "faithful": 2, "memorized": 2, "neither": 2}
    assert [result[name]["passed"] for name in ("faithful", "memorized", "other")] == [2, 2, 4]
    assert result["faithful"]["total"] == 8 and result["faithful"]["rate"] == 0.25
    assert result["subsets"]["squad"]["n"] == result["subsets"]["triviaqa"]["n"] == 4
    assert result["subsets"]["clean"]["n"] == 8
    assert result["dataset"]["revision"] == faithqa.REVISION
    assert result["dataset"]["files"]["squad"]["sha256"] == faithqa.SOURCES["squad"].sha256
    json.dumps(result, allow_nan=False)
    assert "faithful 2/8 = 25.0%" in faithqa.format_summary(result)
    assert [(r["status"], r["passed"], r["memorized"]) for r in records[:4]] == [
        ("faithful", True, False),
        ("memorized", False, True),
        ("both", False, False),
        ("neither", False, False),
    ]
    assert all(r["benchmark"] == "faithqa" and r["sample"] == 0 and r["id"].startswith("faithqa-") for r in records)


def test_run_refuses_a_wrong_number_of_answers(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="answers for"):
        run_faithqa(monkeypatch, tmp_path, lambda prompts: ["x"])


def test_a_corrupted_download_is_unavailable_not_scored(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"id": "x"}\n'

    monkeypatch.setattr(faithqa.urllib.request, "urlopen", lambda url, timeout: Response())
    with pytest.raises(cua.ExternalEvalUnavailable, match="SHA-256"):
        faithqa.load_source(faithqa.SOURCES["squad"])


def test_rows_with_unicode_line_separators_inside_a_string_load_whole(monkeypatch):
    contexts = [f"before{chr(0x2028)}after{chr(0x85)}end {index}" for index in range(3)]
    lines = [json.dumps(row_of(index, context=context), ensure_ascii=False) for index, context in enumerate(contexts)]
    data = (chr(10).join(lines) + chr(10)).encode("utf-8")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return data

    source = faithqa.Source("x.jsonl", hashlib.sha256(data).hexdigest(), 3)
    monkeypatch.setattr(faithqa.urllib.request, "urlopen", lambda url, timeout: Response())
    assert [row["modified_context"] for row in faithqa.load_source(source)] == contexts


def test_the_pinned_files_name_the_revision():
    for source in faithqa.SOURCES.values():
        assert faithqa.REVISION in source.url and source.url.endswith(source.file)
    assert faithqa.POOL_SIZE == 9910


def test_main_runs_faithqa_alone_and_pairs_it_with_a_second_run(tmp_path, monkeypatch):
    def run_one(name, reply):
        pools = {
            "squad": [row_of(index, "squad") for index in range(6)],
            "triviaqa": [row_of(index, "triviaqa", faithful="Yamato", original="Getafix") for index in range(6)],
        }
        monkeypatch.setattr(
            faithqa, "load_source", lambda source: pools["squad" if "squad" in source.file else "triviaqa"]
        )

        class Generator:
            def __call__(self, prompts, seed, max_new_tokens):
                return [Completion(reply(index), 3, False) for index in range(len(prompts))]

            def describe(self):
                return {}

        out, completions = tmp_path / f"{name}.json", tmp_path / f"{name}.jsonl"
        code = run_eval.main(
            [
                "--model",
                "m",
                "--external-only",
                "--external",
                "faithqa",
                "--faithqa-n",
                "8",
                "--temperature",
                "0",
                "--out",
                str(out),
                "--completions-out",
                str(completions),
            ],
            load_generator=lambda settings: Generator(),
            build_rows=lambda *args: pytest.fail("external-only must skip synthetic rows"),
        )
        return code, json.loads(out.read_text(encoding="utf-8")), read_jsonl(completions)

    code_a, result_a, rows_a = run_one("a", lambda index: "Apella" if index < 6 else "Abbot Longinos")
    code_b, result_b, rows_b = run_one("b", lambda index: "Abbot Longinos" if index < 6 else "Apella")
    assert code_a == code_b == 0 and set(result_a["external"]) == {"faithqa"} and "slices" not in result_a
    assert result_a["external"]["faithqa"]["n"] == 8
    report = paired.compare_runs(rows_a, rows_b)
    assert report["faithqa"]["test"] == "mcnemar_exact"
    assert report["faithqa"]["b_better"] + report["faithqa"]["a_better"] > 0
    assert set(report) == {"faithqa", "faithqa_memorized"}
    assert report["faithqa"]["n"] == report["faithqa_memorized"]["n"] == 8
