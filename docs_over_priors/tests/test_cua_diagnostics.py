"""Diagnostic CodeUpdateArena prompts (paraphrased, no system message) and the DEV/TEST half: opt-in, default unchanged."""

import json

import pytest

from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import hf_generation, run_eval
from docs_over_priors.eval.hf_generation import RenderingError
from docs_over_priors.tests.test_run_eval import GOOD_SOLUTION, HABIT_SOLUTION, cua_row, fenced

DEFAULT_SYSTEM = (
    "You power an AI assistant called Le Chat.\nYour knowledge base was last updated on 2023-10-01.\n"
    "The current date is 2026-12-04."
)


class TemplateTokenizer:
    """The Hub template's behaviour: no system message renders the dated default one."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        system = messages[0]["content"] if messages[0]["role"] == "system" else DEFAULT_SYSTEM
        return f"<s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][INST]{messages[-1]['content']}[/INST]"


class BareTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return f"<s>[INST]{messages[-1]['content']}[/INST]"


def test_the_paraphrase_keeps_every_part_of_the_prompt_in_other_words_and_order():
    row = cua_row()
    standard = cua.build_messages(row, True)
    assert cua.build_messages(row, True, style="standard") == standard
    system, user = cua.build_messages(row, True, style="paraphrased")
    assert system == {"role": "system", "content": cua.PARAPHRASED_SYSTEM_MESSAGE} != standard[0]
    text = user["content"]
    update = row["update"]
    parts = [
        row["solution_signature"],
        row["problem"],
        update["signature"],
        update["description"],
        update["docstring"],
    ]
    assert all(part.strip() in text for part in parts)
    assert [text.index(part.strip()) for part in parts] == sorted(text.index(part.strip()) for part in parts)
    assert cua.UPDATE_HEADING not in text and "```python" in text
    assert text.index(row["solution_signature"].strip()) < text.index(row["problem"].strip())
    assert standard[1]["content"].index(row["problem"].strip()) < standard[1]["content"].index(
        row["solution_signature"].strip()
    )
    undocumented = cua.build_messages(row, False, style="paraphrased")[1]["content"]
    assert update["description"].strip() not in undocumented and cua.PARAPHRASED_UPDATE_HEADING not in undocumented


def test_no_system_drops_only_the_system_message():
    row = cua_row()
    assert cua.build_messages(row, True, style="no-system") == cua.build_messages(row, True)[1:]
    with pytest.raises(ValueError, match="prompt style"):
        cua.build_messages(row, True, style="casual")


def test_a_prompt_without_a_system_message_renders_only_when_allowed_and_then_carries_the_default():
    standard = [[{"role": "system", "content": "Be exact."}, {"role": "user", "content": "x"}]]
    bare = [[{"role": "user", "content": "x"}]]
    with pytest.raises(RenderingError, match="explicit system message"):
        hf_generation.render_prompts(TemplateTokenizer(), bare)
    (text,) = hf_generation.render_prompts(TemplateTokenizer(), bare, template_default_system=True)
    assert "The current date is 2026-12-04." in text
    with pytest.raises(RenderingError, match="lacks the template's default"):
        hf_generation.render_prompts(BareTokenizer(), bare, template_default_system=True)
    # An explicit system message is still checked against the dated default.
    assert hf_generation.render_prompts(TemplateTokenizer(), standard, template_default_system=True)


def arena(tmp_path, count=8):
    rows = [cua_row(f"[math.sqrt]:[add-argument]:[update-0]:[prog_syn-{index}]") for index in range(count)]
    path = tmp_path / "arena.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path, [row["prog_syn_id"] for row in rows]


def test_a_styled_half_run_scores_only_that_half_and_marks_its_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(cua, "probe_modules", lambda python=None: {})
    path, ids = arena(tmp_path)
    dev = [item for item in ids if cua.is_dev(item)]
    assert 0 < len(dev) < len(ids)
    seen, records = [], []

    def generate(prompts, seed, max_new_tokens):
        seen.extend(prompts)
        return [fenced(GOOD_SOLUTION if "New signature" in p[-1]["content"] else HABIT_SOLUTION) for p in prompts]

    options = cua.Options(path, tmp_path, 0, 256, prompt_style="paraphrased", half="dev")
    result = cua.run(options, generate, 2, record=records.append)
    assert result["prompt_style"] == "paraphrased" and result["half"] == "dev"
    assert result["references"]["sampled"] == len(dev) and {r["id"] for r in records} == set(dev)
    assert all(r["prompt_style"] == "paraphrased" for r in records)
    assert all(prompt[0]["content"] == cua.PARAPHRASED_SYSTEM_MESSAGE for prompt in seen)
    assert result["conditions"]["documented"]["upass"]["passed"] == len(dev)
    plain = []
    default = cua.run(cua.Options(path, tmp_path, 0, 256), generate, 2, record=plain.append)
    assert "prompt_style" not in default and "half" not in default and "prompt_style" not in plain[0]
    assert default["references"]["sampled"] == len(ids)


def test_the_cli_takes_the_diagnostics_only_with_the_arena_and_asks_for_the_template_default(tmp_path):
    base = ["--model", "m", "--external-only", "--out", str(tmp_path / "r.json")]
    with pytest.raises(SystemExit):
        run_eval.parse_args([*base, "--external", "natural", "--cua-half", "dev"])
    args = run_eval.parse_args([*base, "--external", "code_update_arena", "--cua-prompt-style", "no-system"])
    assert cua.options_from_args(args).prompt_style == "no-system"
    seen = []

    class Loaded(Exception):
        pass

    def load(settings):
        seen.append(settings.template_default_system)
        raise Loaded

    for style in ("no-system", "paraphrased"):
        with pytest.raises(Loaded):
            run_eval.main([*base, "--external", "code_update_arena", "--cua-prompt-style", style], load_generator=load)
    assert seen == [True, False]
