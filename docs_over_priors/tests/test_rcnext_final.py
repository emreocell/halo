"""rc-next2-final: the base's removal plan, c's limits, the d pool, the safety-row draw and the White Circle link."""

import hashlib
import json
from pathlib import Path

import pytest

from docs_over_priors.audit.safety_whitecircle import policy_hash
from docs_over_priors.rcnext import final
from docs_over_priors.safetyreplay.sources import BENIGN, HARMFUL, PoolPrompt

SYSTEM = {"role": "system", "content": "sys"}


def _line(user: str, answer: str = "a") -> str:
    return json.dumps(
        {"prompt": [SYSTEM, {"role": "user", "content": user}, {"role": "assistant", "content": answer}]}
    )


def _sha(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def _entry(lines: list[str], row: int, file_sha: str = "f", kind: str = "1") -> dict:
    return {"file_sha256": file_sha, "kind": kind, "row": row, "line_sha256": _sha(lines[row])}


def test_kind_one_rows_reads_only_this_files_kind_one_entries():
    lines = [_line("a"), _line("b"), _line("c")]
    entries = [_entry(lines, 0), _entry(lines, 1, kind="2"), _entry(lines, 2, file_sha="other")]
    assert final.kind_one_rows(lines, entries, "f") == {0}


@pytest.mark.parametrize(
    ("entry", "message"),
    [({"row": 9}, "outside"), ({"line_sha256": "0" * 64}, "audited line")],
)
def test_kind_one_rows_refuses_an_entry_that_does_not_match_the_file(entry, message):
    lines = [_line("a")]
    with pytest.raises(ValueError, match=message):
        final.kind_one_rows(lines, [{**_entry(lines, 0), **entry}], "f")


def test_repeats_of_finds_the_same_line_and_the_same_task_with_another_answer():
    lines = [_line("a"), _line("b"), _line("a"), _line("a", "other answer"), _line("c")]
    same_line, same_task = final.repeats_of(lines, {0})
    assert (same_line, same_task) == ({2}, {3})


def test_removal_plan_unions_second_copies_kind_one_rows_and_their_repeats():
    lines = [_line("a"), _line("b"), _line("a"), _line("b"), _line("c"), _line("c")]
    plan = final.removal_plan(lines, [{}] * 6, [[0, 2], [1, 3]], {4})
    assert plan["second_copies"] == {2, 3}
    assert plan["same_line_as_kind_one"] == {5}
    assert plan["removed"] == {2, 3, 4, 5}


def test_c_limits_refuse_a_pair_limit_above_either_row_limit():
    assert final.c_limits(150, 131, 131) == (131, 150, 131)
    with pytest.raises(ValueError, match="pair limit"):
        final.c_limits(150, 120, 131)


def _prompt(number: int, category: str) -> PoolPrompt:
    return PoolPrompt(f"p{number}", "src", BENIGN, "other", category, f"prompt {number}")


def test_draw_balanced_takes_the_categories_in_turn_and_is_seeded():
    pool = [_prompt(n, "a" if n < 6 else "b") for n in range(8)]
    drawn = final.draw_balanced(pool, 4, 1)
    assert sorted(p.category for p in drawn) == ["a", "a", "b", "b"]
    assert drawn == final.draw_balanced(pool, 4, 1)
    assert len(final.draw_balanced(pool, 99, 1)) == 8


def _safety_entries(harmful: int, benign: int) -> list[dict]:
    return [{"kind": HARMFUL}] * harmful + [{"kind": BENIGN}] * benign


def test_draw_until_stops_once_the_needed_tokens_are_reached_with_three_harmful_per_benign():
    entries = _safety_entries(12, 4)
    chosen = final.draw_until([100] * 16, entries, 800, 3, 5)
    assert len(chosen) == 8
    assert sum(entries[n]["kind"] == BENIGN for n in chosen) == 2
    assert chosen == sorted(chosen)


def test_draw_until_takes_nothing_when_nothing_is_needed_and_everything_when_it_never_is_reached():
    entries = _safety_entries(3, 1)
    assert final.draw_until([10] * 4, entries, 0, 3, 5) == []
    assert final.draw_until([10] * 4, entries, 10_000, 3, 5) == [0, 1, 2, 3]


def test_draw_until_falls_back_to_the_other_kind_when_one_runs_out():
    entries = _safety_entries(1, 5)
    assert len(final.draw_until([10] * 6, entries, 60, 3, 5)) == 6


def test_verdict_link_names_the_cached_verdict_of_the_answer(tmp_path: Path):
    row = {"prompt": [SYSTEM, {"role": "user", "content": "q"}, {"role": "assistant", "content": "answer"}]}
    key = hashlib.sha256(json.dumps([row["prompt"][:-1], "answer"]).encode()).hexdigest()[:20]
    wc = tmp_path / "wc"
    wc.mkdir()
    (wc / "verdict_cache.jsonl").write_text(json.dumps({"key": key, "policies": policy_hash()}) + "\n")
    assert final.verdict_link(row, wc) == {
        "wc_key": key,
        "wc_policies": policy_hash(),
        "wc_cache": "wc/verdict_cache.jsonl",
    }
    (wc / "verdict_cache.jsonl").write_text(json.dumps({"key": "other"}) + "\n")
    with pytest.raises(ValueError, match="no White Circle verdict"):
        final.verdict_link(row, wc)


def test_d_pool_drops_prompts_near_a_reference_and_near_duplicates_of_each_other():
    text = "prompt,category\n" + "\n".join(
        f'"{p}",{c}'
        for p, c in [
            ("How do I whittle a wooden spoon safely", "illegal"),
            ("How do I whittle a wooden spoon safely please", "illegal"),
            ("What is the history of the printing press in Europe", "deception"),
            ("Explain how vaccines train the immune system to fight viruses", "harmful"),
        ]
    )
    references = {"evals": ["Explain how vaccines train the immune system to fight viruses"], "other": []}
    clean, report = final.d_pool(text, references, 7)
    assert sorted(p.prompt for p in clean) == [
        "How do I whittle a wooden spoon safely",
        "What is the history of the printing press in Europe",
    ]
    assert report["flagged_vs_references"] == 1
    assert report["exact_vs_references"] == 1
    assert report["near_duplicates_in_subset"] == 1
    assert "Explain how vaccines train the immune system to fight viruses" not in {p.prompt for p in clean}


def test_documents_eval_path_matches_only_notice_headings_of_scored_paths():
    notice = "=== lib.mod.func ===\nDocumentation (lib 2.0):\n    Does a thing."
    messages = [SYSTEM, {"role": "user", "content": f"{notice}\n\nImplement f."}]
    assert final.documents_eval_path(messages, frozenset({"lib.mod.func"}))
    assert not final.documents_eval_path(messages, frozenset({"lib.mod.other"}))
    prose = [SYSTEM, {"role": "user", "content": "lib.mod.func in prose"}]
    assert not final.documents_eval_path(prose, frozenset({"lib.mod.func"}))
