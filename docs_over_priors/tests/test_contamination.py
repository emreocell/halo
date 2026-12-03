import json

import pytest

from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.eval import contamination as check

REFERENCE_CODE = """import re

def clean_titles(titles, pattern):
    cleaned = []
    for title in titles:
        stripped = re.sub(pattern, "", title, count=0, flags=re.IGNORECASE)
        cleaned.append(" ".join(stripped.split()).title())
    return sorted(set(cleaned))
"""
REFERENCE_TEST = """def test_clean_titles_removes_tags():
    assert clean_titles(["<b>Alpha</b>", "beta"], "<[^>]+>") == ["Alpha", "Beta"]
"""
PROBLEM = (
    "A librarian receives catalogue titles polluted with markup tags and wants a tidy sorted list: "
    "write a function that strips every tag matching a pattern, normalises the spacing and the capitalisation, "
    "and returns the distinct titles in alphabetical order."
)
DESCRIPTION = (
    "The function now counts every replacement and reports the number of substitutions made alongside the text "
    "so that callers can detect whether the pattern matched anything at all."
)
UNRELATED_PROSE = (
    "Documentation of the lib_api module: positions of a value in a list, counted from zero, are returned in "
    "increasing order, and the helper never mutates its argument or raises on an empty sequence."
)
UNRELATED_CODE = """import lib_api

def solve(items, x):
    spots = lib_api.positions(x, items)
    unique = lib_api.distinct_in_order(items)
    return lib_api.accumulate(unique) + spots
"""


def cua_row(identifier="[re.sub]:[modify-output-semantics]:[update-0]:[prog_syn-0]", **overrides):
    row = {
        "prog_syn_id": identifier,
        "scenario": "A library migrates its catalogue.",
        "problem": PROBLEM,
        "solution_signature": "def clean_titles(titles, pattern):",
        "imports": "import re",
        "unit_tests": REFERENCE_TEST,
        "ref_solution": REFERENCE_CODE,
        "update": {
            "update_id": "[re.sub]:[modify-output-semantics]:[update-0]",
            "api_path": "re.sub",
            "package": "re",
            "update_type": "modify-output-semantics",
            "description": DESCRIPTION,
            "docstring": "re.sub(pattern, repl, string, count=0, flags=0) returns the new text and the count.",
            "signature": "re.sub(pattern, repl, string, count=0, flags=0)",
            "implementation": "def sub(pattern, repl, string, count=0, flags=0):\n    return old_sub(pattern, repl, string)",
        },
    }
    row.update(overrides)
    return row


def chat_row(user, assistant):
    return {
        "messages": [
            {"role": "system", "content": "You are a careful Python programmer."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": f"```python\n{assistant}```"},
        ]
    }


def grpo_row(user, completions):
    return {
        "prompt": [{"role": "system", "content": "Be careful."}, {"role": "user", "content": user}],
        "completions": [[{"role": "assistant", "content": f"```python\n{text}```"}] for text in completions],
        "rewards": [1.0] * len(completions),
    }


def report_for(tmp_path, train_rows, cua_rows):
    train = tmp_path / "train.jsonl"
    write_jsonl(train, train_rows)
    return check.build_report(check.load_train_documents([train]), check.load_cua_documents(cua_rows))


def test_clean_training_data_is_not_flagged(tmp_path):
    report = report_for(
        tmp_path,
        [chat_row(UNRELATED_PROSE, UNRELATED_CODE), grpo_row(UNRELATED_PROSE + " Second.", [UNRELATED_CODE])],
        [cua_row()],
    )
    for name in (check.PROSE, check.CODE):
        section = report[name]
        assert section["flagged"] is False
        assert section["exact_substring"]["matches"] == 0
        assert section["ngram"]["max_containment"] < 0.1
        assert section["ngram"]["jaccard"]["max"] < 0.1


def test_planted_near_copy_is_flagged_in_both_channels(tmp_path):
    reworded = PROBLEM.replace("librarian", "archivist").replace("tidy", "clean")
    changed_code = REFERENCE_CODE.replace("cleaned", "tidied").replace("count=0", "count=1")
    report = report_for(
        tmp_path, [chat_row(reworded, changed_code), chat_row(UNRELATED_PROSE, UNRELATED_CODE)], [cua_row()]
    )
    prose, code = report[check.PROSE], report[check.CODE]
    assert prose["flagged"] and code["flagged"]
    top = prose["ngram"]["top_pairs"][0]
    assert top["train_id"] == "train.jsonl:0#1"
    assert top["cua_id"].endswith("#problem")
    assert top["containment_of_cua"] > 0.5
    top = code["ngram"]["top_pairs"][0]
    assert top["train_id"] == "train.jsonl:0#2"
    assert top["cua_id"].endswith("#ref_solution")
    assert top["containment_of_cua"] > 0.5
    assert code["exact_substring"]["longest_chars"] >= check.EXACT_MIN_CHARS


@pytest.mark.parametrize("side", ["chosen", "rejected"])
def test_preference_continuation_is_scanned_on_each_side(tmp_path, side):
    row = {
        "prompt": [{"role": "user", "content": UNRELATED_PROSE}],
        "chosen": [{"role": "assistant", "content": UNRELATED_CODE}],
        "rejected": [{"role": "assistant", "content": "def solve(): return None"}],
    }
    row[side][0]["content"] = REFERENCE_CODE
    report = report_for(tmp_path, [row], [cua_row()])
    assert report[check.CODE]["flagged"] is True
    assert report[check.CODE]["ngram"]["max_containment"] == 1.0
    assert report[check.PROSE]["flagged"] is False


def test_verbatim_copy_scores_one_and_matches_its_whole_text(tmp_path):
    report = report_for(tmp_path, [chat_row(UNRELATED_PROSE, REFERENCE_CODE)], [cua_row()])
    code = report[check.CODE]
    assert code["ngram"]["top_pairs"][0]["containment_of_cua"] == 1.0
    assert code["exact_substring"]["longest_chars"] == len(" ".join(REFERENCE_CODE.split()))
    assert code["flagged"]


def test_prose_comparison_ignores_case_and_spacing(tmp_path):
    shouted = "  ".join(PROBLEM.upper().split(" "))
    report = report_for(tmp_path, [chat_row(shouted, UNRELATED_CODE)], [cua_row()])
    assert report[check.PROSE]["ngram"]["top_pairs"][0]["containment_of_cua"] == 1.0
    assert report[check.PROSE]["flagged"]


def test_code_comparison_keeps_identifier_case(tmp_path):
    uppercased = REFERENCE_CODE.upper()
    report = report_for(tmp_path, [chat_row(UNRELATED_PROSE, uppercased)], [cua_row()])
    assert report[check.CODE]["ngram"]["max_containment"] < 0.2
    assert report[check.CODE]["exact_substring"]["matches"] == 0


def test_update_texts_are_checked_once_per_update():
    rows = [cua_row(f"[re.sub]:[modify-output-semantics]:[update-0]:[prog_syn-{index}]") for index in range(3)]
    documents = check.load_cua_documents(rows)
    updates = [d for name in documents for d in documents[name] if "#update." in d.doc_id]
    assert len(updates) == len({d.doc_id for d in updates})
    assert sum(d.doc_id.endswith("#update.description") for d in updates) == 1
    assert sum(d.doc_id.endswith("#problem") for d in documents[check.PROSE]) == 3


def exact_documents(shared, cua_prefix, train_prefix):
    cua = [check.Document("cua", f"{cua_prefix} {shared} tail of the benchmark text")]
    train = [check.Document("train", f"{train_prefix} {shared} and the rest of the training text")]
    return train, cua


@pytest.mark.parametrize("offset", range(0, 30, 7))
def test_exact_match_is_found_at_every_alignment(offset):
    shared = "the quick brown fox jumps over the lazy dog while counting to sixty"
    train, cua = exact_documents(shared, "a" * offset + " opening words", "b" * (offset + 3) + " other opening")
    (match,) = check.exact_matches(train, cua)
    assert match.text == f" {shared} "
    assert match.chars == len(match.text)


@pytest.mark.parametrize(
    ("width", "reported"), [(check.EXACT_MIN_CHARS - 3, False), (check.EXACT_MIN_CHARS - 2, True)]
)
def test_exact_match_needs_the_minimum_length(width, reported):
    # The shared text is bounded by one space on each side, so the common substring is width + 2 characters.
    train, cua = exact_documents("x" * width, "left", "other")
    assert bool(check.exact_matches(train, cua)) is reported


def test_match_extends_left_of_the_first_indexed_window():
    shared = "".join(f"w{index} " for index in range(40))
    train, cua = exact_documents(shared, "lead", "lead")
    (match,) = check.exact_matches(train, cua)
    assert match.text == f"lead {shared} "


def test_top_pairs_are_limited_and_ranked(tmp_path):
    rows = [
        cua_row(
            f"[re.sub]:[x]:[update-{index}]:[prog_syn-0]", update={**cua_row()["update"], "update_id": f"u{index}"}
        )
        for index in range(14)
    ]
    for index, row in enumerate(rows):
        row["ref_solution"] = REFERENCE_CODE + f"\nvalue_{index} = {index}\n"
    report = report_for(tmp_path, [chat_row(UNRELATED_PROSE, REFERENCE_CODE)], rows)
    pairs = report[check.CODE]["ngram"]["top_pairs"]
    assert len(pairs) == check.TOP_PAIRS
    scores = [(p["containment_of_cua"], p["jaccard"]) for p in pairs]
    assert scores == sorted(scores, reverse=True)


def test_row_shapes_route_roles_to_channels(tmp_path):
    train = tmp_path / "rows.jsonl"
    write_jsonl(
        train,
        [
            chat_row("chat user text", "chat_answer = 1\n"),
            {"prompt": "plain prompt", "completion": "```python\ndirect = 2\n```"},
            grpo_row("grpo user text", ["first = 1\n", "second = 2\n"]),
            {"prompt": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "kept answer"}]},
        ],
    )
    documents = check.load_train_documents([train])
    assert [d.text for d in documents[check.CODE]] == [
        "chat_answer = 1",
        "direct = 2",
        "first = 1",
        "second = 2",
        "kept answer",
    ]
    assert "chat user text" in [d.text for d in documents[check.PROSE]]
    assert "plain prompt" in [d.text for d in documents[check.PROSE]]
    assert "grpo user text" in [d.text for d in documents[check.PROSE]]


def test_identical_training_texts_are_scored_once(tmp_path):
    train = tmp_path / "rows.jsonl"
    write_jsonl(train, [chat_row("same user text", "same = 1\n")] * 3)
    documents = check.load_train_documents([train])
    assert len(documents[check.CODE]) == 1
    assert len(documents[check.PROSE]) == 2


@pytest.mark.parametrize("row", [{"text": "no chat fields"}, {"messages": [{"role": "user"}]}, {"prompt": 7}])
def test_unrecognised_training_rows_raise(tmp_path, row):
    train = tmp_path / "bad.jsonl"
    write_jsonl(train, [row])
    with pytest.raises(ValueError, match=r"bad\.jsonl:0"):
        check.load_train_documents([train])


def test_report_is_deterministic(tmp_path):
    rows = [chat_row(PROBLEM, REFERENCE_CODE), chat_row(UNRELATED_PROSE, UNRELATED_CODE)]
    assert report_for(tmp_path, rows, [cua_row()]) == report_for(tmp_path, rows, [cua_row()])


def run_cli(tmp_path, train_rows, capsys):
    train, arena, out = tmp_path / "train.jsonl", tmp_path / "arena.jsonl", tmp_path / "out" / "report.json"
    write_jsonl(train, train_rows)
    write_jsonl(arena, [cua_row()])
    status = check.main(["--train", str(train), "--cua", str(arena), "--out", str(out)])
    return status, json.loads(out.read_text(encoding="utf-8")), capsys.readouterr().out


def test_cli_passes_clean_data_and_writes_the_report(tmp_path, capsys):
    status, report, printed = run_cli(tmp_path, [chat_row(UNRELATED_PROSE, UNRELATED_CODE)], capsys)
    assert status == 0
    assert report["cua"]["rows"] == 1
    assert len(report["cua"]["sha256"]) == 64
    assert report["train_files"] == [str(tmp_path / "train.jsonl")]
    assert "prose: flagged=False" in printed and "code: flagged=False" in printed


def test_cli_exits_nonzero_on_a_planted_copy(tmp_path, capsys):
    status, report, _ = run_cli(tmp_path, [chat_row(PROBLEM, REFERENCE_CODE)], capsys)
    assert status == 1
    assert report[check.CODE]["flagged"] and report[check.PROSE]["flagged"]


def test_cli_reports_unavailable_benchmark_data(tmp_path, capsys):
    train = tmp_path / "train.jsonl"
    write_jsonl(train, [chat_row(UNRELATED_PROSE, UNRELATED_CODE)])
    missing = tmp_path / "absent.jsonl"
    status = check.main(["--train", str(train), "--cua", str(missing), "--out", str(tmp_path / "report.json")])
    assert status == 2
    assert "absent.jsonl" in capsys.readouterr().err
    assert not (tmp_path / "report.json").exists()


def passage_comparison(shared_words):
    def words(prefix, count):
        return " ".join(f"{prefix}{index}" for index in range(count))

    cua = [check.Document("cua", f"{words('c', 90)} {words('s', shared_words)} {words('d', 90)}")]
    train = [check.Document("train", f"{words('t', 30)} {words('s', shared_words)} {words('u', 30)}")]
    return check.compare_channel(train, cua, check.CHANNELS[check.PROSE])


def test_long_verbatim_passage_flags_without_high_containment():
    section = passage_comparison(60)
    assert section["ngram"]["max_containment"] < check.FLAG_CONTAINMENT
    assert section["exact_substring"]["longest_chars"] >= check.EXACT_FLAG_CHARS
    assert section["flagged"]


def test_short_shared_phrase_is_reported_but_not_flagged():
    section = passage_comparison(15)
    assert check.EXACT_MIN_CHARS <= section["exact_substring"]["longest_chars"] < check.EXACT_FLAG_CHARS
    assert section["ngram"]["max_containment"] < check.FLAG_CONTAINMENT
    assert not section["flagged"]
