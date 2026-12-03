import io
import json
from pathlib import Path

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval.contamination import CODE, PROSE
from docs_over_priors.replay import api_overlap, api_tasks
from docs_over_priors.replay.tasks import ReplayTask, general_replay_tasks

KEY = "test-key-that-must-never-be-written"
CASES = [
    {"args": [[]], "expected": 0},
    {"args": [[1]], "expected": 1},
    {"args": [[1, 2, 3]], "expected": 6},
    {"args": [[-1, 1]], "expected": 0},
    {"args": [[10, 20]], "expected": 30},
    {"args": [[5, 5, 5]], "expected": 15},
]


def reply(**overrides) -> dict:
    data = {
        "prompt": "Add up the numbers of the list and return the total; an empty list totals zero.",
        "signature": "solve(values)",
        "reference_solution": "def solve(values):\n    return sum(values)\n",
        "cases": CASES,
        **overrides,
    }
    return {
        "index": 0,
        "topic": "sums of small lists",
        "difficulty": "easy",
        "model": "mistral-large-4-0",
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        "content": json.dumps(data),
    }


def test_parse_candidate_keeps_a_well_formed_reply_as_a_stored_suite():
    task = api_tasks.parse_candidate(reply())
    assert task.id == "mistral-sums-of-small-00"
    assert task.signature == "solve(values)"
    assert len(task.tests["cases"]) == len(CASES)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"signature": "solve(values: list) -> int"}, "signature"),
        ({"signature": "other(values)"}, "signature"),
        ({"cases": CASES[:3]}, "case_count"),
        ({"cases": [{"args": [[], 1], "expected": 0}, *CASES[1:]]}, "arity"),
        ({"cases": [{"args": [[1]], "expected": 10**4250}, *CASES[1:]]}, "unencodable"),
        ({"prompt": ""}, "schema"),
    ],
)
def test_parse_candidate_names_the_reason_it_refuses(overrides, reason):
    with pytest.raises(api_tasks.Rejected) as caught:
        api_tasks.parse_candidate(reply(**overrides))
    assert caught.value.reason == reason


def test_parse_candidate_refuses_text_that_is_not_json():
    with pytest.raises(api_tasks.Rejected) as caught:
        api_tasks.parse_candidate({**reply(), "content": "```json {}```"})
    assert caught.value.reason == "not_json"


def test_validate_runs_references_in_the_sandbox_and_counts_each_rejection():
    wrong_expected = [{"args": [[1, 2]], "expected": 99}, *CASES[1:]]
    records = [
        reply(),
        {**reply(cases=wrong_expected, prompt="Statement one."), "index": 1},
        {
            **reply(
                reference_solution="import os\n\ndef solve(values):\n    return sum(values)\n", prompt="Statement two."
            ),
            "index": 2,
        },
        {**reply(reference_solution="def solve(values):\n    return 0\n", prompt="Statement three."), "index": 3},
        {**reply(prompt="Another statement of the same sum task."), "index": 4},
        {**reply(), "index": 5},
        {**reply(signature="solve(a, b)", prompt="Statement four."), "index": 6},
    ]
    kept, rejected, notes = api_tasks.validate(records, workers=2)
    assert [record["index"] for _, record in kept] == [0, 4]
    assert rejected == {"reference_failed": 2, "reference_rejected": 1, "duplicate_statement": 1, "arity": 1}
    assert len(notes) == 5


def test_validate_refuses_a_statement_already_in_the_catalog():
    existing = general_replay_tasks()[0]
    kept, rejected, _ = api_tasks.validate([reply(prompt=existing.statement)], workers=1)
    assert not kept
    assert rejected == {"duplicate_statement": 1}


def test_cost_counts_input_and_output_tokens_at_the_listed_rates():
    cost = api_tasks.cost_usd({"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000})
    assert cost == pytest.approx(api_tasks.INPUT_USD_PER_MILLION + api_tasks.OUTPUT_USD_PER_MILLION)
    assert api_tasks.cost_usd({}) == 0


def held_out(prose: dict[str, str], code: dict[str, str]) -> api_overlap.overlap.HeldOut:
    return api_overlap.held_out_from_texts(prose, code, {})


def test_check_overlap_separates_exact_from_near_duplicates_and_spares_new_tasks():
    statement = "Return the sum of every second number in the list, starting from the first number of the list."
    tasks = [
        ReplayTask(
            "exact", "mistral-api", "generated", statement, "solve(values)", "def solve(values):\n    pass\n", {}
        ),
        ReplayTask(
            "near",
            "mistral-api",
            "generated",
            statement.replace("sum", "total") + " Empty lists total zero.",
            "solve(values)",
            "def solve(values):\n    pass\n",
            {},
        ),
        ReplayTask(
            "new",
            "mistral-api",
            "generated",
            "Group version strings by major number and list the groups in descending order of size.",
            "solve(versions)",
            "def solve(versions):\n    return {}\n",
            {},
        ),
    ]
    corpora = {"bench": held_out({"b1#text": statement}, {"b1#code": "def other(x):\n    return x\n"})}
    report = api_overlap.check_overlap(tasks, corpora)
    assert report["bench"][PROSE]["exact_ids"] == ["exact"]
    assert report["bench"][PROSE]["near_ids"] == ["near"]
    assert set(api_overlap.flagged_reasons(report)) == {"exact", "near"}
    assert report["bench"][CODE]["flagged"] == 0


def test_measure_diversity_reports_distance_from_the_catalog_and_new_shapes():
    catalog = general_replay_tasks()
    copy = ReplayTask("copy", "mistral-api", "generated", catalog[0].statement, "solve(x)", "", catalog[0].tests)
    fresh = ReplayTask(
        "fresh",
        "mistral-api",
        "generated",
        "Interleave exoplanet telemetry frames with calibration offsets and report drift.",
        "solve(x)",
        "",
        {"cases": [{"args": [1.5, True, None], "expected": {"dict": [["a", 1]]}}]},
    )
    report = api_overlap.measure_diversity([copy, fresh], catalog)
    assert report["new_to_catalog_nearest_jaccard"]["max"] == 1.0
    assert report["new_to_catalog_nearest_jaccard"]["n"] == 2
    assert report["new_shapes_absent_from_catalog"] >= 1
    assert report["tasks_with_a_new_shape"] >= 1


def test_generate_writes_replies_without_the_key_and_stops_at_the_budget(monkeypatch, tmp_path: Path):
    sent = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout):
        sent.append(request.get_header("Authorization"))
        body = {
            "model": "mistral-large-4-0",
            "usage": {"prompt_tokens": 200_000, "completion_tokens": 200_000},
            "choices": [{"message": {"content": reply()["content"]}}],
        }
        return Response(json.dumps(body).encode())

    monkeypatch.setenv(api_tasks.KEY_VARIABLE, KEY)
    monkeypatch.setattr(api_tasks.urllib.request, "urlopen", fake_urlopen)
    api_tasks.main(["generate", "--count", "5", "--workers", "1", "--budget", "1.0", "--out-dir", str(tmp_path)])

    records = read_jsonl(tmp_path / api_tasks.RAW_FILE)
    assert sent == [f"Bearer {KEY}"] * 2
    assert [record["index"] for record in records] == [0, 1]
    assert all(KEY not in path.read_text(encoding="utf-8") for path in tmp_path.iterdir())
    assert {record["topic"] for record in records} == set(api_tasks.TOPICS[:2])


def test_generate_without_a_key_stops_before_any_request(monkeypatch, tmp_path: Path):
    monkeypatch.delenv(api_tasks.KEY_VARIABLE, raising=False)
    with pytest.raises(SystemExit):
        api_tasks.main(["generate", "--out-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_answer_text_drops_thinking_chunks_and_keeps_plain_strings():
    thinking = {"type": "thinking", "thinking": [{"type": "text", "text": "plan {not json"}]}
    assert (
        api_tasks.answer_text([thinking, {"type": "text", "text": '{"a": '}, {"type": "text", "text": "1}"}])
        == '{"a": 1}'
    )
    assert api_tasks.answer_text([thinking]) == ""
    assert api_tasks.answer_text('{"a": 1}') == '{"a": 1}'
