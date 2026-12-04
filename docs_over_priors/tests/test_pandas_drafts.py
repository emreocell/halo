import io
import json
import urllib.error
from functools import partial

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.distill.teachers import query_teacher
from docs_over_priors.realchange import pandas_drafts

BASETEN_KEY = "fake-baseten-credential"
NEBIUS_KEY = "fake-nebius-credential"
REFERENCE = "import pandas as pd\n\ndef export_rows(rows):\n    return pd.DataFrame(rows).to_dict('tight')['data']"
TESTS = "\n".join(f"assert export_rows([{{'value': {value}}}]) == [[{value}]]" for value in range(4))


def candidate(**overrides):
    return {
        "library": "pandas",
        "function": "pandas.DataFrame.to_dict",
        "change_type": "new_param",
        "version_old": "1.3.5",
        "version_new": "1.4.0",
        "text": "Added tight orientation to DataFrame.to_dict (:issue:`1`).",
        "url": "https://github.com/pandas-dev/pandas/issues/1",
        "issue_or_pr": 1,
        **overrides,
    }


def task(**overrides):
    return {
        "api": "pandas.DataFrame.to_dict",
        "doc": "The tight orientation adds a data matrix.",
        "reason": "The orientation carries the frame's row data and labels.",
        "prompt": "Take a list of row dictionaries and return its data matrix.",
        "entry_point": "export_rows",
        "reference_code": REFERENCE,
        "tests_code": TESTS,
        "runtime_old": "pandas-1.3.5",
        "runtime_new": "pandas-1.5.3",
        **overrides,
    }


def response(text):
    return io.BytesIO(
        json.dumps(
            {
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 250, "completion_tokens": 130},
            }
        ).encode()
    )


def test_triage_keeps_documented_contract_changes_and_counts_disjoint_exclusions():
    original = candidate()
    rows = [
        candidate(library="numpy"),
        candidate(version_new="1.3.5"),
        candidate(text="Bug in DataFrame.to_dict."),
        candidate(text="Fixed regression in DataFrame.to_dict."),
        candidate(text="Fix read_csv for CVE-2023-47248."),
        candidate(text="Bug in period_range when freq is omitted.", issue_or_pr=53687),
        candidate(text="Bug in GroupBy where the documented default was ignored.", issue_or_pr=99),
        original,
        original,
        candidate(function="pandas.DataFrame.from_dict"),
    ]
    kept, counts = pandas_drafts.triage(rows)
    assert len(kept) == 4
    assert counts == {
        "pandas rows": 9,
        "outside verifier image coverage": 1,
        "pure bug-fix notes": 2,
        "security-fix notes": 1,
        "duplicate records for the same release note": 1,
        "shortlisted changes": 4,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"runtime_new": "pandas-1.3.5"},
        {"runtime_old": "numpy-1.21.6"},
        {"tests_code": TESTS + "\nprint('extra work')"},
        {"tests_code": "\n".join([TESTS.splitlines()[0]] * 4)},
        {"tests_code": TESTS.replace("[[0]]", "list([0])")},
        {"tests_code": TESTS.replace("[[0]]", "[[1e999]]")},
        {"tests_code": TESTS.replace("[[0]]", "[[0]], print('side effect')")},
        {"reference_code": "import os\n" + REFERENCE},
        {"reference_code": REFERENCE + "\nassert False"},
        {"prompt": "On runtimes where the constructor was removed, fall back to an equivalent implementation."},
    ],
)
def test_static_checks_reject_bad_brackets_and_test_code(overrides):
    records, status = pandas_drafts.parse_tasks(
        json.dumps({"tasks": [task(**overrides)]}), "sample", candidate(), "baseten", "fake"
    )
    assert records == []
    assert status == "failed static checks"


def test_fallback_retries_429_and_resumes_both_journals(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    out = tmp_path / "out"
    write_jsonl(source, [candidate()])
    monkeypatch.setenv("BASETEN_API_KEY", BASETEN_KEY)
    monkeypatch.setenv("NEBIUS_API_KEY", NEBIUS_KEY)
    seen = []
    pauses = []

    def send(request, timeout):
        seen.append((request.full_url, request.get_header("Authorization"), json.loads(request.data)))
        if len(seen) == 1:
            raise urllib.error.HTTPError(request.full_url, 429, "retry", {}, None)
        if "baseten" in request.full_url:
            return response("malformed reply")
        if len(seen[-1][2]["messages"]) == 2:
            return response(json.dumps({"tasks": [task(tests_code="assert export_rows([]) == []")]}))
        never_execute = REFERENCE.replace("return pd.DataFrame(rows).to_dict('tight')['data']", "raise AssertionError")
        return response(
            json.dumps(
                {
                    "tasks": [
                        task(reference_code=never_execute, tests_code=TESTS.splitlines()),
                        task(entry_point="invalid"),
                    ]
                }
            )
        )

    query = partial(query_teacher, send=send, pause=pauses.append)
    first = pandas_drafts.run(source, out, limit=None, query=query)
    assert first == pandas_drafts.run(source, out, limit=None, query=query)
    assert first == pandas_drafts.run(source, out, limit=None, resume_fallback=True, query=query)
    assert first == pandas_drafts.run(source, out, limit=None, from_journals=True, query=query)
    assert first["outcomes"] == {"drafted": 1}
    assert pauses == [2]
    assert [entry[1] for entry in seen] == [f"Api-Key {BASETEN_KEY}"] * 2 + [f"Bearer {NEBIUS_KEY}"] * 2
    assert seen[0][2]["model"] == pandas_drafts.DEFAULT_HELPER
    assert seen[2][2]["model"] == pandas_drafts.KIMI
    (row,) = read_jsonl(out / "drafts.jsonl")
    assert row["helper_provider"] == "nebius"
    assert row["helper"] == pandas_drafts.KIMI
    assert row["version_new"] == "1.4.0" and row["runtime_new"] == "pandas-1.5.3"
    assert row["reason"].endswith("(https://github.com/pandas-dev/pandas/issues/1).")
    for path in out.iterdir():
        contents = path.read_text(encoding="utf-8")
        assert BASETEN_KEY not in contents and NEBIUS_KEY not in contents


def test_release_note_deduplicates_and_caps_tasks_across_mined_mentions():
    source = candidate()
    records = {}
    for change_id, scenarios in {"a": ["first"], "b": ["first", "second"], "c": ["third"]}.items():
        variants = [
            task(reference_code=f"{REFERENCE}\n    # {scenario}", entry_point=f"export_{scenario}")
            for scenario in scenarios
        ]
        for variant in variants:
            variant["reference_code"] = variant["reference_code"].replace("export_rows", variant["entry_point"])
            variant["tests_code"] = TESTS.replace("export_rows", variant["entry_point"])
        records[change_id], status = pandas_drafts.parse_tasks(
            json.dumps({"tasks": variants}), change_id, source, "baseten", "fake"
        )
        assert status == "drafted"
    outcomes = dict.fromkeys(records, "drafted")
    drafts = pandas_drafts.select_tasks(records, outcomes)
    assert [draft["entry_point"] for draft in drafts] == ["export_first", "export_second"]
    assert outcomes == {"a": "drafted", "b": "drafted", "c": "duplicate draft from the same release note"}
