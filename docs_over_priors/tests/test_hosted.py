import json
from argparse import Namespace
from io import BytesIO
from urllib.error import HTTPError

import pytest

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval.hosted import Journal, Prices, cua_prompts, generate, own_prompts


def test_cua_prompts_preserve_reference_selection_and_conditions(tmp_path):
    raw = {field: "value" for field in cua.REQUIRED_ROW_FIELDS}
    raw["prog_syn_id"] = "scorable"
    raw["update"] = {field: "value" for field in cua.REQUIRED_UPDATE_FIELDS}
    dataset = tmp_path / "cua.jsonl"
    reference = tmp_path / "previous.jsonl"
    write_jsonl(dataset, [raw, {**raw, "prog_syn_id": "unscorable"}])
    write_jsonl(
        reference,
        [
            {
                "benchmark": "code_update_arena",
                "id": "scorable",
                "condition": "documented",
                "sample": 0,
                "reference_upass": True,
            }
        ],
    )
    documented, undocumented = cua_prompts(dataset, reference, 1024)
    assert documented.messages == cua.build_messages(raw, True)
    assert undocumented.messages == cua.build_messages(raw, False)
    assert documented.tokens == undocumented.tokens == 1024
    assert documented.row["upass"] is None and documented.row["reference_upass"] is True


@pytest.fixture
def own_item(tmp_path):
    path = tmp_path / "items.jsonl"
    write_jsonl(
        path,
        [
            {
                "id": "control",
                "family": "rename",
                "function": "example",
                "control": True,
                "prompt": [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": "task"}],
                "meta": {"difficulty": 3, "family_seen": True, "primary_family_seen": True},
                "tests": {"imports": ["numpy"]},
            }
        ],
    )
    return own_prompts(path, 700)[0]


def test_generation_retries_keeps_final_text_and_resumes(tmp_path, own_item):
    args = Namespace(endpoint="https://example.invalid/v1", model="hosted", temperature=0.7, workers=1, no_store=True)
    seen = []
    delays = []

    def request(http, *, timeout):
        seen.append(json.loads(http.data))
        assert http.full_url == "https://example.invalid/v1/chat/completions"
        if len(seen) <= 2:
            raise HTTPError(http.full_url, (429, 503)[len(seen) - 1], "error", {}, None)
        if len(seen) == 3:
            raise TimeoutError
        return BytesIO(
            json.dumps(
                {
                    "choices": [{"message": {"content": "answer", "reasoning_content": "private"}}],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 60,
                        "prompt_tokens_details": {"cached_tokens": 20},
                    },
                }
            ).encode()
        )

    prices = Prices(0.15, 0.1, 0.60)
    path = tmp_path / "nested" / "journal.jsonl"
    journal = Journal(path, "same config", 1)
    rows = generate([own_item], args, prices, "fake-key", journal, request=request, pause=delays.append)
    assert (
        seen
        == [
            {
                "model": "hosted",
                "messages": own_item.messages,
                "temperature": 0.7,
                "max_completion_tokens": 700,
                "store": False,
            }
        ]
        * 4
    )
    assert delays == [2, 4, 8]
    assert rows == [{**own_item.row, "text": "answer", "empty": False, "new_tokens": 60, "truncated": False}]
    assert rows[0]["pool"] == "numpy"
    assert journal.summary()["token_cost_usd"] == prices.cost(50, 60, 20)
    assert journal.summary()["cost_with_unsettled_reservations_usd"] > prices.cost(50, 60, 20)
    assert "private" not in path.read_text()
    assert "fake-key" not in path.read_text()
    assert generate([own_item], args, prices, "fake-key", Journal(path, "same config", 1), request=request) == rows
    assert len(seen) == 4


def test_budget_refuses_http_attempt(tmp_path, own_item):
    args = Namespace(endpoint="https://example.invalid/v1", model="hosted", temperature=0.7, workers=1, no_store=False)
    journal = Journal(tmp_path / "journal.jsonl", "config", 0.00001)

    def request(*_args, **_kwargs):
        pytest.fail("request exceeded the available budget")

    with pytest.raises(RuntimeError, match="budget exhausted"):
        generate([own_item], args, Prices(0.1, 0.1, 0.3), "fake", journal, request=request)
