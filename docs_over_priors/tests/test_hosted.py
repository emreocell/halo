import json
from argparse import Namespace
from functools import partial
from io import BytesIO
from urllib.error import HTTPError

import pytest

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import hosted
from docs_over_priors.eval.hosted import Journal, Prices, cua_prompts, fresh_prompts, generate, own_prompts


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
            status, headers = (429, {"Retry-After": "3"}) if len(seen) == 1 else (503, {})
            raise HTTPError(http.full_url, status, "error", headers, None)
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
    assert delays == [3, 4, 8]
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


def test_baseten_provider_uses_model_api_and_preserves_prompt(tmp_path, own_item, monkeypatch):
    def request(http, *, timeout):
        assert http.full_url == "https://inference.baseten.co/v1/chat/completions"
        assert http.get_header("Authorization") == "Api-Key fake-baseten-key"
        assert json.loads(http.data) == {
            "model": "zai-org/GLM-5.3",
            "messages": own_item.messages,
            "temperature": 0.7,
            "max_tokens": 700,
        }
        return BytesIO(
            b'{"choices":[{"message":{"content":"answer","reasoning_content":"private"}}],'
            b'"usage":{"prompt_tokens":50,"completion_tokens":60}}'
        )

    monkeypatch.setenv("BASETEN_API_KEY", "fake-baseten-key")
    monkeypatch.setattr(hosted, "generate", partial(generate, request=request))
    output = tmp_path / "completions.jsonl"
    assert (
        hosted.main(
            [
                "generate",
                "--provider",
                "baseten",
                "--model",
                "zai-org/GLM-5.3",
                "--workers",
                "32",
                "--own-items",
                str(tmp_path / "items.jsonl"),
                "--out",
                str(output),
                "--prices",
                "1.4",
                "0.14",
                "4.4",
                "--budget",
                "1",
            ]
        )
        == 0
    )
    assert json.loads(output.read_text())["text"] == "answer"
    journal = output.with_suffix(".journal.jsonl").read_text()
    assert "fake-baseten-key" not in journal and "private" not in journal


def test_request_pacing_spaces_attempts(tmp_path, own_item, monkeypatch):
    args = Namespace(
        endpoint="https://example.invalid/v1",
        model="hosted",
        temperature=0.7,
        workers=1,
        no_store=False,
        requests_per_minute=15,
    )
    now = 0.0
    sent = []

    def pause(seconds):
        nonlocal now
        now += seconds

    def request(http, *, timeout):
        sent.append(now)
        return BytesIO(
            b'{"choices":[{"message":{"content":"answer"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}'
        )

    monkeypatch.setattr(hosted.time, "monotonic", lambda: now)
    generate(
        [own_item, own_item, own_item],
        args,
        Prices(1, 1, 1),
        "fake",
        Journal(tmp_path / "journal.jsonl", "config", 1),
        request=request,
        pause=pause,
    )
    assert sent == [0, 4, 8]


def test_preflight_estimate_over_budget_needs_explicit_opt_in(tmp_path, own_item, capsys):
    items = tmp_path / "items.jsonl"
    write_jsonl(
        items,
        [
            {
                "id": "control",
                "family": "rename",
                "function": "example",
                "control": True,
                "prompt": own_item.messages,
                "meta": {"difficulty": 3, "family_seen": True, "primary_family_seen": True},
                "tests": {"imports": ["numpy"]},
            }
        ],
    )
    base = ["estimate", "--endpoint", "https://example.invalid/v1", "--model", "m", "--own-items", str(items)]
    base += ["--prices", "1", "1", "1", "--budget", "0.0001"]
    with pytest.raises(SystemExit):
        hosted.main(base)
    # The journal still enforces the budget per HTTP attempt, so the opt-in only skips the worst-case preflight.
    assert hosted.main([*base, "--allow-over-estimate"]) == 0
    assert '"requests": 1' in capsys.readouterr().out


def test_extra_body_is_sent_and_cannot_replace_core_fields(tmp_path, own_item):
    args = Namespace(
        endpoint="https://example.invalid/v1",
        model="hosted",
        temperature=0.7,
        workers=1,
        no_store=False,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    seen = []

    def request(http, *, timeout):
        seen.append(json.loads(http.data))
        reply = {"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        return BytesIO(json.dumps(reply).encode())

    journal = Journal(tmp_path / "journal.jsonl", "config", 1)
    generate([own_item], args, Prices(1, 1, 1), "fake-key", journal, request=request)
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen[0]["model"] == "hosted" and seen[0]["messages"] == own_item.messages
    with pytest.raises(SystemExit):
        hosted.main(
            ["estimate", "--model", "m", "--endpoint", "e", "--own-items", "x", "--prices", "1", "1", "1"]
            + ["--budget", "1", "--extra-body", '{"model": "other"}']
        )


def test_malformed_reply_is_retried_then_fails_loudly(tmp_path, own_item):
    args = Namespace(endpoint="https://example.invalid/v1", model="hosted", temperature=0.7, workers=1, no_store=False)
    good = {"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    replies = [{"error": {"message": "overloaded"}}, {"choices": [{"message": None}], "usage": {}}, good]
    delays = []

    def request(*_args, **_kwargs):
        return BytesIO(json.dumps(replies.pop(0)).encode())

    journal = Journal(tmp_path / "journal.jsonl", "config", 1)
    rows = generate([own_item], args, Prices(1, 1, 1), "fake-key", journal, request=request, pause=delays.append)
    assert rows[0]["text"] == "x" and delays == [2, 4]

    replies[:] = [{"error": "always"}] * 4
    with pytest.raises(RuntimeError, match="lacked final text or valid usage"):
        generate(
            [own_item], args, Prices(1, 1, 1), "fake-key", Journal(tmp_path / "j2.jsonl", "c", 1), request=request
        )


def test_fresh_prompts_keep_the_frozen_messages_and_main_accepts_them_alone(tmp_path, capsys):
    messages = [{"role": "system", "content": "docs"}, {"role": "user", "content": "task"}]
    path = tmp_path / "prompts.jsonl"
    write_jsonl(path, [{"id": "a", "prompt": messages}, {"id": "b", "prompt": messages}])
    prompts = fresh_prompts(path, 700)
    assert [(prompt.messages, prompt.tokens, prompt.row) for prompt in prompts] == [
        (messages, 700, {"benchmark": "fresh", "id": key}) for key in ("a", "b")
    ]
    argv = ["estimate", "--endpoint", "https://example.invalid/v1", "--model", "m", "--fresh-prompts", str(path)]
    argv += ["--prices", "1", "1", "2", "--budget", "5", "--reasoning-tokens", "100"]
    assert hosted.main(argv) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])["requests"] == 2
    write_jsonl(path, [{"id": "a", "prompt": messages}, {"id": "a", "prompt": messages}])
    with pytest.raises(ValueError, match="repeats"):
        fresh_prompts(path, 700)
