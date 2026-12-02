import io
import json
import logging
import traceback
import urllib.error

import pytest

from docs_over_priors.natural import fetch

DUMMY_KEY = "dummy-firecrawl-key-for-tests"
PAGE = "https://docs.python.org/3.14/library/math.html"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def fake_api(seen_headers, failures=()):
    """An urlopen stand-in: scrape answers markdown, credit-usage counts down; `failures` are raised first."""
    pending = list(failures)
    balance = [100]

    def urlopen(request, timeout):
        seen_headers.append(dict(request.header_items()))
        if pending:
            raise pending.pop(0)
        if request.full_url.endswith("/scrape"):
            balance[0] -= 1
            body = {"success": True, "data": {"markdown": "# math\n", "metadata": {"creditsUsed": 1}}}
        else:
            body = {"success": True, "data": {"remainingCredits": balance[0]}}
        return FakeResponse(json.dumps(body).encode("utf-8"))

    return urlopen


def http_error(code):
    return urllib.error.HTTPError(PAGE, code, "error", {"Authorization": f"Bearer {DUMMY_KEY}"}, None)


def test_fetch_sends_the_key_only_in_the_header_and_never_logs_it(tmp_path, monkeypatch, capsys, caplog):
    headers = []
    monkeypatch.setattr(fetch.urllib.request, "urlopen", fake_api(headers))
    caplog.set_level(logging.DEBUG)
    code = fetch.main(["--out-dir", str(tmp_path), "--page", PAGE], environment={fetch.KEY_VARIABLE: DUMMY_KEY})
    printed = capsys.readouterr()
    assert code == 0
    assert all(entry["Authorization"] == f"Bearer {DUMMY_KEY}" for entry in headers)
    record = json.loads(printed.out)
    assert record["credits_spent"] == 1 and record["pages"][0]["credits_used"] == 1
    assert len(record["pages"][0]["sha256"]) == 64
    written = "".join(path.read_text(encoding="utf-8") for path in tmp_path.iterdir())
    for text in (printed.out, printed.err, caplog.text, written):
        assert DUMMY_KEY not in text


def test_a_failed_request_reports_the_status_without_the_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fetch.urllib.request, "urlopen", fake_api([], failures=[http_error(401)]))
    code = fetch.main(["--out-dir", str(tmp_path), "--page", PAGE], environment={fetch.KEY_VARIABLE: DUMMY_KEY})
    printed = capsys.readouterr()
    assert code == 1
    assert "HTTP 401" in printed.err
    assert DUMMY_KEY not in printed.out + printed.err


def test_the_raised_error_carries_no_chained_request(monkeypatch):
    monkeypatch.setattr(fetch.urllib.request, "urlopen", fake_api([], failures=[http_error(500)]))
    post, _ = fetch.build_transport(DUMMY_KEY)
    with pytest.raises(fetch.FetchError) as caught:
        post(f"{fetch.API_ROOT}/scrape", {"url": PAGE})
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert DUMMY_KEY not in "".join(traceback.format_exception(caught.value))


def test_rate_limited_requests_are_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", fake_api([], failures=[http_error(429), http_error(429)]))
    code = fetch.main(["--out-dir", str(tmp_path), "--page", PAGE], environment={fetch.KEY_VARIABLE: DUMMY_KEY})
    assert code == 0


def test_a_missing_key_fails_before_any_request(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fetch.urllib.request, "urlopen", pytest.fail)
    assert fetch.main(["--out-dir", str(tmp_path)], environment={}) == 1
    assert fetch.KEY_VARIABLE in capsys.readouterr().err
