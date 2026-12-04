"""Mining stage of the real-change pool: page text, spans, candidate gates and the helper client, with no network."""

import hashlib
import io
import json
import urllib.error

import pytest

from docs_over_priors.realchange.candidates import (
    MAX_QUOTE_CHARS,
    Candidate,
    candidate_id,
    context_before,
    gate_entry,
    gate_reply,
    merge_candidates,
)
from docs_over_priors.realchange.helper import ask_helper, parse_json_reply
from docs_over_priors.realchange.mine import extract_candidates
from docs_over_priors.realchange.pages import (
    CHANGELOG,
    LIBRARY,
    VERSIONS,
    WHATS_NEW,
    Page,
    PageSource,
    fetch_arguments,
    load_pages,
    page_sources,
    plain_text,
    squash,
)
from docs_over_priors.realchange.spans import Span, build_spans, changelog_spans, library_spans, whats_new_spans

WHATS_NEW_URL = "https://docs.python.org/3.12/whatsnew/3.10.html"
LIBRARY_URL = "https://docs.python.org/3.12/library/bisect.html"
CHANGELOG_URL = "https://docs.python.org/3.11/whatsnew/changelog.html"
WHATS_NEW_MARKDOWN = (
    "# What's New In Python 3.10\n\n"
    "## Other\n\nNothing about the library here.\n\n"
    '### itertools [¶](https://docs.python.org/3.12/whatsnew/3.10.html\\#itertools "Link to this heading")\n\n'
    "Add [`itertools.pairwise()`](https://docs.python.org/3.12/library/itertools.html#itertools.pairwise "
    '"itertools.pairwise").\n(Contributed by Raymond Hettinger.)\n\n'
    "### linecache [¶](https://docs.python.org/3.12/whatsnew/3.10.html\\#linecache)\n\nWhen a module is missing.\n"
)
LIBRARY_MARKDOWN = (
    "Intro paragraph.\n\n"
    "bisect.bisect\\_left( _a_, _x_, _lo=0_, _key=None_) [¶](https://docs.python.org/3.12/library/bisect.html"
    '#bisect.bisect_left "Link to this definition")\n\n'
    "Locate the insertion point for _x_ in _a_.\n\n"
    "Changed in version 3.10: Added the _key_ parameter.\n\n"
    "Unrelated closing text.\n"
)
CHANGELOG_MARKDOWN = (
    "## Python 3.11.0 final [¶](https://docs.python.org/3.11/whatsnew/changelog.html\\#x)\\\n\\\n"
    "### Library [¶](https://docs.python.org/3.11/whatsnew/changelog.html\\#id1)\\\n\\\n"
    "- [gh-1](https://github.com/python/cpython/issues/1): `math.cbrt()` is now available.\\\n\\\n"
    "- [gh-2](https://github.com/python/cpython/issues/2): Fix a crash in `socket`.\\\n\\\n"
    "- [gh-3](https://github.com/python/cpython/issues/3): `copy.copy()` now raises TypeError for bad input.\\\n\\\n"
    "## Python 3.10.9 final\\\n\\\n### Library\\\n\\\n"
    "- [gh-4](https://github.com/python/cpython/issues/4): `math.sqrt()` now differs.\\\n"
)


def page(url: str, kind: str, version: str, markdown: str) -> Page:
    return Page(PageSource(url, kind, version), markdown, "ab" * 32, "2026-12-02")


def span(text: str, kind: str = WHATS_NEW, version: str = "3.10") -> Span:
    return Span("s-1", WHATS_NEW_URL, f"{WHATS_NEW_URL}#itertools", kind, version, text)


def entry(**changes) -> dict:
    return {
        "module": "itertools",
        "api": "itertools.pairwise",
        "version": "3.10",
        "kind": "new function",
        "quote": "Add `itertools.pairwise()`.",
        "signatures": ["itertools.pairwise(iterable)"],
        "reference": "",
        "old_behavior": "It does not exist.",
        "new_behavior": "It yields overlapping pairs.",
    } | changes


def test_plain_text_drops_link_syntax_and_marks_but_keeps_identifiers():
    text = plain_text(WHATS_NEW_MARKDOWN)
    assert "Add `itertools.pairwise()`." in text
    assert "](" not in text and "¶" not in text
    assert plain_text("bisect.bisect\\_left( _a_, _key=None_)") == "bisect.bisect_left( a, key=None)"
    assert squash("a \n  b") == "a b"


def test_whats_new_spans_keep_only_sections_that_name_an_allowed_module():
    spans = whats_new_spans(page(WHATS_NEW_URL, WHATS_NEW, "3.10", WHATS_NEW_MARKDOWN))
    assert len(spans) == 1
    assert "itertools.pairwise" in spans[0].text and "linecache" not in spans[0].text
    assert spans[0].url == f"{WHATS_NEW_URL}#itertools"
    assert spans[0].version == "3.10"


def test_library_span_holds_the_definition_and_points_at_its_permalink():
    spans = library_spans(page(LIBRARY_URL, LIBRARY, "", LIBRARY_MARKDOWN))
    assert len(spans) == 1
    assert "Locate the insertion point" in spans[0].text
    assert "Changed in version 3.10: Added the key parameter." in spans[0].text
    assert spans[0].url == f"{LIBRARY_URL}#bisect.bisect_left"


def test_changelog_spans_take_only_the_pages_own_release_and_behaviour_bullets():
    spans = changelog_spans(page(CHANGELOG_URL, CHANGELOG, "3.11", CHANGELOG_MARKDOWN))
    assert len(spans) == 1
    text = spans[0].text
    assert "math.cbrt()" in text and "copy.copy()" in text
    assert "socket" not in text and "math.sqrt" not in text


def test_build_spans_routes_every_page_kind():
    pages = [
        page(WHATS_NEW_URL, WHATS_NEW, "3.10", WHATS_NEW_MARKDOWN),
        page(LIBRARY_URL, LIBRARY, "", LIBRARY_MARKDOWN),
        page(CHANGELOG_URL, CHANGELOG, "3.11", CHANGELOG_MARKDOWN),
    ]
    assert [item.kind for item in build_spans(pages)] == [WHATS_NEW, LIBRARY, CHANGELOG]


def test_gate_accepts_a_verbatim_quote_and_builds_the_candidate_from_its_span():
    source = span(plain_text(WHATS_NEW_MARKDOWN))
    candidate, reason = gate_entry(entry(), source, {WHATS_NEW_URL: page(WHATS_NEW_URL, WHATS_NEW, "3.10", "x")})
    assert reason == "ok"
    assert candidate.id == candidate_id("itertools.pairwise", "3.10", "new function")
    assert candidate.page_sha256 == "ab" * 32 and candidate.url.endswith("#itertools")
    assert candidate.context.endswith("Add `itertools.pairwise()`.")
    assert Candidate.from_json(candidate.to_json()) == candidate


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"quote": "Add `itertools.pairwise()` everywhere."}, "quote_not_verbatim"),
        ({"quote": "x" * (MAX_QUOTE_CHARS + 1)}, "quote_not_verbatim"),
        ({"module": "os"}, "module_not_allowed"),
        ({"version": "3.13"}, "version_out_of_range"),
        ({"version": "3.11"}, "version_differs_from_page"),
        ({"kind": "performance"}, "unknown_kind"),
        ({"signatures": []}, "no_signature"),
        ({"old_behavior": ""}, "no_behavior_summary"),
    ],
)
def test_gate_refuses_what_the_page_does_not_support(changes, reason):
    source = span("Add `itertools.pairwise()`.\n")
    candidate, outcome = gate_entry(
        entry(**changes), source, {WHATS_NEW_URL: page(WHATS_NEW_URL, WHATS_NEW, "3.10", "x")}
    )
    assert candidate is None
    assert outcome == reason


def test_library_candidate_needs_its_version_in_the_span_and_a_string_signature_is_one_signature():
    text = "Locate the point.\n\nChanged in version 3.10: Added the key parameter."
    source = span(text, LIBRARY, "")
    pages = {WHATS_NEW_URL: page(WHATS_NEW_URL, LIBRARY, "", "x")}
    good = entry(quote="Added the key parameter.", signatures="bisect.bisect_left(a, x, *, key=None)", module="bisect")
    candidate, reason = gate_entry(good, source, pages)
    assert reason == "ok" and candidate.signatures == ("bisect.bisect_left(a, x, *, key=None)",)
    assert gate_entry(good | {"version": "3.11"}, source, pages)[1] == "version_not_in_span"


def test_reference_excerpt_is_dropped_when_it_is_not_verbatim():
    source = span("Add `itertools.pairwise()`.")
    candidate, _ = gate_entry(
        entry(reference="made up"), source, {WHATS_NEW_URL: page(WHATS_NEW_URL, WHATS_NEW, "3.10", "x")}
    )
    assert candidate.reference == ""


def test_context_before_ends_at_the_quote_and_falls_back_to_it():
    text = "first paragraph\n\nsecond paragraph\n\nthe quoted\nsentence."
    assert context_before(text, "the quoted sentence.").endswith("the quoted\nsentence.")
    assert context_before(text, "not there") == "not there"


def test_gate_reply_counts_outcomes_and_survives_garbage():
    source = span("Add `itertools.pairwise()`.")
    pages = {WHATS_NEW_URL: page(WHATS_NEW_URL, WHATS_NEW, "3.10", "x")}
    reply = json.dumps({"changes": [entry(), entry(module="os"), "not an object"]})
    found, outcomes = gate_reply(f"Sure!\n```json\n{reply}\n```", source, pages)
    assert len(found) == 1
    assert dict(outcomes) == {"ok": 1, "module_not_allowed": 1, "malformed": 1}
    assert dict(gate_reply("no json here", source, pages)[1]) == {"unparsable": 1}
    assert dict(gate_reply('{"changes": 3}', source, pages)[1]) == {"unparsable": 1}


def test_merge_keeps_the_first_of_a_repeated_change():
    source = span("Add `itertools.pairwise()`.")
    pages = {WHATS_NEW_URL: page(WHATS_NEW_URL, WHATS_NEW, "3.10", "x")}
    first = gate_entry(entry(), source, pages)[0]
    again = gate_entry(entry(new_behavior="Another wording."), source, pages)[0]
    unique, duplicates = merge_candidates([first, again])
    assert unique == [first] and duplicates == 1


def test_extract_candidates_reports_what_each_stage_removed():
    pages = [page(WHATS_NEW_URL, WHATS_NEW, "3.10", WHATS_NEW_MARKDOWN)]
    spans = build_spans(pages)
    quote = "Add `itertools.pairwise()`."
    replies = {spans[0].id: json.dumps({"changes": [entry(quote=quote), entry(quote=quote), entry(module="os")]})}
    unanswered = Span("missing", WHATS_NEW_URL, WHATS_NEW_URL, WHATS_NEW, "3.10", "text")
    found, report = extract_candidates([*spans, unanswered], pages, lambda prompts: replies)
    assert [candidate.api for candidate in found] == ["itertools.pairwise"]
    assert (
        report["spans_unanswered"] == 1
        and report["duplicates"] == 1
        and report["outcomes"] == {"module_not_allowed": 1, "ok": 2}
    )
    assert report["by_version"] == {"3.10": 1} and report["by_source"] == {"whatsnew": 1}


def test_parse_json_reply_reads_fenced_and_bare_objects():
    assert parse_json_reply('text ```json\n{"a": 1}\n``` more') == {"a": 1}
    assert parse_json_reply('prefix {"a": [1, 2]} suffix') == {"a": [1, 2]}
    with pytest.raises(ValueError, match="no JSON"):
        parse_json_reply("nothing")


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def completion(text: str) -> FakeResponse:
    body = {
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }
    return FakeResponse(json.dumps(body).encode())


def test_ask_helper_authenticates_with_the_baseten_scheme_and_never_journals_the_key(tmp_path):
    seen = []

    def send(request, timeout):
        seen.append((request.full_url, request.get_header("Authorization"), json.loads(request.data)["model"]))
        return completion('{"ok": true}')

    prompts = [{"id": "p1", "prompt": [{"role": "user", "content": "hi"}]}]
    journal = tmp_path / "j.jsonl"
    replies, summary = ask_helper(
        prompts,
        journal,
        model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        budget=1.0,
        key="secret-key",
        max_tokens=50,
        send=send,
    )
    assert replies == {"p1": '{"ok": true}'}
    assert seen == [
        (
            "https://inference.baseten.co/v1/chat/completions",
            "Api-Key secret-key",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        )
    ]
    assert "secret-key" not in journal.read_text(encoding="utf-8")
    assert summary["cost_usd"] == pytest.approx((10 * 0.3 + 20 * 1.2) / 1e6)
    # A rerun reads the journal instead of asking again.
    ask_helper(
        prompts, journal, model="deepseek-ai/DeepSeek-V4.1-Flash-1017", budget=1.0, key="k", max_tokens=50, send=None
    )
    assert len(seen) == 1


def test_ask_helper_leaves_a_failed_request_unanswered_and_retries_it_next_time(tmp_path):
    def failing(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "bad", {}, io.BytesIO(b""))

    prompts = [{"id": "p1", "prompt": [{"role": "user", "content": "hi"}]}]
    journal = tmp_path / "j.jsonl"
    replies, summary = ask_helper(
        prompts, journal, model="moonshotai/Kimi-K3.1-Pro", budget=1.0, key="k", max_tokens=50, send=failing
    )
    assert replies == {} and summary["errors"] == 1
    replies, _ = ask_helper(
        prompts,
        journal,
        model="moonshotai/Kimi-K3.1-Pro",
        budget=1.0,
        key="k",
        max_tokens=50,
        send=lambda r, timeout: completion("{}"),
    )
    assert replies == {"p1": "{}"}


def test_fetch_arguments_name_every_page_once_and_only_python_3_10_to_3_12(tmp_path):
    arguments = fetch_arguments(tmp_path)
    urls = [argument.removeprefix("--page=") for argument in arguments if argument.startswith("--page=")]
    assert arguments[:2] == ["--out-dir", str(tmp_path)]
    assert urls == [source.url for source in page_sources()] and len(set(urls)) == len(urls) == 28
    assert not any(f"/3.{minor}/" in url for url in urls for minor in (13, 14))
    assert {source.version for source in page_sources() if source.version} == set(VERSIONS[3:])


def test_load_pages_finds_each_page_by_the_digest_its_record_names(tmp_path):
    records = []
    for source in page_sources():
        markdown = f"# {source.url}\n"
        (tmp_path / (source.url.rsplit("/", 1)[1] + "-" + str(len(records)) + ".md")).write_bytes(markdown.encode())
        records.append(
            {"url": source.url, "fetched_on": "2026-12-04", "sha256": hashlib.sha256(markdown.encode()).hexdigest()}
        )
    (tmp_path / "fetch_record.json").write_text(json.dumps(records), encoding="utf-8")
    pages = load_pages(tmp_path)
    assert [item.source for item in pages] == list(page_sources()) and pages[0].markdown.startswith("# https://")
    (tmp_path / "3.10.html-0.md").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no page"):
        load_pages(tmp_path)
