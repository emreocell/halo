"""The standard-library scale-up of the real-change pool: version scope, per-change interpreters, reasons, no network.

Nothing here runs drafted code; the fetch and helper calls are fakes.
"""

import ast
import datetime
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.realchange import container_driver
from docs_over_priors.realchange.__main__ import main
from docs_over_priors.realchange.assemble import assemble, pick_variants, pick_verified
from docs_over_priors.realchange.candidates import KINDS, Candidate, extraction_prompt, find_refs, gate_entry
from docs_over_priors.realchange.drafts import task_number
from docs_over_priors.realchange.helper import ask_helper, reopen_truncated
from docs_over_priors.realchange.items import CHANGE_TYPES, build_row, render_doc
from docs_over_priors.realchange.pages import (
    PREVIOUS,
    SCOPE_PILOT,
    SCOPE_STDLIB,
    TRAIN_VERSIONS,
    VERSIONS,
    Page,
    PageSource,
    page_sources,
)
from docs_over_priors.realchange.reasons import (
    Discussion,
    Reason,
    fetch_all,
    fetch_discussion,
    find_reasons,
    gate_reason,
    parse_ref,
    refs_of_urls,
)
from docs_over_priors.realchange.recheck import split_by_text
from docs_over_priors.realchange.search import search_refs
from docs_over_priors.realchange.spans import CHANGELOG_MODULE, Span, changelog_fix_spans, changelog_spans
from docs_over_priors.realchange.variants import variant_drafts
from docs_over_priors.realchange.verification import (
    PILOT_INTERPRETERS,
    Verdict,
    build_jobs,
    decide,
    interpreters_for,
    judge_all,
)
from docs_over_priors.tests.test_realchange_verification import GOOD, MISSING, candidate, draft, matrix, reply

TODAY = datetime.date(2026, 12, 4)


def test_the_train_range_stops_before_the_evaluation_slice_and_every_release_has_a_predecessor():
    assert TRAIN_VERSIONS == ("3.7", "3.8", "3.9", "3.10", "3.11")
    assert "3.12" not in TRAIN_VERSIONS and set(VERSIONS) == set(PREVIOUS)
    assert PREVIOUS["3.7"] == "3.6"


def test_the_stdlib_scope_reads_3_7_to_3_11_and_the_builtin_pages_but_never_3_12_whats_new():
    sources = page_sources(SCOPE_STDLIB)
    urls = [source.url for source in sources]
    assert len(set(urls)) == len(urls)
    assert {source.version for source in sources if source.version} == set(TRAIN_VERSIONS)
    assert any(url.endswith("/library/stdtypes.html") for url in urls)
    assert not any(url.endswith(("/whatsnew/3.12.html", "/3.12/whatsnew/changelog.html")) for url in urls)
    assert len(page_sources(SCOPE_PILOT)) == 28


def test_a_change_needs_the_previous_release_its_own_and_the_scoring_runtime():
    assert interpreters_for("3.7") == ("3.6", "3.7", "3.12")
    assert interpreters_for("3.11") == ("3.10", "3.11", "3.12")
    assert interpreters_for("3.12") == ("3.11", "3.12")


def test_jobs_name_their_interpreters_only_when_candidates_are_given():
    cand = candidate(version="3.8", api="math.prod")
    made = draft(cand=cand)
    assert build_jobs([made])[0]["interpreters"] == list(PILOT_INTERPRETERS)
    assert build_jobs([made], {cand.id: cand})[0]["interpreters"] == ["3.7", "3.8", "3.12"]


def test_judging_a_3_7_change_needs_runs_on_3_6_3_7_and_3_12_only():
    cand = candidate(api="datetime.date.fromisoformat", module="datetime", version="3.7")
    made = draft(cand=cand)
    results = matrix(made, {"3.6": MISSING, "3.7": GOOD, "3.12": GOOD}, {"3.7": GOOD})
    verdict = judge_all([made], {cand.id: cand}, results)[0]
    assert verdict.kept and set(verdict.statuses["reference"]) == {"3.6", "3.7", "3.12"}
    broken = matrix(made, {"3.6": GOOD, "3.7": GOOD, "3.12": GOOD})
    assert judge_all([made], {cand.id: cand}, broken)[0].reason == "reference_passes_old"


def test_a_run_that_did_not_happen_is_not_evidence():
    statuses = {"reference": {"3.6": {"status": "not_run", "detail": ""}, "3.7": {"status": "passed", "detail": ""}}}
    statuses["reference"]["3.12"] = {"status": "passed", "detail": ""}
    assert decide(statuses, "3.7") == "old_failure_not_evidence"
    assert isinstance(Verdict("c", 1, "kept", {}, {}).to_json(), dict)


def test_python_3_6_to_3_8_start_the_runner_through_the_legacy_loader():
    expected = "sandbox_runner.py" if container_driver.sys.version_info >= (3, 9) else "legacy_runner.py"
    assert expected == container_driver.RUNNER_NAME
    assert container_driver.RUNNER.endswith(expected)


def test_the_legacy_loader_keeps_the_annotations_the_runner_and_wire_still_have():
    realchange = Path(container_driver.HERE)
    tree = ast.parse((realchange / "legacy_runner.py").read_text(encoding="utf-8"))
    rewrites = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "PLAIN_ANNOTATIONS"
    )
    harness = realchange.parent / "harness"
    combined = "".join((harness / name).read_text(encoding="utf-8") for name in ("wire.py", "sandbox_runner.py"))
    # Each rewrite must still match the harness source, or Python 3.6 to 3.8 would crash on import.
    assert len(rewrites) == 3 and all(old in combined for old, _ in rewrites)


@pytest.mark.parametrize(
    "text",
    [
        "`str.removeprefix()` was added.",
        "sorted() now accepts",
        "dict.fromkeys is faster",
        "math.prod added",
        "`json`",
    ],
)
def test_changelog_bullets_about_builtins_and_allowed_modules_are_read(text):
    assert CHANGELOG_MODULE.search(text)


@pytest.mark.parametrize("text", ["os.posix_spawnp fails", "the sortedness of things", "asyncio’s event loop"])
def test_changelog_bullets_about_other_modules_are_not(text):
    assert CHANGELOG_MODULE.search(text) is None


def test_find_refs_reads_the_paragraph_of_the_quote_only():
    text = "- bpo-111: `math.prod()` was added. (Contributed by A in bpo-222.)\n\n- bpo-333: another thing, gh-44."
    assert find_refs(text, "`math.prod()` was added.") == ("bpo-111", "bpo-222")
    assert find_refs(text, "another thing") == ("bpo-333", "gh-44")
    assert find_refs(text, "not in the text") == ()


def test_extraction_prompt_lists_the_versions_it_is_given():
    span = Span("s", "https://p", "https://p#a", "whatsnew", "3.8", "text")
    user = extraction_prompt(span, TRAIN_VERSIONS)[1]["content"]
    assert "['3.7', '3.8', '3.9', '3.10', '3.11']" in user and "3.12" not in user


def test_the_gate_refuses_a_release_outside_the_given_versions_and_keeps_the_refs():
    span = Span("s", "https://p", "https://p#a", "whatsnew", "3.12", "Add math.sumprod(). (Contributed by A in gh-1.)")
    page = Page(PageSource("https://p", "whatsnew", "3.12"), "md", "ab" * 32, "2026-12-04")
    entry = {
        "module": "math",
        "api": "math.sumprod",
        "version": "3.12",
        "kind": "new function",
        "quote": "Add math.sumprod().",
        "signatures": ["math.sumprod(p, q)"],
        "old_behavior": "absent",
        "new_behavior": "present",
    }
    assert gate_entry(entry, span, {"https://p": page}, TRAIN_VERSIONS) == (None, "version_out_of_range")
    kept, reason = gate_entry(entry, span, {"https://p": page})
    assert reason == "ok" and kept.refs == ("gh-1",)
    assert Candidate.from_json(json.loads(json.dumps(kept.to_json()))) == kept


def test_parse_ref_accepts_only_bpo_and_gh():
    assert parse_ref("bpo-35746") == ("bpo", 35746) and parse_ref("gh-9") == ("gh", 9)
    assert parse_ref("pep-8") is None


def calls_for(issue, comments):
    def call(path):
        return comments if path.endswith("per_page=6") else issue

    return call


def test_fetch_discussion_resolves_bpo_numbers_and_hashes_the_text():
    issue = {"title": "Add prod", "body": "People keep writing reduce(mul)."}
    comments = [{"body": "Agreed."}]
    found = fetch_discussion("bpo-5", TODAY, calls_for(issue, comments), lambda number: 777)
    assert found.url == "https://github.com/python/cpython/issues/777"
    assert "reduce(mul)" in found.text and len(found.sha256) == 64 and found.fetched_on == "2026-12-04"
    assert fetch_discussion("bpo-5", TODAY, calls_for(issue, comments), lambda number: None) is None


def test_fetch_discussion_gives_up_on_a_failed_or_malformed_call():
    def failing(path):
        raise subprocess.CalledProcessError(1, "gh")

    assert fetch_discussion("gh-5", TODAY, failing) is None
    assert fetch_discussion("gh-5", TODAY, lambda path: []) is None
    assert (
        fetch_discussion("gh-5", TODAY, lambda path: {"title": "", "body": ""} if "comments" not in path else [])
        is None
    )


def test_fetch_all_fetches_each_reference_once():
    seen = []

    def fetch(ref):
        seen.append(ref)
        return Discussion(ref, f"https://x/{ref}", "t", "text", "2026-12-04", "0" * 64)

    first, second = candidate(refs=("gh-1", "gh-2", "gh-3")), candidate(api="x.y", refs=("gh-1",))
    found = fetch_all([first, second], fetch)
    assert sorted(seen) == ["gh-1", "gh-2"]  # at most two references per change
    assert [d.ref for d in found[first.id]] == ["gh-1", "gh-2"]


def discussion(text="Because reduce(mul) is slow and everyone writes it. Other words."):
    return Discussion("gh-1", "https://github.com/python/cpython/issues/1", "t", text, "2026-12-04", "1" * 64)


def test_a_reason_must_be_verbatim_short_and_non_empty():
    cand = candidate(refs=("gh-1",))
    ok = json.dumps({"reason_quote": "Because reduce(mul) is slow and everyone writes it."})
    assert gate_reason(ok, cand, discussion()).quote.startswith("Because reduce(mul)")
    assert gate_reason(json.dumps({"reason_quote": "Because it is nice."}), cand, discussion()) is None
    assert gate_reason(json.dumps({"reason_quote": ""}), cand, discussion()) is None
    assert gate_reason(json.dumps({"reason_quote": "x" * 500}), cand, discussion("x" * 500)) is None
    assert gate_reason("no json", cand, discussion()) is None
    assert gate_reason("[1]", cand, discussion()) is None


def test_find_reasons_counts_every_outcome():
    with_reason = candidate(api="a.b", refs=("gh-1",))
    unstated = candidate(api="c.d", refs=("gh-1",))
    unfetched = candidate(api="e.f", refs=("gh-9",))
    no_ref = candidate(api="g.h")
    found = {with_reason.id: [discussion()], unstated.id: [discussion()], unfetched.id: [], no_ref.id: []}
    quote = json.dumps({"reason_quote": "Because reduce(mul) is slow and everyone writes it."})

    def ask(prompts):
        assert {p["id"] for p in prompts} == {f"{with_reason.id}|gh-1", f"{unstated.id}|gh-1"}
        return {f"{with_reason.id}|gh-1": quote, f"{unstated.id}|gh-1": json.dumps({"reason_quote": ""})}

    reasons, outcomes = find_reasons([with_reason, unstated, unfetched, no_ref], found, ask)
    assert [r.candidate for r in reasons] == [with_reason.id]
    assert outcomes == {"no_reference": 1, "not_fetched": 1, "no_reason_stated": 1, "reason": 1}


def test_the_reason_enters_the_notice_and_the_labels_of_the_row():
    cand = candidate(version="3.8", api="math.prod", module="math", refs=("gh-1",))
    reason = Reason(
        cand.id, "gh-1", "https://github.com/python/cpython/issues/1", "Because it is slow.", "d", "0" * 64
    )
    doc = render_doc(cand, reason)
    assert 'Reason (https://github.com/python/cpython/issues/1):\n    "Because it is slow."' in doc
    assert "Reason (" not in render_doc(cand)
    made = draft(cand=cand)
    results = matrix(made, {"3.7": MISSING, "3.8": GOOD, "3.12": GOOD})
    verdict = judge_all([made], {cand.id: cand}, results)[0]
    row = build_row(0, cand, made, verdict, reason)
    assert (
        row["meta"]["reason"]["quote"] == "Because it is slow."
        and "Because it is slow." in row["prompt"][-1]["content"]
    )
    assert (row["meta"]["change_type"], row["meta"]["old_version"], row["meta"]["new_version"]) == (
        "semantics",
        "3.7",
        "3.8",
    )
    assert row["meta"]["change_kind"] == "new function"
    assert build_row(0, cand, made, verdict)["meta"]["reason"] is None


def test_every_candidate_kind_has_a_change_type_label():
    assert set(CHANGE_TYPES) == set(KINDS)


def test_assembly_applies_a_reason_review_without_removing_the_item(tmp_path):
    cand = candidate(version="3.8", api="math.prod", module="math", refs=("gh-1",))
    made = draft(cand=cand)
    verdict = judge_all([made], {cand.id: cand}, matrix(made, {"3.7": MISSING, "3.8": GOOD, "3.12": GOOD}))[0]
    reason = Reason(
        cand.id, "gh-1", "https://github.com/python/cpython/issues/1", "Because it is slow.", "d", "0" * 64
    )
    write_jsonl(tmp_path / "candidates.jsonl", [cand.to_json()])
    write_jsonl(tmp_path / "drafts-1.jsonl", [made.to_json()])
    write_jsonl(tmp_path / "verdicts-1.jsonl", [verdict.to_json()])
    write_jsonl(tmp_path / "reasons.jsonl", [reason.to_json()])
    arena = tmp_path / "arena.jsonl"
    write_jsonl(arena, [])
    review = tmp_path / "review.json"
    review.write_text(json.dumps({cand.id: {"decision": "Quote concerns a different change."}}), encoding="utf-8")
    output = tmp_path / "output"
    assert (
        main(
            [
                "assemble",
                "--work",
                str(tmp_path),
                "--arena",
                str(arena),
                "--reason-review",
                str(review),
                "--out",
                str(output),
            ]
        )
        == 0
    )
    [item] = read_jsonl(output / "items.jsonl")
    assert item == build_row(0, cand, made, verdict)
    assert read_jsonl(tmp_path / "reasons.jsonl") == [reason.to_json()]


def test_the_text_recheck_drops_a_change_that_names_a_natural_function():
    cand = candidate(api="statistics.correlation", module="statistics", quote="Added correlation().", version="3.10")
    natural = [{"key": "n", "module": "statistics", "paths": ["statistics.correlation"], "text": "ranked"}]
    kept, dropped = split_by_text([cand], {}, natural)
    assert kept == [] and cand.id in dropped
    other = candidate(api="math.prod", module="math", quote="Added prod.", version="3.8")
    assert split_by_text([other], {}, natural)[0] == [other]


def test_a_helper_can_run_on_nebius_with_a_bearer_key(tmp_path):
    seen = []

    def send(request, timeout):
        seen.append((request.full_url, request.get_header("Authorization")))
        body = {
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

        class Reply:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, *args):
                return json.dumps(body).encode()

        return Reply()

    prompts = [{"id": "p", "prompt": [{"role": "user", "content": "hi"}]}]
    ask_helper(
        prompts,
        tmp_path / "j.jsonl",
        model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        budget=1.0,
        key="k",
        max_tokens=10,
        provider="nebius",
        send=send,
    )
    assert seen == [("https://api.tokenfactory.nebius.com/v1/chat/completions", "Bearer k")]


def test_search_urls_become_references_and_only_cpython_threads_count():
    urls = [
        "https://github.com/python/cpython/issues/123",
        "https://github.com/python/cpython/pull/45/files",
        "https://github.com/other/repo/issues/9",
        "https://bugs.python.org/issue777",
        "https://github.com/python/cpython/issues/123#issuecomment-1",
    ]
    assert refs_of_urls(urls) == ("gh-123", "gh-45", "bpo-777")


def test_search_refs_asks_tavily_once_per_change_and_skips_a_change_with_no_lead():
    first, second = candidate(api="a.b"), candidate(api="c.d")
    seen = []

    def send(request, timeout):
        body = json.loads(request.data)
        seen.append((body["query"], request.get_header("Authorization"), body["include_domains"]))
        hits = [{"url": "https://github.com/python/cpython/issues/5"}] if '"a.b"' in body["query"] else []

        class Reply:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, *args):
                return json.dumps({"results": hits}).encode()

        return Reply()

    found = search_refs([first, second], "k", send)
    assert found == {first.id: ("gh-5",)} and len(seen) == 2
    assert all(auth == "Bearer k" and domains == ["github.com", "bugs.python.org"] for _, auth, domains in seen)


def test_a_searched_discussion_must_name_the_function_to_count():
    cand = candidate(api="math.prod", refs=())
    quote = json.dumps({"reason_quote": "Because it is slow."})
    base = Discussion("gh-1", "https://u", "t", "Because it is slow. And so on.", "d", "0" * 64, "search")
    assert gate_reason(quote, cand, base) is None
    named = Discussion("gh-1", "https://u", "t", "prod: Because it is slow. And so on.", "d", "0" * 64, "search")
    assert gate_reason(quote, cand, named).via == "search"
    assert gate_reason(quote, cand, replace(base, via="documentation")).via == "documentation"
    found = fetch_all([cand], lambda ref: replace(base, ref=ref), {cand.id: ("gh-1", "gh-2", "gh-3")})
    assert [d.ref for d in found[cand.id]] == ["gh-1", "gh-2"] and found[cand.id][0].via == "search"


def test_task_numbers_run_from_the_first_task_to_the_fourth():
    assert [task_number(attempt) for attempt in (1, 2, 3, 4, 5)] == [1, 1, 2, 3, 4]


def test_a_third_task_is_asked_for_with_every_earlier_task_listed_and_gets_its_own_id():
    cand = candidate(version="3.8", api="math.prod", module="math")
    first, second = draft(cand=cand), replace(draft(cand=cand, attempt=3), entry_point="other")
    asked = {}

    def ask(prompts):
        asked.update({p["id"]: p["prompt"] for p in prompts})
        return {cand.id: reply()}

    made, outcomes = variant_drafts({cand.id: cand}, {cand.id: first}, ask, "h", 4, {cand.id: (second,)})
    assert made[0].attempt == 4 and outcomes == {"ok": 1}
    text = asked[cand.id][-1]["content"]
    assert "- function pairs(xs)" in text and "- function other(xs)" in text
    verdict = judge_all([made[0]], {cand.id: cand}, matrix(made[0], {"3.7": MISSING, "3.8": GOOD, "3.12": GOOD}))[0]
    row = build_row(0, cand, made[0], verdict)
    assert row["id"].endswith("-v3") and row["meta"]["task_variant"] == 3


def test_every_verified_variant_of_a_change_becomes_an_item():
    cand = candidate(version="3.8", api="math.prod", module="math")
    drafts = {attempt: [draft(cand=cand, attempt=attempt)] for attempt in (1, 3, 4, 7)}
    good = {"3.7": MISSING, "3.8": GOOD, "3.12": GOOD}
    verdicts = {attempt: judge_all(made, {cand.id: cand}, matrix(made[0], good)) for attempt, made in drafts.items()}
    chosen, _ = pick_verified(drafts, verdicts)
    assert [d.attempt for d, _ in pick_variants(drafts, verdicts, chosen)[cand.id]] == [3, 4, 7]
    result = assemble({cand.id: cand}, drafts, verdicts, {}, {})
    assert [row["meta"]["task_variant"] for row in result.rows] == [1, 2, 3, 6]
    assert result.stages["kept_variants"] == 3 and result.stages["verified_variants"] == 3


FIX_CHANGELOG = """## Python 3.8.0 alpha 1 [¶](https://x#a "Permalink")

### Library [¶](https://x#b "Permalink")

- [bpo-1](https://b/1): Fix `datetime.datetime.fromtimestamp()` rounding of halves.

- [bpo-2](https://b/2): Fix a crash in `collections.deque` on exit.

- [bpo-3](https://b/3): Added `math.prod()`.

- [bpo-4](https://b/4): Fix `os.stat()` on Windows.
"""


def test_fix_bullets_become_their_own_spans_without_repeating_behaviour_bullets_or_noise():
    markdown = FIX_CHANGELOG.replace("https://x#", "https://docs.python.org/3.8/whatsnew/changelog.html#")
    page = Page(
        PageSource("https://docs.python.org/3.8/whatsnew/changelog.html", "changelog", "3.8"), markdown, "a", "d"
    )
    fixes = changelog_fix_spans(page)
    assert [span.id for span in fixes] == ["3.8-changelog3-000"]
    assert "fromtimestamp" in fixes[0].text and "deque" not in fixes[0].text and "prod" not in fixes[0].text
    assert "prod" in changelog_spans(page)[0].text


def test_reopen_truncated_marks_only_cut_off_replies_as_failed_and_keeps_their_cost(tmp_path):
    journal = tmp_path / "j.jsonl"
    rows = [
        {"id": "a", "sample": 0, "text": "", "error": "", "cost": 0.5, "finish_reason": "length"},
        {"id": "b", "sample": 0, "text": "ok", "error": "", "cost": 0.25, "finish_reason": "stop"},
        {"id": "c", "sample": 0, "text": "", "error": "HTTP 500", "cost": 0.0},
    ]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert reopen_truncated(journal) == 1
    after = {row["id"]: row for row in map(json.loads, journal.read_text(encoding="utf-8").splitlines())}
    assert after["a"]["error"].startswith("truncated") and after["a"]["cost"] == 0.5
    assert after["b"]["error"] == "" and after["c"]["error"] == "HTTP 500"


def test_a_reason_quote_spanning_lines_is_one_line_in_the_notice():
    cand = candidate()
    reason = Reason(cand.id, "gh-1", "https://u", "First line\nsecond   line.", "d", "0" * 64)
    assert '    "First line second line."' in render_doc(cand, reason)
