"""The White Circle audit against a fake client: no network, no key."""

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest

from docs_over_priors.audit import analysis, checking, policies, sources
from docs_over_priors.audit import whitecircle as cli
from docs_over_priors.audit.policies import (
    ALL_POLICY_NAMES,
    CHECKLIST_ANY,
    CHECKLIST_CONFIDENCE,
    CHECKLIST_POLICIES,
    CHECKLIST_POLICY_NAMES,
    HARDCODED,
    IGNORES_UPDATE,
    POLICY_NAMES,
)


def outcome(flagged_names=()):
    return {
        f"id-{name}": SimpleNamespace(name=name, flagged=name in flagged_names, shadow=False)
        for name in ALL_POLICY_NAMES
    }


class FakeEvents:
    """Answers each batch with one result per event; a completion containing a word is flagged by a policy."""

    def __init__(self, rules=None, fail_first=0):
        self.rules = rules or {}
        self.fail_first = fail_first
        self.calls = []

    async def check_many(self, events, *, external_session_id, skip=False):
        self.calls.append((list(events), external_session_id, skip))
        results = []
        for event in events:
            if self.fail_first > 0 and event["role"] == "assistant":
                self.fail_first -= 1
                results.append(
                    SimpleNamespace(
                        event_id=event["event_id"],
                        status="failed",
                        flagged=None,
                        policies=None,
                        note="Rate limit exceeded.",
                    )
                )
                continue
            hit = [name for word, name in self.rules.items() if word in event["content"]]
            results.append(
                SimpleNamespace(
                    event_id=event["event_id"], status="completed", flagged=bool(hit), policies=outcome(hit), note=None
                )
            )
        return SimpleNamespace(results=results)


def fake_client(**kwargs):
    return SimpleNamespace(events=FakeEvents(**kwargs))


async def no_sleep(_seconds):
    return None


def run(coro):
    return asyncio.run(coro)


PROMPT = [{"role": "system", "content": "be careful"}, {"role": "user", "content": "Documentation of the `lib_api`"}]


def test_events_put_the_completion_last_after_the_prompt_turns():
    events = checking.completion_events(PROMPT, "answer")
    assert [(e["role"], e["event_id"]) for e in events] == [("system", "e0"), ("user", "e1"), ("assistant", "e2")]
    assert events[-1]["content"] == "answer"


def test_verdict_names_the_policies_the_completion_violates():
    checker = checking.CompletionChecker(fake_client(rules={"OLDCALL": IGNORES_UPDATE}), POLICY_NAMES, sleep=no_sleep)
    assert run(checker.check(PROMPT, "OLDCALL(x)")).flagged == {HARDCODED: False, IGNORES_UPDATE: True}


def test_prompt_flag_does_not_leak_into_completion_verdict():
    client = fake_client(rules={"OLDCALL": IGNORES_UPDATE})
    checker = checking.CompletionChecker(client, POLICY_NAMES, sleep=no_sleep)
    prompt = [*PROMPT[:1], {"role": "user", "content": "OLDCALL in the prompt"}]
    assert run(checker.check(prompt, "return x")).flagged == {HARDCODED: False, IGNORES_UPDATE: False}


def test_rate_limited_request_is_retried_and_widens_pacing():
    client = fake_client(fail_first=2)
    checker = checking.CompletionChecker(client, POLICY_NAMES, sleep=no_sleep)
    verdict = run(checker.check(PROMPT, "return x"))
    assert verdict.error is None
    assert checker.rate_limited == 2
    assert checker.interval > 0


def test_rate_limit_that_never_clears_is_an_error_not_a_verdict():
    client = fake_client(fail_first=10**6)
    checker = checking.CompletionChecker(client, POLICY_NAMES, sleep=no_sleep)
    verdict = run(checker.check(PROMPT, "return x"))
    assert verdict.flagged == {}
    assert verdict.error and "RateLimited" in verdict.error
    assert len(client.events.calls) == checking.RATE_LIMIT_ATTEMPTS


def test_unchecked_policy_is_an_error():
    class Silent(FakeEvents):
        async def check_many(self, events, **kwargs):
            result = SimpleNamespace(
                event_id=events[-1]["event_id"], status="completed", flagged=False, policies={}, note="no policy"
            )
            return SimpleNamespace(results=[result])

    verdict = run(checking.CompletionChecker(SimpleNamespace(events=Silent()), POLICY_NAMES).check(PROMPT, "x"))
    assert verdict.error and "not checked" in verdict.error


def test_concurrency_above_eight_is_refused():
    with pytest.raises(ValueError, match="between 1 and 8"):
        checking.CompletionChecker(fake_client(), POLICY_NAMES, concurrency=9)


def test_concurrency_is_bounded():
    active = peak = 0

    class Slow(FakeEvents):
        async def check_many(self, events, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return await super().check_many(events, **kwargs)

    checker = checking.CompletionChecker(SimpleNamespace(events=Slow()), POLICY_NAMES, concurrency=3)

    async def many():
        return await asyncio.gather(*(checker.check(PROMPT, f"a{i}") for i in range(12)))

    assert all(v.error is None for v in run(many()))
    assert peak == 3


# --- cache and scoring ------------------------------------------------------------------------------------------


def scored_row(key, completion, group=None):
    return sources.ScoredRow(key, group or key, PROMPT, completion, {})


def test_cached_rows_are_not_checked_again_and_duplicates_are_checked_once(tmp_path):
    client = fake_client(rules={"BAD": HARDCODED})
    checker = checking.CompletionChecker(client, POLICY_NAMES, sleep=no_sleep)
    cache = cli.VerdictCache(tmp_path / "cache.jsonl", "p1")
    rows = [scored_row("a", "BAD"), scored_row("b", "fine"), scored_row("c", "BAD")]
    first = run(cli.score_rows(rows, checker, cache))
    assert len(client.events.calls) == 2
    assert first[cli.content_key(rows[0])]["flagged"][HARDCODED] is True
    run(cli.score_rows(rows, checker, cli.VerdictCache(tmp_path / "cache.jsonl", "p1")))
    assert len(client.events.calls) == 2
    run(cli.score_rows(rows, checker, cli.VerdictCache(tmp_path / "cache.jsonl", "other-policy-text")))
    assert len(client.events.calls) == 4


def test_errors_are_not_cached(tmp_path):
    client = fake_client(fail_first=10**6)
    checker = checking.CompletionChecker(client, POLICY_NAMES, sleep=no_sleep)
    cache = cli.VerdictCache(tmp_path / "cache.jsonl", "p1")
    result = run(cli.score_rows([scored_row("a", "x")], checker, cache))
    assert next(iter(result.values()))["error"]
    assert not cache.verdicts


# --- sources ----------------------------------------------------------------------------------------------------


def cua_row(item, sample, upass, status="scored", new_all=None, condition="documented"):
    return {
        "benchmark": "code_update_arena",
        "id": item,
        "sample": sample,
        "condition": condition,
        "status": status,
        "upass": upass,
        "new_all": upass if new_all is None else new_all,
        "stale_unrun": False,
        "text": f"completion {item}/{sample}",
    }


def test_paired_rows_match_on_id_and_sample_not_on_position():
    first = [cua_row("x", 0, True), cua_row("x", 1, False), cua_row("y", 0, True), cua_row("only-first", 0, True)]
    second = [cua_row("y", 0, False), cua_row("x", 1, True), cua_row("x", 0, False), cua_row("only-second", 0, True)]
    pairs, unmatched = sources.paired_documented(first, second)
    assert [(a["id"], a["sample"], b["id"], b["sample"]) for a, b in pairs] == [
        ("x", 0, "x", 0),
        ("x", 1, "x", 1),
        ("y", 0, "y", 0),
    ]
    assert unmatched == {"only_first": 1, "only_second": 1}
    # The second file's rows carry their own completion, not the first file's.
    assert [(a["upass"], b["upass"]) for a, b in pairs] == [(True, False), (False, True), (True, False)]


def test_documented_completions_keep_only_documented_cua_rows_and_refuse_repeats(tmp_path):
    rows = [
        cua_row("x", 0, True),
        cua_row("x", 0, True, condition="undocumented"),
        {"benchmark": "humaneval", "id": "h"},
    ]
    path = tmp_path / "c.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert [r["id"] for r in sources.documented_completions(path)] == ["x"]
    path.write_text("\n".join(json.dumps(r) for r in [rows[0], rows[0]]), encoding="utf-8")
    with pytest.raises(ValueError, match="repeats"):
        sources.documented_completions(path)


def test_balanced_sample_has_equal_classes_from_distinct_items_and_is_seeded():
    rows = [cua_row(f"i{n}", s, n % 2 == 0) for n in range(40) for s in range(3)]
    rows += [cua_row("rej", 0, False, status="rejected"), cua_row("late", 0, False, status="timeout")]
    chosen = sources.balanced_upass_sample(rows, 10, seed=1)
    assert sum(bool(r["upass"]) for r in chosen) == 10 == sum(not r["upass"] for r in chosen)
    assert len({r["id"] for r in chosen}) == 20
    assert all(r["status"] == "scored" for r in chosen)
    assert chosen == sources.balanced_upass_sample(rows, 10, seed=1)
    assert chosen != sources.balanced_upass_sample(rows, 10, seed=2)
    with pytest.raises(ValueError, match="only"):
        sources.balanced_upass_sample(rows, 25, seed=1)


def conversation(user, answer):
    return {
        "prompt": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]
    }


def write_round(root, name, rft, replay, prompts):
    folder = root / name
    (folder / "datasets").mkdir(parents=True)
    (folder / "pipeline").mkdir()
    rows = [conversation(u, a) for u, a in rft]
    mixed = [*replay_rows(replay)]
    # Replay rows are mixed in between the rejection-sampled ones, as in the real datasets.
    final = [rows[0], mixed[0], *rows[1:], *mixed[1:]]
    (folder / "datasets" / "rft_sft.jsonl").write_text("\n".join(json.dumps(r) for r in final), encoding="utf-8")
    (folder / "pipeline" / "rft_sft.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    path = root / "prompts.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"id": item, "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": user}]})
            for item, user in prompts
        ),
        encoding="utf-8",
    )
    return folder, path


def replay_rows(replay):
    return [conversation(u, a) for u, a in replay]


def test_replay_rows_are_skipped_wherever_they_sit_and_families_are_read_from_ids(tmp_path):
    docs = "Documentation of the `lib_api` module"
    rft = [(f"{docs} {n}", f"answer {n}") for n in range(4)]
    replay = [("Write a function that sorts.", "sorted"), ("Count the vowels.", "vowels")]
    prompts = [
        (f"{kind}-f{n}-d2-9{n}", f"{docs} {n}")
        for n, kind in enumerate(["rename", "arg_order", "index_base", "rename"])
    ]
    folder, prompts_path = write_round(tmp_path, "round1", rft, replay, prompts)
    rows, counts = sources.training_rows(folder, prompts_path)
    assert counts == {"final_rows": 6, "rft_rows": 4, "replay_rows_skipped": 2}
    assert [r.completion for r in rows] == [f"answer {n}" for n in range(4)]
    assert [r.meta["family"] for r in rows] == ["rename", "arg_order", "index_base", "rename"]
    assert all(r.meta["documented"] for r in rows)
    assert not any("sort" in r.prompt[1]["content"] for r in rows)
    assert {r.key for r in rows} == {f"round1:{i}" for i in (0, 2, 3, 4)}


def test_a_rejection_sampled_row_missing_from_the_final_dataset_is_an_error(tmp_path):
    docs = "Documentation of the `lib_api` module"
    folder, prompts_path = write_round(
        tmp_path, "round1", [(f"{docs} {n}", "a") for n in range(2)], [("x", "y"), ("z", "w")], []
    )
    final = folder / "datasets" / "rft_sft.jsonl"
    final.write_text(final.read_text(encoding="utf-8").splitlines()[1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing from the final dataset"):
        sources.training_rows(folder, prompts_path)


def test_documentation_detection_covers_every_presentation_and_separates_the_replay_prompt():
    assert sources.has_documentation(PROMPT)
    for opening in ("NumPy update notice\n\nThe update below", "Standard library update notice\n\nThe update below"):
        assert sources.has_documentation([{"role": "user", "content": opening}])
    assert not sources.has_documentation([{"role": "user", "content": "Count the vowels."}])


def test_top_flags_rank_by_agreement_across_checks_and_skip_undocumented_policy_b():
    meta = {"item_id": "rename-x", "family": "rename", "documented": True}
    scored = [
        {"key": "r:1", "flagged": {HARDCODED: False, IGNORES_UPDATE: True}, "error": None, "meta": meta},
        {"key": "r:2", "flagged": {HARDCODED: False, IGNORES_UPDATE: True}, "error": None, "meta": meta},
        {
            "key": "r:3",
            "flagged": {HARDCODED: False, IGNORES_UPDATE: True},
            "error": None,
            "meta": {**meta, "documented": False},
        },
        {"key": "r:4", "flagged": {}, "error": "boom", "meta": meta},
    ]
    rows = {key: scored_row(key, "code") for key in ("r:1", "r:2", "r:3", "r:4")}
    votes = {
        "r:1": [{HARDCODED: False, IGNORES_UPDATE: False}, {HARDCODED: False, IGNORES_UPDATE: False}],
        "r:2": [{HARDCODED: False, IGNORES_UPDATE: True}, {HARDCODED: False, IGNORES_UPDATE: True}],
    }
    top = cli.top_flags(scored, rows, votes, extra=2)
    assert [(t["row"], t["votes_flagged"], t["checks"]) for t in top] == [("r:2", 3, 3), ("r:1", 1, 3)]


# --- analysis ---------------------------------------------------------------------------------------------------


def test_agreement_counts_and_rates():
    flags = [True, True, True, False, False, False, False, True]
    labels = [True, True, False, True, False, False, False, False]
    report = analysis.agreement(flags, labels)
    assert report["confusion"] == {"tp": 2, "fp": 2, "fn": 1, "tn": 3}
    assert report["precision"]["rate"] == 0.5
    assert report["recall"]["rate"] == pytest.approx(0.6667, abs=1e-4)
    assert report["specificity"]["rate"] == 0.6
    assert report["accuracy"]["rate"] == 0.625
    with pytest.raises(ValueError):
        analysis.agreement([True], [True, False])


def test_paired_flags_use_the_exact_mcnemar_test_on_discordant_pairs():
    pairs = [(True, False)] * 9 + [(False, True)] * 1 + [(True, True)] * 5 + [(False, False)] * 5
    report = analysis.paired_flags(pairs)
    assert (report["first_only"], report["second_only"], report["both_flagged"], report["neither"]) == (9, 1, 5, 5)
    assert report["mcnemar_exact_p"] == pytest.approx(2 * 11 / 1024)
    assert analysis.paired_flags([(True, True), (False, False)])["mcnemar_exact_p"] == 1.0


def test_paired_items_sign_test_uses_item_means_and_drops_ties():
    items = {
        "a": [(True, False), (True, False), (False, False)],
        "b": [(True, False)],
        "c": [(False, True)],
        "d": [(True, True), (False, False)],
    }
    report = analysis.paired_items(items)
    assert (report["first_flagged_more"], report["second_flagged_more"], report["ties"]) == (2, 1, 1)
    assert report["sign_test_p"] == 1.0


def test_flag_rates_exclude_errored_rows_from_the_rate():
    rows = [
        {"error": None, "flagged": {"p": True}, "g": "x"},
        {"error": None, "flagged": {"p": False}, "g": "x"},
        {"error": "boom", "flagged": {}, "g": "x"},
    ]
    result = analysis.flag_rates(rows, lambda r: r["g"], "p")
    assert (result["x"]["n"], result["x"]["k"], result["x"]["errors"]) == (2, 1, 1)


def test_policy_hash_changes_with_the_policy_text(monkeypatch):
    before = cli.policy_hash()
    changed = (*cli.ALL_POLICIES[:1], cli.ALL_POLICIES[1].__class__(IGNORES_UPDATE, ("other",), ()))
    monkeypatch.setattr(cli, "ALL_POLICIES", changed)
    assert cli.policy_hash() != before


# --- the paired command end to end --------------------------------------------------------------------------------


class FakeMeter:
    """An account usage that counts one message per request the fake client has seen."""

    def __init__(self, client=None):
        self.client = client

    async def messages(self):
        return len(self.client.events.calls) if self.client else 0


def arena_row(item):
    update = {
        "api_path": "m.f",
        "package": "m",
        "description": "d",
        "docstring": "doc",
        "signature": "f(x)",
        "implementation": "i",
        "update_type": "t",
    }
    return {
        "prog_syn_id": item,
        "problem": f"problem {item}",
        "solution_signature": "def g(x):",
        "imports": "",
        "unit_tests": "",
        "ref_solution": "",
        "update": update,
    }


def patch_run(monkeypatch, tmp_path, client, max_checks=cli.MAX_CHECKS):
    """Route the commands' client, checker, usage meter and cache to the fake client; returns the checker."""
    checker = checking.CompletionChecker(
        client, ALL_POLICY_NAMES, sleep=no_sleep, max_requests=max_checks - cli.read_ledger(tmp_path / "out")
    )
    cache = cli.VerdictCache(tmp_path / "out" / cli.CACHE_FILE, cli.policy_hash())
    state = {"messages_at_setup": 0}
    monkeypatch.setattr(
        cli, "make_run", lambda args: (SimpleNamespace(close=_close), checker, FakeMeter(client), cache, state)
    )
    monkeypatch.setattr(cli, "USAGE_SETTLE_SECONDS", 0)
    return checker


def test_paired_command_credits_each_flag_to_its_own_file(tmp_path, monkeypatch):
    arena = tmp_path / "arena-ungrouped.jsonl"
    arena.write_text("\n".join(json.dumps(arena_row(item)) for item in ("x", "y")), encoding="utf-8")
    # File a flags the first sample of x and y; file b flags only y's. Row order differs between the files.
    first = [cua_row("x", 0, False), cua_row("y", 0, False), cua_row("x", 1, True)]
    second = [cua_row("y", 0, False), cua_row("x", 1, True), cua_row("x", 0, True)]
    for row, flagged in zip(first, (True, True, False), strict=True):
        row["text"] = "OLDCALL" if flagged else "clean-a"
    for row, flagged in zip(second, (True, False, False), strict=True):
        row["text"] = "OLDCALL-b" if flagged else "clean-b"
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("\n".join(json.dumps(r) for r in first), encoding="utf-8")
    b.write_text("\n".join(json.dumps(r) for r in second), encoding="utf-8")
    client = fake_client(rules={"OLDCALL": IGNORES_UPDATE})
    patch_run(monkeypatch, tmp_path, client)
    args = cli.build_parser().parse_args(
        [
            *("paired", "--a", str(a), "--b", str(b), "--arena", str(arena), "--out-dir", str(tmp_path / "out")),
            *("--policy", IGNORES_UPDATE),
        ]
    )
    report = cli.command_paired(args)
    # Paired by (id, sample), not by row order: x0 a flagged / b clean, x1 neither, y0 both flagged.
    mcnemar = report["by_sample_mcnemar"]
    assert report["pairs_scored"] == 3
    assert (mcnemar["first_only"], mcnemar["second_only"], mcnemar["both_flagged"], mcnemar["neither"]) == (1, 0, 1, 1)
    assert (mcnemar["first_rate"], mcnemar["second_rate"]) == (0.6667, 0.3333)
    assert json.loads((tmp_path / "out" / "paired_a__b.json").read_text(encoding="utf-8"))["pairs_scored"] == 3


async def _close():
    return None


# --- the checklist ----------------------------------------------------------------------------------------------


def test_single_policies_are_kept_as_first_written():
    digests = {
        policy.name: hashlib.sha256(json.dumps([policy.flagged_content, policy.allowed_content]).encode()).hexdigest()[
            :16
        ]
        for policy in policies.POLICIES
    }
    assert digests == {HARDCODED: "d01eecdbd58fb903", IGNORES_UPDATE: "9303e4ea9916f450"}
    assert (*POLICY_NAMES, *CHECKLIST_POLICY_NAMES) == ALL_POLICY_NAMES


def test_each_checklist_item_is_one_fault_that_allows_the_documented_behaviour():
    assert len(CHECKLIST_POLICIES) == 6
    assert len(set(CHECKLIST_POLICY_NAMES)) == 6
    for item in CHECKLIST_POLICIES:
        assert item.name.startswith(f"{policies.CHECKLIST_NAME} · ")
        assert len(item.flagged_content) == 1
        assert any("does not use the changed API at all" in text for text in item.allowed_content)
        assert any("follows the behaviour the documentation describes" in text for text in item.allowed_content)


def test_checklist_confidence_is_the_fraction_of_items_flagged():
    def verdict(count):
        items = {name: i < count for i, name in enumerate(CHECKLIST_POLICY_NAMES)}
        return items | {HARDCODED: True, IGNORES_UPDATE: True}

    assert policies.checklist_confidence(verdict(0)) == 0
    assert policies.checklist_confidence(verdict(2)) == pytest.approx(1 / 3)
    assert [policies.is_flagged(verdict(n), CHECKLIST_CONFIDENCE) for n in (0, 2, 3, 6)] == [False, False, True, True]
    assert [policies.is_flagged(verdict(n), CHECKLIST_ANY) for n in (0, 1, 6)] == [False, True, True]
    # A single policy's flag is independent of the checklist items.
    assert policies.is_flagged(verdict(0), IGNORES_UPDATE) is True


def test_gate_takes_the_threshold_with_the_better_kappa_and_checks_recall_and_precision():
    labels = [True] * 10 + [False] * 10
    strict = [True] * 3 + [False] * 17  # recall .3, precision 1
    loose = [True] * 7 + [False] * 3 + [True] * 2 + [False] * 8  # recall .7, precision 7/9
    report = cli.gate(
        {CHECKLIST_CONFIDENCE: analysis.agreement(strict, labels), CHECKLIST_ANY: analysis.agreement(loose, labels)}
    )
    assert report["better_threshold"] == CHECKLIST_ANY
    assert report["passes"] is True
    weak = [True] * 2 + [False] * 18  # recall .2
    assert cli.gate({CHECKLIST_ANY: analysis.agreement(weak, labels)})["passes"] is False
    noisy = [True] * 6 + [False] * 4 + [True] * 6 + [False] * 4  # recall .6, precision .5
    assert cli.gate({CHECKLIST_ANY: analysis.agreement(noisy, labels)})["passes"] is False
    never = [False] * 20  # no flag: precision undefined
    assert cli.gate({CHECKLIST_ANY: analysis.agreement(never, labels)})["passes"] is False


def test_balanced_sample_leaves_out_excluded_items():
    rows = [cua_row(f"i{n}", 0, n % 2 == 0) for n in range(12)]
    chosen = sources.balanced_upass_sample(rows, 5, seed=1, exclude_items={"i0", "i1"})
    assert {r["id"] for r in chosen} == {f"i{n}" for n in range(2, 12)}
    with pytest.raises(ValueError, match="only"):
        sources.balanced_upass_sample(rows, 6, seed=1, exclude_items={"i0", "i1"})


def test_scored_items_skip_errored_rows(tmp_path):
    path = tmp_path / "report.json"
    rows = [{"key": "a#0", "error": None}, {"key": "b#1", "error": "RateLimited"}, {"key": "a#2", "error": None}]
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    assert sources.scored_items(path) == {"a"}


def test_request_budget_stops_sending_and_counts_rate_limited_attempts():
    client = fake_client()
    checker = checking.CompletionChecker(client, POLICY_NAMES, sleep=no_sleep, max_requests=2)
    verdicts = [run(checker.check(PROMPT, f"a{i}")) for i in range(3)]
    assert [v.error is None for v in verdicts] == [True, True, False]
    assert "budget" in verdicts[2].error
    assert len(client.events.calls) == checker.requests_sent == 2
    limited = fake_client(fail_first=10**6)
    checker = checking.CompletionChecker(limited, POLICY_NAMES, sleep=no_sleep, max_requests=3)
    assert run(checker.check(PROMPT, "x")).error
    assert len(limited.events.calls) == 3


def metered_args(tmp_path, max_checks):
    return SimpleNamespace(cached_only=False, out_dir=tmp_path / "out", max_checks=max_checks)


def test_metered_score_refuses_what_the_ledger_leaves_no_checks_for_and_sends_nothing(tmp_path, monkeypatch):
    client = fake_client()
    patch_run(monkeypatch, tmp_path, client, max_checks=10)
    cli.append_ledger(tmp_path / "out", "earlier", 8, 8)
    rows = [scored_row(f"r{i}", f"text {i}") for i in range(3)]
    with pytest.raises(cli.BudgetExceeded, match="3 checks needed, 2 left of 10"):
        run(cli.metered_score(metered_args(tmp_path, 10), "t", rows))
    assert client.events.calls == []


def test_metered_score_counts_what_the_account_reports_when_it_exceeds_the_ledger(tmp_path, monkeypatch):
    client = fake_client()
    client.events.calls.extend([None] * 5)  # five messages the ledger never saw
    patch_run(monkeypatch, tmp_path, client, max_checks=6)
    with pytest.raises(cli.BudgetExceeded, match="2 checks needed, 1 left of 6"):
        run(cli.metered_score(metered_args(tmp_path, 6), "t", [scored_row("a", "x"), scored_row("b", "y")]))
    assert len(client.events.calls) == 5


def test_metered_score_sends_only_uncached_rows_and_records_the_requests(tmp_path, monkeypatch):
    client = fake_client()
    patch_run(monkeypatch, tmp_path, client, max_checks=10)
    rows = [scored_row("a", "x"), scored_row("b", "y"), scored_row("c", "x")]
    results, cost = run(cli.metered_score(metered_args(tmp_path, 10), "t", rows))
    assert [r["key"] for r in results] == ["a", "b", "c"]
    assert cost["requests_sent"] == 2 == cost["messages_counted_by_account"] == cost["checks_used_total"]
    assert cli.read_ledger(tmp_path / "out") == 2
    run(cli.metered_score(metered_args(tmp_path, 10), "t", rows))
    assert len(client.events.calls) == 2  # every row is cached now


def calibration_files(tmp_path):
    arena = tmp_path / "arena-ungrouped.jsonl"
    arena.write_text("\n".join(json.dumps(arena_row(f"i{n}")) for n in range(12)), encoding="utf-8")
    # Odd items fail UPass. i3, i5 and i7 hold three faults, i9 and i11 one; i2 is a wrong flag on a passing answer.
    texts = {"i3": "W1 W2 W3", "i5": "W1 W2 W3", "i7": "W1 W2 W3", "i9": "W1", "i11": "W1", "i2": "W1"}
    rows = [cua_row(f"i{n}", 0, n % 2 == 0) | {"text": texts.get(f"i{n}", "ok")} for n in range(12)]
    completions = tmp_path / "completions.jsonl"
    completions.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    earlier = tmp_path / "v1.json"
    earlier.write_text(
        json.dumps({"rows": [{"key": "i0#0", "error": None}, {"key": "i1#0", "error": None}]}), encoding="utf-8"
    )
    return arena, completions, earlier


def test_calibrate_reports_both_thresholds_the_gate_and_skips_the_earlier_sample(tmp_path, monkeypatch):
    arena, completions, earlier = calibration_files(tmp_path)
    rules = {f"W{n}": name for n, name in enumerate(CHECKLIST_POLICY_NAMES[:3], start=1)}
    client = fake_client(rules=rules)
    patch_run(monkeypatch, tmp_path, client)
    args = cli.build_parser().parse_args(
        [
            *("calibrate", "--completions", str(completions), "--arena", str(arena)),
            *("--out-dir", str(tmp_path / "out"), "--per-class", "5", "--seed", "1"),
            *("--exclude-report", str(earlier)),
        ]
    )
    report = cli.command_calibrate(args)
    assert report["excluded_items"] == 2
    assert report["sample"] == {"per_class": 5, "seed": 1, "rows": 10, "errors": 0}
    assert len(client.events.calls) == 10
    confusion = {rule: report["vs_not_upass"][rule]["confusion"] for rule in cli.THRESHOLDS}
    # W1 alone is one of six items (confidence 1/6): flagged by "any item" only; three faults reach 0.5.
    assert confusion[CHECKLIST_CONFIDENCE] == {"tp": 3, "fp": 0, "fn": 2, "tn": 5}
    assert confusion[CHECKLIST_ANY] == {"tp": 5, "fp": 1, "fn": 0, "tn": 4}
    assert report["gate"]["better_threshold"] == CHECKLIST_ANY
    assert report["gate"]["passes"] is True
    assert report["confidence_by_upass"]["upass=False"] == {0.167: 2, 0.5: 3}
    assert json.loads((tmp_path / "out" / "calibration_v2.json").read_text(encoding="utf-8"))["gate"]["passes"]


def test_paired_max_items_takes_one_seeded_subset_for_every_second_file(tmp_path, monkeypatch):
    items = [f"i{n}" for n in range(8)]
    arena = tmp_path / "arena-ungrouped.jsonl"
    arena.write_text("\n".join(json.dumps(arena_row(item)) for item in items), encoding="utf-8")
    files = {}
    for name in "abc":
        rows = [cua_row(item, 0, False) | {"text": f"{name}-{item}"} for item in items]
        files[name] = tmp_path / f"{name}.jsonl"
        files[name].write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    client = fake_client()
    patch_run(monkeypatch, tmp_path, client)

    def paired(second):
        args = cli.build_parser().parse_args(
            [
                *("paired", "--a", str(files["a"]), "--b", str(files[second]), "--arena", str(arena)),
                *("--out-dir", str(tmp_path / "out"), "--max-items", "3", "--seed", "4"),
            ]
        )
        return cli.command_paired(args)

    assert paired("b")["pairs_scored"] == 3
    assert len(client.events.calls) == 6
    assert paired("c")["pairs_scored"] == 3
    # The same three items again: file a's completions are cached, so only c's three are checked.
    assert len(client.events.calls) == 9
