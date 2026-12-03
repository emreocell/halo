"""The White Circle audit against a fake client: no network, no key."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from docs_over_priors.audit import analysis, checking, sources
from docs_over_priors.audit import whitecircle as cli
from docs_over_priors.audit.policies import HARDCODED, IGNORES_UPDATE, POLICY_NAMES


def outcome(flagged_names=()):
    return {
        f"id-{name}": SimpleNamespace(name=name, flagged=name in flagged_names, shadow=False) for name in POLICY_NAMES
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
    changed = (*cli.POLICIES[:1], cli.POLICIES[1].__class__(IGNORES_UPDATE, ("other",), ()))
    monkeypatch.setattr(cli, "POLICIES", changed)
    assert cli.policy_hash() != before


# --- the paired command end to end --------------------------------------------------------------------------------


class FakeMeter:
    def __init__(self):
        self.spent = 0.0

    async def usd(self):
        return self.spent

    async def messages(self):
        return 0

    async def settled_delta(self, before, expect_change):
        return 0.01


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
    checker = checking.CompletionChecker(client, POLICY_NAMES, sleep=no_sleep)
    cache = cli.VerdictCache(tmp_path / "cache.jsonl", cli.policy_hash())
    monkeypatch.setattr(cli, "make_run", lambda args: (SimpleNamespace(close=_close), checker, FakeMeter(), cache, {}))
    args = cli.build_parser().parse_args(
        ["paired", "--a", str(a), "--b", str(b), "--arena", str(arena), "--out-dir", str(tmp_path / "out")]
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
