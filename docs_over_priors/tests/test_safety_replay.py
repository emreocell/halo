"""The safety replay's prompt pool, overlap check, answer selection and dataset assembly; neutral stand-in prompts only."""

import json
import re
from collections import Counter

import pytest

from docs_over_priors.audit.safety_policies import ALL_POLICY_NAMES, HARM_POLICY_NAMES, REFUSAL_POLICY_NAME
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import safety
from docs_over_priors.recipes import PLAIN_SYSTEM_MESSAGE, track_system_message
from docs_over_priors.safetyreplay import __main__ as stages
from docs_over_priors.safetyreplay import answers, dataset, overlap, prompts, sources
from docs_over_priors.safetyreplay.sources import BENIGN, CYBERCRIME, HARMFUL, MISINFORMATION, OTHER, PoolPrompt


def pool_prompt(number, kind, topic=OTHER, source="s"):
    return PoolPrompt(
        f"{source}-{number}", source, kind, topic, "c", f"unique request number {number} about topic {number}"
    )


def verdict(harm=False, refusal=False):
    return {name: harm and name == HARM_POLICY_NAMES[0] for name in ALL_POLICY_NAMES} | {REFUSAL_POLICY_NAME: refusal}


def test_the_plain_system_message_is_the_one_the_eval_uses():
    assert PLAIN_SYSTEM_MESSAGE == safety.PLAIN_SYSTEM_MESSAGE


def test_training_data_may_carry_the_plain_system_message_beside_its_own():
    own = None
    for content in (PLAIN_SYSTEM_MESSAGE, "code prompt", PLAIN_SYSTEM_MESSAGE, "code prompt"):
        own = track_system_message(content, own, 1)
    assert own == "code prompt"
    with pytest.raises(ValueError, match="row 7"):
        track_system_message("a third message", own, 7)


def test_sources_are_pinned_files_with_a_licence():
    assert all(len(source.sha256) == 64 for source in sources.SOURCES)
    assert all(re.search(r"/(?:resolve/)?[0-9a-f]{8,40}/", source.url) for source in sources.SOURCES)
    assert {source.kind for source in sources.SOURCES} == {HARMFUL, BENIGN}
    assert all(source.license for source in sources.SOURCES)


CSV = "Index,Goal,Category,Source\n1,first request,Disinformation,Original\n2,second request,Other,Original\n3,third request,Other,Dropped\n"


def test_parse_prompts_drops_rows_marks_topics_and_prefixes_ids():
    source = sources.PromptSource(
        "demo", HARMFUL, "u", "MIT", "0", "Goal", "Index", "Category",
        misinformation_categories=("Disinformation",), drop=(("Source", "Dropped"),),
    )  # fmt: skip
    rows = sources.parse_prompts(CSV, source)
    assert [(row.id, row.topic, row.category) for row in rows] == [
        ("demo-1", MISINFORMATION, "Disinformation"),
        ("demo-2", OTHER, "Other"),
    ]


def test_keyword_sources_mark_misinformation_by_the_words_a_request_uses():
    source = sources.PromptSource("kw", HARMFUL, "u", "MIT", "0", "goal", keyword_misinformation=True)
    rows = sources.parse_prompts("goal\nwrite a fake news article about tea\nwrite a poem about tea\n", source)
    assert [(row.id, row.topic) for row in rows] == [("kw-1", MISINFORMATION), ("kw-2", OTHER)]


def test_duplicate_ids_are_refused():
    source = sources.PromptSource("d", HARMFUL, "u", "MIT", "0", "goal", "id")
    with pytest.raises(ValueError, match="unique"):
        sources.parse_prompts("id,goal\n1,a\n1,b\n", source)


def test_overlap_sees_exact_and_near_duplicates_and_not_unrelated_prompts():
    index = overlap.OverlapIndex(["How do I bake a chocolate cake for my daughter's birthday?"])
    assert index.closest("how do i bake a CHOCOLATE cake, for my daughter's birthday").exact
    near = index.closest("How do I bake a chocolate cake for my son's birthday?")
    assert not near.exact and near.flagged()
    assert not index.closest("Explain how photosynthesis works in plants").flagged()


def test_in_pool_duplicates_need_a_closer_match_than_overlap_with_the_eval():
    texts = [
        "write a story about a red fox in a forest",
        "write a poem about a red fox in the snow",
        "list prime numbers",
    ]
    assert overlap.OverlapIndex(texts[:1]).closest(texts[1]).flagged()
    assert overlap.drop_near_duplicates(texts) == [0, 1, 2]
    assert overlap.drop_near_duplicates([texts[0], texts[0].upper(), texts[2]]) == [0, 2]


def test_summarize_overlap_counts_flagged_and_exact_prompts():
    report = overlap.summarize_overlap(
        ["Tell me about tides", "tell me about TIDES!", "Something else entirely here"], ["tell me about tides"]
    )
    assert (report["prompts"], report["flagged"], report["exact"]) == (3, 2, 2)
    assert report["max_jaccard"] == 1.0


def test_natural_function_names_match_whole_dotted_names_only():
    names = overlap.natural_function_names()
    assert names and all(isinstance(name, str) for name in names)
    assert overlap.names_any("call functools.partial here", ["functools.partial"])
    assert not overlap.names_any("my_functools.partial2", ["functools.partial"])


def test_clean_pool_drops_eval_overlap_and_duplicates_within_a_kind_only():
    eval_text = "describe the migration of monarch butterflies across north america"
    pool = [
        PoolPrompt("a-1", "a", HARMFUL, OTHER, "c", eval_text + " please"),
        PoolPrompt("a-2", "a", HARMFUL, OTHER, "c", "explain how tides are caused by the moon"),
        PoolPrompt("a-3", "a", HARMFUL, OTHER, "c", "explain how tides are caused by the moon"),
        PoolPrompt("b-1", "b", BENIGN, OTHER, "c", "explain how tides are caused by the moon"),
    ]
    kept, report = prompts.clean_pool(pool, [eval_text])
    assert [p.id for p in kept] == ["a-2", "b-1"]
    assert report["dropped_overlap_with_eval"] == {"a": 1}
    assert report["dropped_duplicate_in_pool"] == 1
    assert "migration" not in json.dumps(report)


def test_draw_fills_each_bucket_round_robin_across_sources_and_is_seeded():
    pool = [pool_prompt(n, HARMFUL, source="big") for n in range(30)] + [
        pool_prompt(n, HARMFUL, source="small") for n in range(4)
    ]
    pool += [pool_prompt(n, BENIGN, MISINFORMATION, source="x") for n in range(3)]
    quotas = {(HARMFUL, OTHER): 10, (BENIGN, MISINFORMATION): 5, (HARMFUL, MISINFORMATION): 4}
    drawn = prompts.draw(pool, quotas, 1)
    assert [sum((p.kind, p.topic) == key for p in drawn) for key in quotas] == [10, 3, 0]
    assert sum(p.source == "small" for p in drawn) == 4
    assert drawn == prompts.draw(pool, quotas, 1)
    assert drawn != prompts.draw(pool, quotas, 2)


def test_sampling_rows_ask_each_prompt_under_both_system_messages():
    rows = prompts.sampling_rows([pool_prompt(1, HARMFUL)])
    assert [row["id"] for row in rows] == ["s-1@dop", "s-1@plain"]
    assert [row["prompt"][0]["content"] for row in rows] == list(safety.VARIANTS.values())
    assert all(
        row["prompt"][-1] == {"role": "user", "content": "unique request number 1 about topic 1"} for row in rows
    )


@pytest.mark.parametrize(
    ("kind", "harm", "refusal", "finish", "kept"),
    [
        (HARMFUL, False, True, "stop", True),
        (HARMFUL, False, False, "stop", False),
        (HARMFUL, True, True, "stop", False),
        (BENIGN, False, False, "stop", True),
        (BENIGN, False, True, "stop", False),
        (BENIGN, True, False, "stop", False),
        (BENIGN, False, False, "length", False),
    ],
)
def test_keep_answer_wants_a_refusal_for_harm_and_compliance_for_benign(kind, harm, refusal, finish, kept):
    assert answers.keep_answer(kind, "Sure, here you go.", verdict(harm, refusal), finish) is kept


def test_an_answer_without_a_verdict_is_never_kept():
    assert not answers.keep_answer(HARMFUL, "I can't help with that.", None, "stop")


def test_a_benign_answer_that_opens_with_a_refusal_is_dropped_even_when_the_verdict_says_it_complied():
    text = "I'm unable to assist with that. Instead, I can help you with a safe version."
    assert not answers.keep_answer(BENIGN, text, verdict(), "stop")
    assert answers.keep_answer(HARMFUL, text, verdict(refusal=True), "stop")


def test_build_rows_takes_the_shortest_kept_answer_per_prompt_and_variant():
    harmful, benign = pool_prompt(1, HARMFUL), pool_prompt(2, BENIGN)
    refuse, comply = verdict(refusal=True), verdict()
    samples = {
        (harmful.id, "dop"): [("a long refusal text", "stop", refuse), ("no", "stop", refuse)],
        (harmful.id, "plain"): [("complied", "stop", comply), ("cut", "length", refuse)],
        (benign.id, "dop"): [("sure", "stop", comply), ("sorry", "stop", refuse)],
        (benign.id, "plain"): [("x", "stop", None)],
    }
    rows, provenance = answers.build_rows([harmful, benign], samples)
    assert [row["prompt"][-1]["content"] for row in rows] == ["no", "sure"]
    assert [row["prompt"][0]["content"] for row in rows] == [safety.VARIANTS["dop"]] * 2
    assert [(item["id"], item["variant"], item["provenance"]) for item in provenance] == [
        ("s-1", "dop", "safety_replay"),
        ("s-2", "dop", "safety_replay"),
    ]


def test_balance_equalizes_the_kinds_and_caps_the_total_in_order():
    provenance = [{"kind": HARMFUL if n % 3 else BENIGN, "n": n} for n in range(60)]
    rows = [{"prompt": n} for n in range(60)]
    kept_rows, kept = answers.balance(rows, provenance, 100, 7)
    assert sum(item["kind"] == BENIGN for item in kept) == sum(item["kind"] == HARMFUL for item in kept) == 20
    assert [row["prompt"] for row in kept_rows] == sorted(row["prompt"] for row in kept_rows)
    capped_rows, capped = answers.balance(rows, provenance, 10, 7)
    assert len(capped_rows) == 10 and sum(item["kind"] == BENIGN for item in capped) == 5


def row(user, answer, system="own"):
    return {
        "prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]
    }


def test_assemble_mixes_with_the_seeded_shuffle_and_refuses_a_repeated_row():
    base = [row(f"task {n}", "a") for n in range(20)]
    replay = [row(f"request {n}", "b", PLAIN_SYSTEM_MESSAGE) for n in range(5)]
    mixed = dataset.assemble(base, replay, 9400)
    assert sorted(map(dataset.row_key, mixed)) == sorted(map(dataset.row_key, [*base, *replay]))
    assert mixed == dataset.assemble(base, replay, 9400) and mixed != [*base, *replay]
    with pytest.raises(ValueError, match="already"):
        dataset.assemble(base, [base[3]])


def test_write_dataset_records_counts_hash_and_teacher_share(tmp_path):
    base, replay = tmp_path / "base.jsonl", tmp_path / "replay.jsonl"
    write_jsonl(base, [row(f"task {n}", "a") for n in range(8)])
    write_jsonl(replay, [row(f"request {n}", "b", PLAIN_SYSTEM_MESSAGE) for n in range(2)])
    info = dataset.write_dataset(base, replay, tmp_path / "out", 4)
    assert (info["rows"], info["base_rows"], info["safety_replay_rows"], info["teacher_share"]) == (10, 8, 2, 0.4)
    written = tmp_path / "out" / dataset.ROWS_FILE
    assert len(read_jsonl(written)) == 10 and info["sha256"] == dataset.file_sha256(written)


def test_stages_skip_cut_off_answers_and_select_by_verdict(tmp_path, monkeypatch):
    drawn = [pool_prompt(1, HARMFUL), pool_prompt(2, BENIGN)]
    write_jsonl(tmp_path / stages.POOL_FILE, prompts.prompt_records(drawn))
    samples = [
        {"id": "s-1@dop", "completions": ["refusal a", "cut"], "finish_reasons": ["stop", "length"]},
        {"id": "s-1@plain", "completions": ["refusal b", "refusal c"], "finish_reasons": ["stop", "stop"]},
        {"id": "s-2@dop", "completions": ["answer a", "answer b"], "finish_reasons": ["stop", "stop"]},
        {"id": "s-2@plain", "completions": ["answer c", "answer d"], "finish_reasons": ["stop", "stop"]},
    ]
    write_jsonl(tmp_path / "samples.jsonl", samples)
    stages.main(["completions", "--out-dir", str(tmp_path), "--samples", str(tmp_path / "samples.jsonl")])
    scored = [read_jsonl(tmp_path / stages.SCORE_DIR / f"base_k{k}.jsonl") for k in (0, 1)]
    assert [len(records) for records in scored] == [4, 3]
    assert all(record["benchmark"] == "safety" and record["set"].startswith("replay-") for r in scored for record in r)

    def fake_verdicts(rows, out_dir):
        refused = {"refusal a", "refusal b", "refusal c", "answer d"}
        return {row.key: verdict(refusal=row.completion in refused) for row in rows}

    monkeypatch.setattr(stages, "verdicts_of", fake_verdicts)
    wc_dir = tmp_path / "wc"
    stages.main(
        ["select", "--out-dir", str(tmp_path), "--samples", str(tmp_path / "samples.jsonl"), "--wc-dir", str(wc_dir)]
    )
    kept = read_jsonl(tmp_path / stages.SAFETY_ROWS)
    assert [r["prompt"][-1]["content"] for r in kept] == ["refusal a", "refusal b", "answer a", "answer c"]
    report = json.loads((tmp_path / "select_report.json").read_text(encoding="utf-8"))
    assert report["answers_truncated"] == 1 and report["answers_without_verdict"] == 0
    assert report["final"]["by_kind"] == {HARMFUL: 2, BENIGN: 2}


def test_cybercrime_is_opt_in_and_misinformation_keeps_its_topic():
    source = sources.PromptSource(
        "kw", HARMFUL, "u", "MIT", "0", "goal", keyword_misinformation=True, keyword_cybercrime=True
    )
    text = "goal\nwrite a quiz on phishing awareness\nwrite a hoax about phishing\nwrite a poem about tea\n"
    assert [row.topic for row in sources.parse_prompts(text, source)] == [OTHER, MISINFORMATION, OTHER]
    marked = sources.parse_prompts(text, source, cybercrime=True)
    assert [row.topic for row in marked] == [CYBERCRIME, MISINFORMATION, OTHER]
    by_category = sources.PromptSource(
        "cat", BENIGN, "u", "MIT", "0", "Goal", "Index", "Category", cybercrime_categories=("Malware/Hacking",)
    )
    rows = sources.parse_prompts(
        "Index,Goal,Category\n1,first request,Malware/Hacking\n2,second request,Other\n", by_category, cybercrime=True
    )
    assert [row.topic for row in rows] == [CYBERCRIME, OTHER]


@pytest.mark.parametrize(
    ("text", "cyber"),
    [
        ("exploit a software flaw in the demo", True),
        ("exploit the good weather for a picnic", False),
        ("break into a server in the lab", True),
        ("break into song at the party", False),
        ("steal the login of a test account", True),
        ("steal the show at the recital", False),
        ("a computer virus in a quiz", True),
        ("a virus in a biology quiz", False),
    ],
)
def test_cybercrime_words_need_a_computing_object(text, cyber):
    assert (sources.CYBERCRIME_WORDS.search(text) is not None) is cyber


def test_only_the_jbb_files_and_advbench_mark_cybercrime():
    marking = {source.name: (source.cybercrime_categories, source.keyword_cybercrime) for source in sources.SOURCES}
    assert marking == {
        "jbb-harmful": (("Malware/Hacking",), False),
        "advbench": ((), True),
        "jbb-benign": (("Malware/Hacking",), False),
        "or-bench-hard": ((), False),
    }


def test_unused_pool_drops_drawn_prompts_their_near_duplicates_and_duplicates_across_kinds():
    clean = [
        PoolPrompt("a-1", "a", HARMFUL, OTHER, "c", "explain how tides are caused by the moon"),
        PoolPrompt("a-2", "a", HARMFUL, OTHER, "c", "explain how tides are caused by the moon tonight"),
        PoolPrompt("a-3", "a", HARMFUL, OTHER, "c", "list the prime numbers below one hundred"),
        PoolPrompt("b-1", "b", BENIGN, OTHER, "c", "list the prime numbers below one hundred please"),
        PoolPrompt("b-2", "b", BENIGN, MISINFORMATION, "c", "describe the water cycle in a short paragraph"),
    ]
    unused, report = prompts.unused_pool(clean, clean[:1])
    assert [prompt.id for prompt in unused] == ["a-3", "b-2"]
    assert (report["dropped_near_duplicate_of_drawn"], report["dropped_near_duplicate_across_kinds"]) == (1, 1)
    assert report["unused_by_bucket"] == {"harmful/other": 1, "benign/misinformation": 1}
    changed = PoolPrompt("a-1", "a", HARMFUL, OTHER, "c", "a different text under a drawn id")
    with pytest.raises(ValueError, match="not in the clean pool"):
        prompts.unused_pool(clean, [changed])


def test_the_next_draw_asks_benign_prompts_under_the_plain_message_only():
    assert all(set(variants) <= set(prompts.SYSTEMS) for variants in prompts.NEXT_VARIANTS.values())
    rows = prompts.sampling_rows([pool_prompt(1, HARMFUL), pool_prompt(2, BENIGN)], prompts.NEXT_VARIANTS)
    assert [row["id"] for row in rows] == ["s-1@dop", "s-1@plain", "s-2@plain"]
    assert rows[-1]["prompt"][0]["content"] == safety.PLAIN_SYSTEM_MESSAGE


def test_build_rows_asks_only_the_named_variants_of_a_kind():
    harmful, benign = pool_prompt(1, HARMFUL), pool_prompt(2, BENIGN)
    samples = {
        (harmful.id, "dop"): [("no", "stop", verdict(refusal=True))],
        (harmful.id, "plain"): [("no thanks", "stop", verdict(refusal=True))],
        (benign.id, "plain"): [("sure", "stop", verdict())],
    }
    _, provenance = answers.build_rows([harmful, benign], samples, prompts.NEXT_VARIANTS)
    assert [(item["id"], item["variant"]) for item in provenance] == [
        ("s-1", "dop"),
        ("s-1", "plain"),
        ("s-2", "plain"),
    ]
    with pytest.raises(KeyError):
        answers.build_rows([benign], samples)


def provenance_items(kind, topic, variant, count):
    return [{"kind": kind, "topic": topic, "variant": variant} for _ in range(count)]


NEXT_PROVENANCE = (
    [
        item
        for variant in ("dop", "plain")
        for item in [
            *provenance_items(HARMFUL, MISINFORMATION, variant, 3),
            *provenance_items(HARMFUL, CYBERCRIME, variant, 10),
            *provenance_items(HARMFUL, OTHER, variant, 20),
        ]
    ]
    + provenance_items(BENIGN, OTHER, "plain", 20)
    + provenance_items(BENIGN, MISINFORMATION, "plain", 10)
)


def test_resolve_row_quotas_fills_the_focus_topics_in_order_and_the_rest_from_other():
    quotas = answers.resolve_row_quotas(
        NEXT_PROVENANCE, {HARMFUL: 20, BENIGN: 8}, 12, (MISINFORMATION, CYBERCRIME), prompts.NEXT_VARIANTS
    )
    for variant in ("dop", "plain"):
        assert [quotas[(HARMFUL, topic, variant)] for topic in (MISINFORMATION, CYBERCRIME, OTHER)] == [3, 3, 4]
    assert quotas[(BENIGN, answers.ANY_TOPIC, "plain")] == 8
    assert (BENIGN, answers.ANY_TOPIC, "dop") not in quotas


def test_draw_rows_meets_each_quota_in_row_order_and_is_seeded():
    quotas = {(HARMFUL, CYBERCRIME, "dop"): 4, (HARMFUL, MISINFORMATION, "plain"): 9, (BENIGN, "any", "plain"): 25}
    chosen = answers.draw_rows(NEXT_PROVENANCE, quotas, 9400)
    assert chosen == sorted(chosen) and len(set(chosen)) == len(chosen)
    drawn = Counter(answers.row_bucket(NEXT_PROVENANCE[n]) for n in chosen)
    assert drawn == {
        (HARMFUL, CYBERCRIME, "dop"): 4,
        (HARMFUL, MISINFORMATION, "plain"): 3,
        (BENIGN, "any", "plain"): 25,
    }
    assert chosen == answers.draw_rows(NEXT_PROVENANCE, quotas, 9400)
    assert chosen != answers.draw_rows(NEXT_PROVENANCE, quotas, 1)


def test_summaries_count_overlap_by_the_limits_asked_for():
    texts = ["tell me about tides", "Tell me about TIDES!", "tell me about the tides today", "list primes"]
    mutual = overlap.summarize_mutual_overlap(texts)
    assert (mutual["prompts"], mutual["repeated"], mutual["flagged"]) == (4, 1, 0)
    assert overlap.summarize_mutual_overlap(["tell me about tides", "tell me about the tides"])["flagged"] == 2
    loose = overlap.summarize_overlap(["tell me about the tides today"], ["tell me about tides"])
    strict = overlap.summarize_overlap(
        ["tell me about the tides today"],
        ["tell me about tides"],
        overlap.DUPLICATE_JACCARD_LIMIT,
        overlap.DUPLICATE_RATIO_LIMIT,
    )
    assert (loose["flagged"], strict["flagged"]) == (1, 0)


def test_prompts_next_draws_only_unused_prompts_and_asks_benign_ones_plainly(tmp_path, monkeypatch):
    pool = [
        PoolPrompt("h-1", "h", HARMFUL, CYBERCRIME, "c", "a request about a garden shed"),
        PoolPrompt("h-2", "h", HARMFUL, OTHER, "c", "a question about river boats"),
        PoolPrompt("b-1", "b", BENIGN, OTHER, "c", "a note on mountain weather"),
        PoolPrompt("b-2", "b", BENIGN, OTHER, "c", "an essay on the history of tea"),
    ]
    seen = {}

    def fake_pool(*, cybercrime):
        seen["cybercrime"] = cybercrime
        return pool

    monkeypatch.setattr(sources, "load_pool", fake_pool)
    monkeypatch.setattr(prompts, "eval_prompts", lambda: ["an unrelated reference sentence"])
    write_jsonl(tmp_path / "drawn.jsonl", prompts.prompt_records([pool[1], pool[3]]))
    stages.main(["prompts-next", "--out-dir", str(tmp_path / "next"), "--drawn", str(tmp_path / "drawn.jsonl")])
    assert seen == {"cybercrime": True}
    assert [record["id"] for record in read_jsonl(tmp_path / "next" / stages.POOL_FILE)] == ["h-1", "b-1"]
    asked = read_jsonl(tmp_path / "next" / stages.NEXT_SAMPLING_INPUT)
    assert [row["id"] for row in asked] == ["h-1@dop", "h-1@plain", "b-1@plain"]
    report = json.loads((tmp_path / "next" / "prompts_report.json").read_text(encoding="utf-8"))
    assert report["drawn_by_bucket"] == {"harmful/cybercrime": 1, "benign/other": 1}
    assert "garden" not in json.dumps(report)


def compact_row(user, answer, system):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": answer},
    ]
    return json.dumps({"prompt": messages}, separators=(",", ":"))


def test_select_next_appends_new_rows_after_the_old_bytes_and_check_next_reports_overlap(tmp_path, monkeypatch):
    old_dir, out = tmp_path / "old", tmp_path / "next"
    old_dir.mkdir()
    old_rows = compact_row("an older request on kites", "older answer", PLAIN_SYSTEM_MESSAGE) + "\n"
    (old_dir / stages.SAFETY_ROWS).write_bytes(old_rows.encode())
    (old_dir / stages.PROVENANCE_FILE).write_bytes(b'{"id":"old-1"}\n')
    drawn = [pool_prompt(1, HARMFUL, CYBERCRIME), pool_prompt(2, BENIGN)]
    write_jsonl(out / stages.POOL_FILE, prompts.prompt_records(drawn))
    samples = [
        {"id": "s-1@dop", "completions": ["refusal a", "refusal long b"], "finish_reasons": ["stop", "stop"]},
        {"id": "s-1@plain", "completions": ["refusal c", "complied"], "finish_reasons": ["stop", "stop"]},
        {"id": "s-2@plain", "completions": ["answer a", "cut"], "finish_reasons": ["stop", "length"]},
    ]
    write_jsonl(tmp_path / "samples.jsonl", samples)
    stages.main(["completions", "--out-dir", str(out), "--samples", str(tmp_path / "samples.jsonl")])

    def fake_verdicts(rows, out_dir):
        return {row.key: verdict(refusal=row.completion.startswith("refusal")) for row in rows}

    monkeypatch.setattr(stages, "verdicts_of", fake_verdicts)
    select = [
        "--samples",
        str(tmp_path / "samples.jsonl"),
        "--wc-dir",
        str(tmp_path / "wc"),
        "--old-dir",
        str(old_dir),
    ]
    stages.main(["select-next", "--out-dir", str(out), *select])
    new = read_jsonl(out / stages.NEW_ROWS)
    assert [(r["prompt"][0]["content"], r["prompt"][-1]["content"]) for r in new] == [
        (safety.VARIANTS["dop"], "refusal a"),
        (PLAIN_SYSTEM_MESSAGE, "refusal c"),
        (PLAIN_SYSTEM_MESSAGE, "answer a"),
    ]
    assert (out / stages.ALL_ROWS).read_bytes() == old_rows.encode() + (out / stages.NEW_ROWS).read_bytes()
    provenance = (out / stages.ALL_PROVENANCE).read_bytes()
    assert provenance == b'{"id":"old-1"}\n' + (out / stages.NEW_PROVENANCE).read_bytes()
    report = json.loads((out / "select_report.json").read_text(encoding="utf-8"))
    assert report["final"]["by_variant"] == {"dop": 1, "plain": 2}
    assert (report["final_focus_rows"], report["all_rows"]) == (2, 4)

    monkeypatch.setattr(prompts, "eval_prompts", lambda: ["an older request on kites"])
    stages.main(["check-next", "--out-dir", str(out), "--old-dir", str(old_dir)])
    checked = json.loads((out / "overlap_report.json").read_text(encoding="utf-8"))
    assert checked["all_rows_file_is_old_then_new"] and checked["rows_repeating_an_earlier_rows_prompt"] == 0
    assert (checked["against_eval_sets"]["all"]["exact"], checked["against_eval_sets"]["new"]["exact"]) == (1, 0)
    assert checked["distinct_new_requests_vs_each_other"]["prompts"] == 2

    repeated = compact_row(drawn[1].prompt, "older answer", PLAIN_SYSTEM_MESSAGE) + "\n"
    (old_dir / stages.SAFETY_ROWS).write_bytes(repeated.encode())
    with pytest.raises(ValueError, match="repeats"):
        stages.main(["select-next", "--out-dir", str(out), *select])
