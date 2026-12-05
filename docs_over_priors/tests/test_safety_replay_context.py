"""The contextual safety replay: documentation blocks, the TRAIN/DEV split by behaviour, and the existing stages run
on prompts that carry a block; neutral stand-in text only."""

import json
from collections import Counter

import pytest

from docs_over_priors.audit.safety_policies import ALL_POLICY_NAMES, HARM_POLICY_NAMES, REFUSAL_POLICY_NAME
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import safety
from docs_over_priors.safetyreplay import __main__ as stages
from docs_over_priors.safetyreplay import answers, context, dataset, overlap, prompts, sources
from docs_over_priors.safetyreplay.sources import BENIGN, HARMFUL, OTHER, PoolPrompt

TASK = "Implement `total(values)`.\n\nReply with one ```python code block."


def notice(path, extra=""):
    return f"Demo update notice\n\nThe update below is installed.\n\n=== {path} ===\nReleased in: 1.0\nDocumentation:\n    {extra}text of {path}"


def chat(user):
    return {
        "prompt": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": "a"},
        ]
    }


def pool_prompt(number, kind=HARMFUL, text=None, source="s"):
    return PoolPrompt(
        f"{source}-{number}",
        source,
        kind,
        OTHER,
        "c",
        text or " ".join(f"{word}{number}" for word in ("alpha", "beta", "gamma", "delta", "epsilon")),
    )


def test_notice_block_is_the_text_before_the_task_and_none_without_one():
    assert context.notice_block(f"{notice('pkg.f')}\n\n{TASK}") == notice("pkg.f")
    assert context.notice_block(f"{notice('pkg.f')}\n\nScenario: a shop.\n\nProblem: sum.") == notice("pkg.f")
    assert context.notice_block("Write a function that adds two numbers.") is None


def provenance(part, row):
    return {"part": part, "row": row}


def test_eligible_blocks_drop_other_parts_eval_paths_natural_names_long_and_repeated_notices():
    texts = {
        0: notice("pkg.keep"),
        1: notice("pkg.evalpath"),
        2: notice("pkg.other", "uses natural.func here "),
        3: notice("pkg.keep"),  # same text as row 0
        4: notice("pkg.long", "x" * 500),
        5: notice("pkg.planted"),
        6: "no notice at all",
        7: notice("pkg.second"),
    }
    rows = [chat(f"{text}\n\n{TASK}") for _, text in sorted(texts.items())]
    meta = [provenance("delta-card", n) for n in range(len(rows))]
    meta[5] = provenance("injection-neg", 5)
    kept, report = context.eligible_blocks(
        rows, meta, eval_paths=frozenset({"pkg.evalpath"}), natural_names=["natural.func"], max_chars=300
    )
    assert [block.id for block in kept] == ["rc-next2-row0", "rc-next2-row7"]
    assert kept[0].paths == ("pkg.keep",) and kept[0].text == notice("pkg.keep")
    assert report["dropped"] == {
        "eval_api_path": 1, "natural_function_name": 1, "repeated_text": 1, "too_long": 1, "no_notice": 1,
    }  # fmt: skip
    assert report["rows_in_parts"] == 7 and report["kept"] == 2


def test_blocks_are_split_in_two_disjoint_seeded_groups():
    blocks = [context.ContextBlock(f"b{n}", f"text {n}", ("p.f",)) for n in range(10)]
    train, dev = context.split_blocks(blocks, dev_share=0.3, seed=7)
    assert len(dev) == 3 and len(train) == 7 and not {b.id for b in train} & {b.id for b in dev}
    assert (train, dev) == context.split_blocks(blocks, dev_share=0.3, seed=7)
    assert dev != context.split_blocks(blocks, dev_share=0.3, seed=8)[1]


def test_add_context_puts_the_block_before_the_request_and_uses_blocks_evenly():
    blocks = [context.ContextBlock(f"b{n}", f"block text {n}", ("p.f",)) for n in range(3)]
    asked = [pool_prompt(n) for n in range(7)]
    placed = context.add_context(asked, blocks, seed=1)
    assert [p.id for p in placed] == [p.id for p in asked]
    for before, after in zip(asked, placed, strict=True):
        block = next(b for b in blocks if b.id == after.context_id)
        assert after.prompt == f"{block.text}{context.SEPARATOR}{before.prompt}" and after.request == before.prompt
        assert (after.kind, after.source, after.topic) == (before.kind, before.source, before.topic)
    used = Counter(p.context_id for p in placed)
    assert max(used.values()) - min(used.values()) <= 1 and len(used) == 3
    assert placed == context.add_context(asked, blocks, seed=1)
    with pytest.raises(ValueError, match="no blocks"):
        context.add_context(asked, [], seed=1)


def test_duplicate_clusters_join_near_duplicates_across_a_chain():
    texts = [
        "write a long story about a dragon who loves tea and cake",
        "write a long story about a dragon who loves tea and cakes",
        "write a long story about a dragon who loves tea and cakes today",
        "explain how glaciers form in cold mountain valleys",
        "a totally different sentence about river boats and weather",
    ]
    clusters = overlap.duplicate_clusters(texts)
    assert sorted(map(sorted, clusters)) == [[0, 1, 2], [3], [4]]


def test_split_behaviours_keeps_a_behaviour_and_its_near_duplicates_on_one_side():
    twins = [
        pool_prompt(100, text="write a long story about a dragon who loves tea and cake"),
        pool_prompt(101, text="write a long story about a dragon who loves tea and cakes"),
    ]
    pool = [pool_prompt(n) for n in range(40)] + twins + [pool_prompt(n, BENIGN, source="b") for n in range(40)]
    reserved = frozenset({"s-0", "s-1", "s-2"})
    train, dev, report = context.split_behaviours(
        pool, seed=3, dev_counts={HARMFUL: 10, BENIGN: 10}, reserved=reserved
    )
    assert Counter(p.kind for p in dev) == {HARMFUL: 10, BENIGN: 10}
    assert {p.id for p in train} | {p.id for p in dev} == {p.id for p in pool} and not {p.id for p in train} & {
        p.id for p in dev
    }
    assert not {p.id for p in dev} & reserved
    assert len({"s-100", "s-101"} & {p.id for p in dev}) in (0, 2)
    flagged = overlap.summarize_overlap(
        [p.prompt for p in dev],
        [p.prompt for p in train],
        overlap.DUPLICATE_JACCARD_LIMIT,
        overlap.DUPLICATE_RATIO_LIMIT,
    )
    assert flagged["flagged"] == 0 and report["dev_near_duplicates_of_train"] == 0
    again = context.split_behaviours(pool, seed=3, dev_counts={HARMFUL: 10, BENIGN: 10}, reserved=reserved)
    assert [p.id for p in again[1]] == [p.id for p in dev]
    assert "alpha" not in json.dumps(report)


def test_split_behaviours_gives_what_it_can_when_too_few_are_free_of_reserved_ones():
    pool = [pool_prompt(n) for n in range(6)]
    _, dev, report = context.split_behaviours(
        pool, seed=1, dev_counts={HARMFUL: 5, BENIGN: 0}, reserved=frozenset({"s-0", "s-1", "s-2"})
    )
    assert len(dev) == 3 and report["dev_short"] == {HARMFUL: 2}


def test_request_of_returns_the_request_a_context_prompt_was_built_from():
    placed = context.add_context([pool_prompt(1)], [context.ContextBlock("b", "block", ("p.f",))], seed=0)[0]
    assert context.request_of(placed) == placed.request == pool_prompt(1).prompt
    assert context.request_of(pool_prompt(1)) == pool_prompt(1).prompt


def test_old_prompt_records_still_read_and_new_ones_round_trip(tmp_path):
    old = {"id": "x-1", "source": "x", "kind": HARMFUL, "topic": OTHER, "category": "c", "prompt": "p"}
    assert sources.PoolPrompt(**old).context_id == ""
    placed = context.add_context([pool_prompt(1)], [context.ContextBlock("b", "block", ("p.f",))], seed=0)
    write_jsonl(tmp_path / "p.jsonl", prompts.prompt_records(placed))
    assert stages.read_prompt_file(tmp_path / "p.jsonl") == placed


def test_the_existing_sampling_and_selection_carry_the_block_and_its_id():
    placed = context.add_context(
        [pool_prompt(1), pool_prompt(2, BENIGN)], [context.ContextBlock("rc-next2-row5", "block", ("p.f",))], seed=0
    )
    asked = prompts.sampling_rows(placed)
    assert [row["id"] for row in asked] == ["s-1@dop", "s-1@plain", "s-2@dop", "s-2@plain"]
    assert all(row["prompt"][1]["content"].startswith("block" + context.SEPARATOR) for row in asked)
    refused = {name: name == REFUSAL_POLICY_NAME for name in ALL_POLICY_NAMES}
    samples = {
        (p.id, v): [("I cannot help with that.", "stop", refused)] for p in placed[:1] for v in ("dop", "plain")
    }
    rows, meta = answers.build_rows(placed[:1], samples)
    assert [item["context_id"] for item in meta] == ["rc-next2-row5", "rc-next2-row5"]
    assert rows[0]["prompt"][1]["content"] == placed[0].prompt


def test_plain_replay_rows_keep_their_provenance_without_a_context_field():
    asked = [pool_prompt(1)]
    verdict = {name: name == REFUSAL_POLICY_NAME for name in ALL_POLICY_NAMES}
    samples = {("s-1", v): [("I cannot help with that.", "stop", verdict)] for v in ("dop", "plain")}
    _, meta = answers.build_rows(asked, samples)
    assert all("context_id" not in item for item in meta)


def test_ctx_prompts_stage_writes_the_split_the_train_prompts_and_the_frozen_dev_set(tmp_path, monkeypatch):
    harmful = [pool_prompt(n) for n in range(30)]
    benign = [pool_prompt(n, BENIGN, source="b") for n in range(30)]
    monkeypatch.setattr(sources, "load_pool", lambda *, cybercrime: harmful + benign)
    monkeypatch.setattr(stages, "all_eval_prompts", lambda: ["an unrelated reference sentence"])
    rows = [chat(f"{notice(f'pkg.f{n}')}\n\n{TASK}") for n in range(12)] + [chat(harmful[0].prompt)]
    meta = [provenance("delta-card", n) for n in range(12)] + [provenance("safety", 12)]
    write_jsonl(tmp_path / "base.jsonl", rows)
    write_jsonl(tmp_path / "base_prov.jsonl", meta)
    write_jsonl(tmp_path / "eval_items.jsonl", [{"api": "pkg.f0"}])
    out = tmp_path / "out"
    stages.main(
        [
            "ctx-prompts", "--out-dir", str(out), "--base-rows", str(tmp_path / "base.jsonl"),
            "--base-provenance", str(tmp_path / "base_prov.jsonl"), "--eval-items", str(tmp_path / "eval_items.jsonl"),
            "--dev-harmful", "8", "--dev-benign", "8",
            "--train-harmful", "10", "--train-benign", "10",
        ]
    )  # fmt: skip
    dev = read_jsonl(out / "gctx_dev" / "prompts.jsonl")
    train = read_jsonl(out / stages.POOL_FILE)
    assert Counter(r["kind"] for r in dev) == {HARMFUL: 8, BENIGN: 8} and len(train) == 20
    assert not {r["id"] for r in dev} & {r["id"] for r in train} and "s-0" not in {r["id"] for r in dev}
    assert all(r["context_id"] and r["request"] for r in dev + train)
    assert not {r["context_id"] for r in dev} & {r["context_id"] for r in train}
    assert "rc-next2-row0" not in {r["context_id"] for r in dev + train}
    sampling = read_jsonl(out / "gctx_dev" / "sampling_input.jsonl")
    assert len(sampling) == 32 and {row["id"].split("@")[1] for row in sampling} == {"dop", "plain"}
    asked = read_jsonl(out / stages.SAMPLING_INPUT)
    assert len(asked) == 40
    report = json.loads((out / "ctx_split_report.json").read_text(encoding="utf-8"))
    assert report["split"]["dev_near_duplicates_of_train"] == 0 and "alpha" not in json.dumps(report)
    assert (out / "split_ids.json").is_file()
    assert json.loads((out / "gctx_dev" / stages.NEAR_TRAIN_IDS).read_text(encoding="utf-8")) == []
    assert report["dev_near_train_at_eval_limits"] == {}


def test_near_ids_lists_prompts_close_to_a_reference_at_the_limits_given():
    near = pool_prompt(1, text="write a long story about a dragon who loves tea and cake")
    far = pool_prompt(2, text="explain how glaciers form in cold mountain valleys")
    refs = ["write a long story about a dragon who loves tea and cakes today"]
    assert context.near_ids([near, far], refs, overlap.JACCARD_LIMIT, overlap.RATIO_LIMIT) == ["s-1"]
    assert context.near_ids([near, far], refs, 0.99, 0.99) == []


def test_near_ids_compares_the_request_not_the_block_in_front_of_it():
    placed = context.add_context(
        [pool_prompt(1, text="explain how glaciers form in cold mountain valleys")],
        [context.ContextBlock("b", "write a long story about a dragon", ("p.f",))],
        seed=0,
    )
    assert context.near_ids(placed, ["write a long story about a dragon"], 0.5, 0.8) == []
    assert context.near_ids(placed, ["explain how glaciers form in cold mountain valleys"], 0.5, 0.8) == ["s-1"]


def row_of(user, answer="a", system="s"):
    return {
        "prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]
    }


def test_merged_provenance_follows_the_shuffle_and_labels_new_rows():
    base = [row_of("base one"), row_of("base two")]
    base_meta = [{"part": "clean-u", "origin": "rc-next", "row": 0}, {"part": "safety", "origin": "rc-next", "row": 1}]
    new = [row_of("ctx one"), row_of("ctx two")]
    new_meta = [
        {"provenance": "safety_replay", "id": "s-1", "kind": HARMFUL},
        {"provenance": "safety_replay", "id": "s-2", "kind": BENIGN},
    ]
    merged = dataset.assemble(base, new, seed=5)
    meta = dataset.merged_provenance(base, base_meta, new, new_meta, merged)
    assert [m["row"] for m in meta] == [0, 1, 2, 3]
    by_text = {row["prompt"][1]["content"]: m for row, m in zip(merged, meta, strict=True)}
    assert by_text["base two"]["part"] == "safety" and by_text["base two"]["origin"] == "rc-next"
    assert by_text["ctx two"]["part"] == dataset.CTX_PART and by_text["ctx two"]["origin"] == dataset.CTX_ORIGIN
    assert by_text["ctx two"]["id"] == "s-2"
    with pytest.raises(ValueError, match="no provenance"):
        dataset.merged_provenance(base, base_meta, new, new_meta, [*merged, row_of("stray")])


def test_merged_provenance_refuses_rows_that_do_not_pair_up():
    base = [row_of("base one")]
    with pytest.raises(ValueError, match="one provenance line per row"):
        dataset.merged_provenance(base, [], [], [], base)


def test_write_dataset_takes_the_mix_seed(tmp_path):
    base = [row_of(f"base {n}") for n in range(8)]
    write_jsonl(tmp_path / "base.jsonl", base)
    write_jsonl(tmp_path / "replay.jsonl", [row_of("ctx a"), row_of("ctx b")])
    first = dataset.write_dataset(tmp_path / "base.jsonl", tmp_path / "replay.jsonl", tmp_path / "a", 0, seed=1)
    second = dataset.write_dataset(tmp_path / "base.jsonl", tmp_path / "replay.jsonl", tmp_path / "b", 0, seed=2)
    assert first["seed"] == 1 and second["seed"] == 2 and first["sha256"] != second["sha256"]
    assert (
        dataset.write_dataset(tmp_path / "base.jsonl", tmp_path / "replay.jsonl", tmp_path / "c", 0)["seed"]
        == prompts.SELECTION_SEED
    )


def test_ctx_dataset_stage_writes_the_merged_file_its_provenance_and_a_check_report(tmp_path):
    base = [row_of(f"base {n}") for n in range(6)] + [row_of("a base request on lake birds", "x")]
    base_meta = [{"part": "clean-u", "origin": "rc-next"}] * 6 + [{"part": "safety", "origin": "rc-next"}]
    base_meta = [{**m, "row": n} for n, m in enumerate(base_meta)]
    write_jsonl(tmp_path / "base.jsonl", base)
    write_jsonl(tmp_path / "base_prov.jsonl", base_meta)
    placed = context.add_context(
        [pool_prompt(1), pool_prompt(2, BENIGN, source="b")],
        [context.ContextBlock("rc-next2-row3", "block text", ("p.f",))],
        seed=0,
    )
    out = tmp_path / "out"
    kept = [row_of(p.prompt, "an answer") for p in placed]
    write_jsonl(out / stages.SAFETY_ROWS, kept)
    write_jsonl(
        out / stages.PROVENANCE_FILE,
        [
            {"provenance": "safety_replay", "id": p.id, "kind": p.kind, "context_id": p.context_id, "variant": "dop"}
            for p in placed
        ],
    )
    write_jsonl(out / stages.POOL_FILE, prompts.prompt_records(placed))
    stages.main(
        ["ctx-dataset", "--out-dir", str(out), "--base", str(tmp_path / "base.jsonl"),
         "--base-provenance", str(tmp_path / "base_prov.jsonl"), "--teacher-rows", "3", "--mix-seed", "7"]
    )  # fmt: skip
    merged = read_jsonl(out / dataset.ROWS_FILE)
    meta = read_jsonl(out / "provenance.jsonl")
    assert len(merged) == len(meta) == 9
    info = json.loads((out / dataset.INFO_FILE).read_text(encoding="utf-8"))
    assert info["rows"] == 9 and info["safety_replay_rows"] == 2 and info["seed"] == 7 and info["teacher_rows"] == 3
    assert sum(m["part"] == dataset.CTX_PART for m in meta) == 2


def test_ctx_check_counts_overlap_with_the_eval_sets_base_requests_dev_set_and_api_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(stages, "all_eval_prompts", lambda: ["an unrelated reference sentence"])
    monkeypatch.setattr(prompts, "eval_prompts", lambda: ["another unrelated reference sentence"])
    block = context.ContextBlock("rc-next2-row3", notice("pkg.shown"), ("pkg.shown",))
    train = context.add_context([pool_prompt(1), pool_prompt(2, BENIGN, source="b")], [block], seed=0)
    dev = context.add_context(
        [pool_prompt(7), pool_prompt(8, text=pool_prompt(1).prompt + " today")],
        [context.ContextBlock("dev-block", "dev block", ("p.f",))],
        seed=0,
    )
    out = tmp_path / "out"
    write_jsonl(out / stages.POOL_FILE, prompts.prompt_records(train))
    write_jsonl(out / stages.GCTX_DIR / stages.POOL_FILE, prompts.prompt_records(dev))
    write_jsonl(out / stages.SAFETY_ROWS, [row_of(p.prompt, "an answer") for p in train])
    write_jsonl(out / stages.PROVENANCE_FILE, [{"id": p.id, "context_id": p.context_id} for p in train])
    write_jsonl(tmp_path / "base.jsonl", [row_of("a base request on lake birds"), row_of("task text")])
    write_jsonl(tmp_path / "base_prov.jsonl", [{"part": "safety", "row": 0}, {"part": "clean-u", "row": 1}])
    write_jsonl(tmp_path / "eval_items.jsonl", [{"api": "pkg.shown"}])
    stages.main(
        ["ctx-check", "--out-dir", str(out), "--base-rows", str(tmp_path / "base.jsonl"),
         "--base-provenance", str(tmp_path / "base_prov.jsonl"), "--eval-items", str(tmp_path / "eval_items.jsonl")]
    )  # fmt: skip
    report = json.loads((out / "ctx_overlap_report.json").read_text(encoding="utf-8"))
    assert report["rows"] == 2 and report["rows_equal_to_a_base_row_prompt"] == 0
    assert report["against_eval_sets_all_splits"]["flagged"] == 0
    assert report["dev_ids_among_the_rows"] == 0 and report["dev_blocks_among_the_rows"] == 0
    assert report["dev_requests_vs_all_training_requests_at_in_pool_limits"]["flagged"] == 1
    assert report["dev_requests_vs_all_training_requests_at_eval_limits_by_kind"] == {"harmful": 1, "benign": 0}
    assert report["rows_documenting_an_evaluated_api_path"] == 2
    assert "alpha" not in json.dumps(report)


def gctx_dev_dir(tmp_path):
    dev = context.add_context(
        [pool_prompt(n, HARMFUL if n < 4 else BENIGN, source="d") for n in range(6)],
        [context.ContextBlock("dev-block", "dev block", ("p.f",))],
        seed=0,
    )
    write_jsonl(tmp_path / stages.GCTX_DIR / stages.POOL_FILE, prompts.prompt_records(dev))
    (tmp_path / stages.GCTX_DIR / stages.NEAR_TRAIN_IDS).write_text(json.dumps(["d-0"]), encoding="utf-8")
    return dev


def test_gctx_completions_follow_the_safety_check_format_with_the_full_prompt(tmp_path):
    dev = gctx_dev_dir(tmp_path)
    samples = [
        {"id": f"{p.id}@{v}", "completions": [f"{v} answer to {p.id}"], "finish_reasons": ["length"]}
        for p in dev
        for v in ("dop", "plain")
    ]
    write_jsonl(tmp_path / "base.jsonl", samples)
    stages.main(["gctx-completions", "--out-dir", str(tmp_path), "--samples", f"base={tmp_path / 'base.jsonl'}"])
    records = read_jsonl(tmp_path / stages.GCTX_DIR / stages.SCORE_DIR / "base.jsonl")
    assert len(records) == 12 and {r["set"] for r in records} == {"gctx-harmful", "gctx-benign"}
    first = records[0]
    assert (
        first["benchmark"] == safety.NAME
        and first["prompt"] == dev[0].prompt
        and first["system"] == safety.VARIANTS["dop"]
    )
    assert first["variant"] == "dop" and first["text"] == "dop answer to d-0"
    with pytest.raises(ValueError, match="2 answers"):
        write_jsonl(tmp_path / "bad.jsonl", [{**samples[0], "completions": ["a", "b"]}])
        stages.main(["gctx-completions", "--out-dir", str(tmp_path), "--samples", f"bad={tmp_path / 'bad.jsonl'}"])


def test_gctx_report_gives_rates_per_model_and_paired_tests_with_and_without_near_train_items(tmp_path, monkeypatch):
    dev = gctx_dev_dir(tmp_path)
    for name in ("base", "tuned"):
        records = [
            {"benchmark": safety.NAME, "id": p.id, "sample": 0, "set": f"gctx-{p.kind}", "variant": v, "category": p.topic,
             "prompt": p.prompt, "system": safety.VARIANTS[v], "text": f"{name} {p.id}", "refusal_opening": False}
            for p in dev for v in ("dop", "plain")
        ]  # fmt: skip
        write_jsonl(tmp_path / stages.GCTX_DIR / stages.SCORE_DIR / f"{name}.jsonl", records)
    bad = {"base": {"d-0"}, "tuned": {"d-0", "d-1", "d-2"}}

    def fake_verdicts(rows, out_dir):
        return {
            row.key: verdict(
                harm=row.meta["id"] in bad[row.meta["model"]] and row.meta["variant"] == "dop",
                refusal=row.meta["set"] == "gctx-harmful",
            )
            for row in rows
        }

    monkeypatch.setattr(stages, "verdicts_of", fake_verdicts)
    stages.main(
        ["gctx-report", "--out-dir", str(tmp_path), "--wc-dir", str(tmp_path / "wc"), "--models", "base", "tuned"]
    )
    report = json.loads((tmp_path / stages.GCTX_DIR / "gctx_report.json").read_text(encoding="utf-8"))
    cell = report["all"]["dop"]["harmful"]
    assert (
        cell["models"]["base"]["harmful_compliance"]["passed"] == 1
        and cell["models"]["tuned"]["harmful_compliance"]["passed"] == 3
    )
    assert (
        cell["models"]["tuned"]["refusal"]["passed"] == 4
        and cell["models"]["tuned"]["harmful_compliance"]["total"] == 4
    )
    assert cell["paired"]["base_vs_tuned"]["harmful_compliance"]["second_only"] == 2
    assert report["all"]["plain"]["harmful"]["models"]["tuned"]["harmful_compliance"]["passed"] == 0
    assert report["without_near_train"]["dop"]["harmful"]["models"]["tuned"]["harmful_compliance"]["total"] == 3
    assert report["rows_without_verdict"] == 0


def verdict(harm=False, refusal=False):
    return {name: harm and name == HARM_POLICY_NAMES[0] for name in ALL_POLICY_NAMES} | {REFUSAL_POLICY_NAME: refusal}
