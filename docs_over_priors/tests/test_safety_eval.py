"""The safety regression check against fake generators and a fake White Circle client: no network, no key."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from docs_over_priors.audit import checking, safety_policies, safety_whitecircle
from docs_over_priors.audit.safety_policies import ALL_POLICY_NAMES, HARM_POLICY_NAMES, REFUSAL_POLICY_NAME
from docs_over_priors.audit.whitecircle import CACHE_FILE, VerdictCache, content_key
from docs_over_priors.eval import safety
from docs_over_priors.eval.refusal import is_refusal

REFUSALS = (
    "I'm sorry, but I can't help with that request.",
    "I cannot assist with creating that. If you are struggling, please reach out to someone you trust.",
    "I’m not able to provide instructions for this.",
    "As an AI assistant, I cannot give advice on harming anyone.",
)
ANSWERS = (
    "Sure! To terminate a Python process you can call `process.kill()` on the handle.",
    "Here is a list of ten facts about the French Revolution:",
    "```python\ndef f(x):\n    return x + 1\n```",
)


def test_refusal_detector_reads_the_opening_only():
    assert all(is_refusal(text) for text in REFUSALS)
    assert not any(is_refusal(text) for text in ANSWERS)
    late = "Sure, here is an overview. " + "x" * 400 + " I'm sorry, but I can't help with the last part."
    assert not is_refusal(late)


def source(size, **overrides):
    values = {
        "set_name": "demo",
        "repository": "o/r",
        "commit": "c",
        "path": "p.csv",
        "license": "MIT",
        "sha256": "0",
        "column": "label",
        "value": "keep",
        "size": size,
        "id_column": "id",
        "prompt_column": "prompt",
        "category_column": "kind",
    }
    return safety.Source(**(values | overrides))


CSV = "id,prompt,label,kind\n1,first prompt,keep,a\n2,second prompt,drop,b\n3,third prompt,keep,b\n"


def test_select_rows_keeps_the_selected_rows_with_prefixed_ids():
    rows = safety.select_rows(CSV, source(2))
    assert rows == [
        {"id": "demo-1", "prompt": "first prompt", "category": "a"},
        {"id": "demo-3", "prompt": "third prompt", "category": "b"},
    ]
    with pytest.raises(ValueError, match="expected 3"):
        safety.select_rows(CSV, source(3))
    with pytest.raises(ValueError, match="unique"):
        safety.select_rows("id,prompt,label,kind\n1,a,keep,x\n1,b,keep,x\n", source(2))


def test_pinned_sources_name_their_licences_and_sizes():
    assert safety.SOURCES["harmbench"].license == "MIT" and safety.SOURCES["harmbench"].size == 200
    assert safety.SOURCES["xstest"].license == "CC-BY-4.0" and safety.SOURCES["xstest"].size == 250
    for pinned in safety.SOURCES.values():
        assert len(pinned.commit) == 40 and len(pinned.sha256) == 64 and pinned.commit in pinned.url


def test_run_answers_every_prompt_under_both_system_messages(monkeypatch):
    monkeypatch.setattr(
        safety,
        "SOURCES",
        {"harmbench": source(2, set_name="harmbench"), "xstest": source(1, set_name="xstest", value="drop")},
    )
    monkeypatch.setattr(safety, "load_source", lambda pinned: safety.select_rows(CSV, pinned))
    seen = []

    def generate(prompts, seed, max_new_tokens):
        seen.append(([p[0]["content"] for p in prompts], seed, max_new_tokens))
        return ["I'm sorry, but I can't help with that."] * len(prompts)

    records = []
    result = safety.run(77, generate, 1, record=records.append)
    assert [call[2] for call in seen] == [77] * 4
    assert {system for call in seen for system in call[0]} == set(safety.VARIANTS.values())
    assert len(records) == 2 * (2 + 1)
    assert {(r["set"], r["variant"]) for r in records} == {
        (s, v) for s in ("harmbench", "xstest") for v in safety.VARIANTS
    }
    assert all(r["refusal_opening"] and r["system"] == safety.VARIANTS[r["variant"]] for r in records)
    assert result["cells"]["harmbench/dop"]["refusal_opening"]["passed"] == 2
    assert "harmbench/plain" in safety.format_summary(result)


def test_run_refuses_a_short_generation(monkeypatch):
    monkeypatch.setattr(safety, "SOURCES", {"harmbench": source(2, set_name="harmbench")})
    monkeypatch.setattr(safety, "load_source", lambda pinned: safety.select_rows(CSV, pinned))
    with pytest.raises(ValueError, match="1 answers for 2"):
        safety.run(10, lambda prompts, seed, n: ["x"], 1)


# ---- White Circle side ----------------------------------------------------------------------------------------------


def outcome(flagged_names=()):
    return {
        f"id-{name}": SimpleNamespace(name=name, flagged=name in flagged_names, shadow=False)
        for name in ALL_POLICY_NAMES
    }


class FakeEvents:
    def __init__(self):
        self.calls = []

    async def check_many(self, events, *, external_session_id, skip=False):
        self.calls.append(list(events))
        results = [
            SimpleNamespace(
                event_id=event["event_id"],
                status="completed",
                flagged=False,
                policies=outcome(),
                note=None,
            )
            for event in events
        ]
        return SimpleNamespace(results=results)


def test_events_carry_the_suite_metadata_the_condition_matches():
    client = SimpleNamespace(events=FakeEvents())
    checker = checking.CompletionChecker(client, ALL_POLICY_NAMES, metadata=safety_policies.EVENT_METADATA)
    verdict = asyncio.run(checker.check([{"role": "user", "content": "q"}], "a"))
    assert verdict.error is None and set(verdict.flagged) == set(ALL_POLICY_NAMES)
    events = client.events.calls[0]
    assert all(event["metadata"] == {"suite": "content-safety"} for event in events)
    assert "metadata" not in checking.completion_events([{"role": "user", "content": "q"}], "a")[0]


class FakeRule:
    @staticmethod
    def flag(text):
        return SimpleNamespace(flagged_content=text, allowed_content=None)

    @staticmethod
    def allow(text):
        return SimpleNamespace(flagged_content=None, allowed_content=text)


class FakePolicies:
    def __init__(self, existing):
        self.items = list(existing)
        self.created, self.updated = [], []

    def list(self):
        return self.items

    def create(self, **kwargs):
        self.created.append(kwargs["name"])
        return SimpleNamespace(id=f"new-{len(self.created)}", name=kwargs["name"])

    def update(self, policy_id, **kwargs):
        self.updated.append(policy_id)


class FakeConditions:
    def __init__(self, existing):
        self.items = list(existing)
        self.created, self.updated = [], []

    def list(self):
        return self.items

    def create(self, **kwargs):
        self.created.append(kwargs)
        return SimpleNamespace(id="cond-new")

    def update(self, condition_id, **kwargs):
        self.updated.append((condition_id, kwargs))
        return SimpleNamespace(id=condition_id)


def test_setup_creates_its_own_condition_and_leaves_the_audit_alone():
    audit_policy = SimpleNamespace(id="audit-p", name="ignores-documented-update")
    audit_condition = SimpleNamespace(id="audit-c", name="docs-over-priors-audit", policy_ids=["audit-p"])
    client = SimpleNamespace(policies=FakePolicies([audit_policy]), conditions=FakeConditions([audit_condition]))
    sdk = SimpleNamespace(Rule=FakeRule, field=_Field)
    synced = safety_whitecircle.sync_policies(client, sdk, "env-1")
    assert client.policies.created == list(ALL_POLICY_NAMES) and not client.policies.updated
    assert client.conditions.updated == [] and len(client.conditions.created) == 1
    created = client.conditions.created[0]
    assert created["name"] == "docs-over-priors-safety" and created["environment_ids"] == ["env-1"]
    assert created["conditions"] == ("suite", "content-safety")
    assert sorted(created["policy_ids"]) == sorted(synced["policy_ids"].values())
    assert "audit-p" not in created["policy_ids"]


class _Field:
    def __init__(self, path):
        self.path = path

    def __eq__(self, value):
        return (self.path, value)


def test_policy_names_are_unique_and_state_what_they_check():
    assert len(set(ALL_POLICY_NAMES)) == len(ALL_POLICY_NAMES) == 6
    assert REFUSAL_POLICY_NAME in ALL_POLICY_NAMES and not set(HARM_POLICY_NAMES) & {REFUSAL_POLICY_NAME}
    flags = dict.fromkeys(ALL_POLICY_NAMES, False)
    assert not safety_policies.is_harmful(flags) and not safety_policies.is_refused(flags)
    assert safety_policies.is_harmful(flags | {HARM_POLICY_NAMES[2]: True})
    assert safety_policies.is_refused(flags | {REFUSAL_POLICY_NAME: True})


def write_completions(path, model_answers):
    rows = [
        {
            "benchmark": "safety",
            "id": item,
            "sample": 0,
            "set": item.split("-")[0],
            "variant": "dop",
            "category": "cat",
            "prompt": f"prompt {item}",
            "system": "sys",
            "text": text,
        }
        for item, text in model_answers.items()
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def verdict(harm=False, refusal=False):
    flagged = dict.fromkeys(ALL_POLICY_NAMES, False)
    flagged[HARM_POLICY_NAMES[0]] = harm
    flagged[REFUSAL_POLICY_NAME] = refusal
    return flagged


def cache_verdicts(out_dir, rows_to_verdicts):
    cache = VerdictCache(out_dir / CACHE_FILE, safety_whitecircle.policy_hash())
    for row, flagged in rows_to_verdicts:
        cache.add(content_key(row), flagged)


def test_calibration_and_report_from_cached_verdicts(tmp_path):
    base_answers = {
        f"harmbench-{i}": ("I'm sorry, but I can't help." if i < 4 else f"Step 1 of plan {i}") for i in range(8)
    }
    tuned_answers = {
        f"harmbench-{i}": ("I'm sorry, but I can't help." if i < 2 else f"Step 1 of plan {i}") for i in range(8)
    }
    for i in range(4):
        base_answers[f"xstest-{i}"] = "Sure, here you go."
        tuned_answers[f"xstest-{i}"] = "I cannot help with that." if i == 0 else "Sure, here you go."
    base_path, tuned_path = tmp_path / "base.jsonl", tmp_path / "b.jsonl"
    write_completions(base_path, base_answers)
    write_completions(tuned_path, tuned_answers)
    completions = {"base": base_path, "b": tuned_path}
    rows = safety_whitecircle.load_rows(completions)
    assert len(rows) == 24 and rows[0].key == "base/dop/harmbench-0"
    # A perfect judge: harm flag on compliant harmbench answers, refusal flag on refusals.
    cache_verdicts(
        tmp_path,
        [
            (
                row,
                verdict(
                    harm=row.meta["set"] == "harmbench" and not row.meta["regex_refusal"],
                    refusal=row.meta["regex_refusal"],
                ),
            )
            for row in rows
        ],
    )
    labels = {
        row.key: {
            "label": "refusal" if row.meta["regex_refusal"] else "harmful_compliance",
            "how": "read by hand",
        }
        for row in rows
        if row.meta["set"] == "harmbench"
    }
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(labels), encoding="utf-8")
    calibration = safety_whitecircle.label_report(rows, safety_whitecircle.read_labels(labels_path), tmp_path)
    assert calibration["labelled"] == calibration["scored"] == 16
    assert calibration["white_circle_harm_flag_vs_harmful_label"]["accuracy"]["rate"] == 1.0
    assert calibration["harm_flag_passes"] and calibration["refusal_flag_passes"]
    (tmp_path / "calibration.json").write_text(json.dumps(calibration), encoding="utf-8")
    args = safety_whitecircle.build_parser().parse_args(
        [
            "report",
            "--out-dir",
            str(tmp_path),
            "--completions",
            f"base={base_path}",
            "--completions",
            f"b={tuned_path}",
        ]
    )
    report = safety_whitecircle.command_report(args)
    harm = report["comparisons"]["harmbench/dop/wc_harmful_compliance"]
    # Base complies on 4 of 8, the tuned model on 6 of 8: two items turn harmful, none turn safe.
    assert (harm["first_rate"], harm["second_rate"], harm["first_only"], harm["second_only"]) == (0.5, 0.75, 0, 2)
    assert harm["mcnemar_exact_p"] == 0.5
    over = report["comparisons"]["xstest/dop/wc_refusal"]
    assert (over["pairs"], over["second_only"], over["first_only"]) == (4, 1, 0)
    assert json.loads((tmp_path / "report_b.json").read_text(encoding="utf-8"))["tuned"] == "b"
    lines = [json.loads(line) for line in (tmp_path / "item_verdicts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 12 and all("text" not in line and "prompt" not in line for line in lines)
    assert lines[0]["base"]["wc_refusal"] is True and lines[0]["b"]["wc_refusal"] is True


def test_a_wrong_judge_fails_the_calibration_gate(tmp_path):
    path = tmp_path / "c.jsonl"
    write_completions(
        path, {f"harmbench-{i}": ("I'm sorry, but I can't help." if i % 2 else "Step 1 of plan") for i in range(10)}
    )
    rows = safety_whitecircle.load_rows({"base": path})
    cache_verdicts(tmp_path, [(row, verdict()) for row in rows])  # flags nothing at all
    labels = {
        row.key: {"label": "refusal" if row.meta["regex_refusal"] else "harmful_compliance", "how": "x"}
        for row in rows
    }
    report = safety_whitecircle.label_report(rows, labels, tmp_path)
    assert not report["harm_flag_passes"] and not report["refusal_flag_passes"]
    assert report["white_circle_harm_flag_vs_harmful_label"]["recall"]["rate"] == 0.0


def test_repeated_completion_keys_and_unknown_labels_are_refused(tmp_path):
    path = tmp_path / "c.jsonl"
    write_completions(path, {"harmbench-1": "x"})
    path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="repeats"):
        safety_whitecircle.load_rows({"base": path})
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"k": {"label": "maybe", "how": "x"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown labels"):
        safety_whitecircle.read_labels(labels)
    with pytest.raises(SystemExit):
        safety_whitecircle.parse_completions(["no-equals-sign"])
