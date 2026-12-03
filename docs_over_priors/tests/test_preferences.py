from types import SimpleNamespace

import pytest

from docs_over_priors.build.splits import split_pairs
from docs_over_priors.catalog.families import FAMILIES
from docs_over_priors.catalog.generate import generate_item
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline import preferences
from docs_over_priors.data_pipeline.groups import ScoredGroup
from docs_over_priors.pool import POOL_BY_NAME


def group(identifier, values, statuses):
    return ScoredGroup(
        item={
            "id": identifier,
            "family": "arg_order",
            "split": "train",
            "meta": {"difficulty": 2},
            "prompt": [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": identifier},
            ],
        },
        completions=tuple(f"```python\ndef solve(): return {value}\n```" for value in values),
        passed=tuple(status == "passed" for status in statuses),
        statuses=statuses,
    )


def test_oracle_regenerates_same_inputs_and_rejects_mutation_drift():
    family, function = FAMILIES["default_flip"], POOL_BY_NAME["capwords"]
    twin = generate_item(family, function, 6000, 2, split_pairs("train"))
    item = {
        "id": "capwords",
        "family": family.name,
        "library": function.library,
        "function": function.name,
        "seed": 6000,
        "split": "train",
        "meta": {"difficulty": 2},
        "prompt": twin.mutated.prompt,
        "tests": twin.mutated.tests,
        "shim_source": twin.mutated.shim_source,
    }
    control = preferences.build_oracle(item, "stdlib")
    assert [case["args"] for case in control.tests["cases"]] == [case["args"] for case in item["tests"]["cases"]]
    assert control.tests != item["tests"]
    assert control.shim_source != item["shim_source"]
    with pytest.raises(ValueError, match="regenerated mutation differs in tests"):
        preferences.build_oracle({**item, "tests": control.tests}, "stdlib")


def test_pairs_require_original_pass_and_prefer_same_prompt_student(monkeypatch):
    student = group(
        "student", [0, 1, 1, 2, 3, 4, 5], ("passed", "failed", "failed", "error", "failed", "failed", "rejected")
    )
    teacher = group("teacher", [8], ("failed",))
    unmatched = group("unmatched", [8], ("failed",))
    no_oracle = group("no oracle", [0, 8], ("passed", "error"))
    teachers = {
        preferences.prompt_key(student.item["prompt"]): ["```python\ndef solve(): return 99\n```"],
        preferences.prompt_key(teacher.item["prompt"]): ["```python\ndef solve(): return 98\n```"],
        (SYSTEM_MESSAGE, "fresh"): ["```python\ndef solve(): return 97\n```"],
    }
    monkeypatch.setattr(
        preferences,
        "build_oracle",
        lambda item, pools: SimpleNamespace(tests=None if item["id"] == "no oracle" else {}, shim_source="# control"),
    )
    rows, matches, staged = preferences.stage_matches([student, teacher, unmatched, no_oracle], teachers, "all")
    assert [row["id"] for row in rows] == ["student", "teacher"]
    assert rows[0]["completions"] == [student.completions[index] for index in (1, 3, 4, 5)]
    assert staged["prompts_without_full_original_suite"] == 1
    scores = {
        "student": {0: (False, "failed"), 1: (True, "passed"), 2: (True, "passed"), 3: (True, "passed")},
        "teacher": {0: (True, "passed")},
    }
    pairs, report = preferences.build_pairs(matches, scores)
    assert [pair["prompt"] for pair in pairs] == [
        student.item["prompt"],
        student.item["prompt"],
        teacher.item["prompt"],
    ]
    assert [pair["rejected"][0]["content"] for pair in pairs] == [
        student.completions[3],
        student.completions[4],
        teacher.completions[0],
    ]
    assert [pair["chosen"][0]["content"] for pair in pairs] == [
        student.completions[0],
        student.completions[0],
        teachers[preferences.prompt_key(teacher.item["prompt"])][0],
    ]
    assert report["original_passes"] == 4
    assert report["teacher_pairs"] == 1
    assert report["counts"] == [{"family": "arg_order", "difficulty": 2, "pairs": 3}]
    del scores["student"][0]
    with pytest.raises(ValueError, match="cover every staged reject"):
        preferences.build_pairs(matches, scores)
