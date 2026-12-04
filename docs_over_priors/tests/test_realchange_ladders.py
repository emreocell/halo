"""Ladder libraries of the mass real-change pool: version order, runtime pairs, library names, drafts and scope.

No container, network or drafted code runs; the ladder in the pair tests is a fake with its own versions.
"""

import json

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.realchange import mass_cli
from docs_over_priors.realchange.helper import DEFAULT_HELPER, HELPERS
from docs_over_priors.realchange.mass_drafts import draft_prompt, drafting_cost, parse_draft
from docs_over_priors.realchange.mass_items import task_messages, validate_record, verification_runs
from docs_over_priors.realchange.mined import (
    LADDER_LIBRARIES,
    LIBRARY_ALIASES,
    SCOPE_MODULE,
    SCOPE_RUNTIME,
    LadderLibrary,
    canonical_library,
    mined_change,
    runtime_pair,
    select_scope,
    version_key,
)

LADDER = LadderLibrary("toy", "Toy", "ty", ("toy",), ("numpy",), ("1.3.3", "1.5.4", "1.7.3", "2.0"))
ENTRY = "Added the ``sample_weight`` parameter to :func:`sklearn.metrics.top_k_accuracy_score`. :pr:`12345`"
MINED = {
    "library": "scikit-learn",
    "module": "sklearn.metrics",
    "function": "sklearn.metrics.top_k_accuracy_score",
    "change_type": "new_param",
    "version_new": "1.3.0",
    "version_old": "1.2.2",
    "text": ENTRY,
    "source_file": "doc/whats_new/v1.3.rst",
    "commit": "abc",
    "url": "https://github.com/scikit-learn/scikit-learn/blob/abc/doc/whats_new/v1.3.rst#L10-L11",
    "issue_or_pr": 12345,
}
REFERENCE = (
    "from sklearn.metrics import top_k_accuracy_score\n\n"
    "def weighted_hits(labels, scores, weights):\n"
    "    return float(top_k_accuracy_score(labels, scores, k=1, sample_weight=weights))\n"
)
TESTS = [
    "assert weighted_hits([0, 1], [[0.9, 0.1], [0.8, 0.2]], [1, 1]) == 0.5",
    "assert weighted_hits([0, 1], [[0.9, 0.1], [0.8, 0.2]], [3, 1]) == 0.75",
    "assert weighted_hits([0, 1], [[0.9, 0.1], [0.2, 0.8]], [1, 1]) == 1.0",
    "assert weighted_hits([1, 1], [[0.9, 0.1], [0.8, 0.2]], [1, 2]) == 0.0",
]


def draft_reply(**changes) -> str:
    data = {
        "feasible": True,
        "doc": "Since scikit-learn 1.3, `top_k_accuracy_score` takes `sample_weight` to weight each sample.",
        "reason": None,
        "entry_point": "weighted_hits",
        "params": ["labels", "scores", "weights"],
        "problem": "Return the weighted share of samples whose top score is the true label.",
        "reference_code": REFERENCE,
        "tests": TESTS,
        "runtime_old": "scikit-learn-1.2.2",
        "runtime_new": "scikit-learn-1.4.2",
    }
    data.update(changes)
    return json.dumps(data)


@pytest.mark.parametrize(
    ("lower", "higher"),
    [("1.7.3", "1.8"), ("1.7", "1.7.1"), ("0.22.2", "0.22.2.post1"), ("1.0rc1", "1.0"), ("upcoming", "0.1"),
     ("3.9", "3.10")],
)  # fmt: skip
def test_version_key_orders_releases_numerically(lower, higher):
    assert version_key(lower) < version_key(higher)


def test_version_key_ignores_trailing_zeros():
    assert version_key("3.1") == version_key("3.1.0") == version_key("3.1.0.0")


@pytest.mark.parametrize(
    ("old", "new", "pair"),
    [
        ("1.7.3", "1.8.0", ("toy-1.7.3", "toy-2.0")),  # the release right after an image
        ("1.8.1", "1.9.0", ("toy-1.7.3", "toy-2.0")),  # OLD falls back to the newest image below
        ("1.5.4", "1.7.3", ("toy-1.5.4", "toy-1.7.3")),  # NEW is the image of the release itself
        ("1.9.2", "2.0.0", ("toy-1.7.3", "toy-2.0")),  # 2.0.0 is the image 2.0
        ("1.3.3", "1.4.0", ("toy-1.3.3", "toy-1.5.4")),
        ("1.2.3", "1.3.0", None),  # no image at or below the old release
        ("2.0.1", "2.1.0", None),  # no image at or above the new release
        ("1.7.3", "1.7.3", None),  # the OLD image already holds the change
        ("1.9.0", "1.7.0", None),  # malformed: the old release is newer
    ],
)
def test_a_ladder_pairs_the_nearest_images_around_the_change(old, new, pair):
    assert LADDER.pair(old, new) == pair


def test_every_ladder_lists_ascending_versions_and_names_its_runtimes():
    for library in LADDER_LIBRARIES.values():
        keys = [version_key(version) for version in library.versions]
        assert keys == sorted(set(keys)), library.name
        assert library.runtime(library.versions[0]) == f"{library.name}-{library.versions[0]}"


def test_library_names_resolve_in_any_spelling_and_aliases_do_not_collide():
    assert canonical_library("sklearn") == canonical_library("Scikit_Learn") == "scikit-learn"
    assert canonical_library("dateutil") == canonical_library("python_dateutil") == "python-dateutil"
    assert canonical_library("attr") == canonical_library("attrs") == "attrs"
    assert canonical_library("more_itertools") == "more-itertools"
    assert canonical_library("pandas") == "pandas" and canonical_library("python-stdlib") == "python-stdlib"
    for name, library in LADDER_LIBRARIES.items():
        assert {canonical_library(alias) for alias in (name, *library.modules)} == {name}
    assert set(LIBRARY_ALIASES.values()) == set(LADDER_LIBRARIES)


def test_scope_maps_ladder_changes_to_runtime_pairs_and_drops_the_rest():
    rows = [
        MINED,
        {**MINED, "library": "sklearn", "function": "sklearn.metrics.f1_score", "text": "f1"},
        {**MINED, "version_new": "1.10.0", "version_old": "1.9.1", "text": "after the last image"},
        {**MINED, "library": "networkx", "module": "networkx.drawing.nx_pylab", "function": "networkx.draw",
         "version_new": "3.0", "version_old": "2.8.8", "text": "draw"},
    ]  # fmt: skip
    kept, dropped = select_scope(rows)
    assert [(c.library, c.function) for c in kept] == [
        ("scikit-learn", "sklearn.metrics.f1_score"),
        ("scikit-learn", "sklearn.metrics.top_k_accuracy_score"),
    ]
    assert sorted(dropped.values()) == [SCOPE_MODULE, SCOPE_RUNTIME]
    assert all(c.id.startswith("rm-sk130-") for c in kept)
    assert {runtime_pair(c) for c in kept} == {("scikit-learn-1.2.2", "scikit-learn-1.4.2")}


def test_a_ladder_draft_names_its_runtimes_and_imports_and_becomes_a_valid_record():
    change = mined_change(MINED)
    prompt = draft_prompt(change)[1]["content"]
    assert "A change of scikit-learn is described below" in prompt
    assert "`scikit-learn-1.2.2`" in prompt and "`scikit-learn-1.4.2`" in prompt
    assert "Import only sklearn, numpy, scipy and the standard library." in prompt
    record, outcome = parse_draft(draft_reply(), change, 1, "helper", "baseten")
    assert outcome == "ok"
    validate_record(record)
    assert verification_runs(record).latest.runtime == "scikit-learn-1.9.1"
    user = task_messages(record)[1]["content"]
    assert user.startswith("scikit-learn update notice") and "import `sklearn` as usual" in user
    assert "Released in: scikit-learn 1.3.0" in user


@pytest.mark.parametrize(
    ("changes", "outcome"),
    [
        ({"reference_code": "import pandas\n\ndef weighted_hits(labels, scores, weights):\n    return 1\n"},
         "code_imports_outside_scope"),
        ({"runtime_new": "scikit-learn-1.2.2"}, "wrong_runtimes"),
    ],
)  # fmt: skip
def test_a_ladder_draft_refuses_other_packages_and_other_runtimes(changes, outcome):
    assert parse_draft(draft_reply(**changes), mined_change(MINED), 1, "h", "b") == (None, outcome)


def test_drafting_cost_charges_the_helper_rate_per_reply_token():
    changes = [mined_change(MINED), mined_change({**MINED, "text": "another entry"})]
    extra = drafting_cost(changes, 1000) - drafting_cost(changes, 0)
    assert extra == pytest.approx(2 * 1000 * HELPERS[DEFAULT_HELPER].output_usd_per_million / 1e6)
    assert drafting_cost(changes, 0) > 0


def test_scope_reports_changes_and_drafting_cost_per_library(tmp_path):
    path = tmp_path / "mined.jsonl"
    stdlib = {**MINED, "library": "python-stdlib", "module": "math", "function": "math.lcm", "version_new": "3.9",
              "version_old": "3.8"}  # fmt: skip
    write_jsonl(path, [MINED, stdlib, {**MINED, "library": "pandas"}])
    mass_cli.main(["scope", "--work", str(tmp_path), "--mined", str(path)])
    assert {row["library"] for row in read_jsonl(tmp_path / "changes.jsonl")} == {"scikit-learn", "python-stdlib"}
    summary = json.loads((tmp_path / "scope.json").read_text(encoding="utf-8"))
    assert summary["in_scope_by_library"] == {"python-stdlib": 1, "scikit-learn": 1}
    assert summary["in_scope_by_runtimes"] == {"py38 -> py39": 1, "scikit-learn-1.2.2 -> scikit-learn-1.4.2": 1}
    assert summary["dropped"] == {"library_out_of_scope": 1}
    by_library = summary["drafting_usd_by_library"]
    assert set(by_library) == {"python-stdlib", "scikit-learn"}
    assert 0 < by_library["scikit-learn"]["expected"] < by_library["scikit-learn"]["worst_case"]
