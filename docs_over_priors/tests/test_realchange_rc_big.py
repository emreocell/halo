"""rc-big composition: per-item cap, share budget, even subsampling, replay scaling (no network, no item code)."""

from collections import Counter

import pytest

from docs_over_priors.realchange.rc_big import (
    RealRow,
    cap_per_item,
    item_key,
    natural_path_hits,
    replay_rows_for,
    resolve_real_budget,
    scaled_replay,
    stdlib_minor,
    subsample_evenly,
)

RC_STRICT_REPLAY_SHARE = 752 / 3621


def chat(task: str, answer: str, notice: str = "") -> dict:
    return {
        "prompt": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"{notice}\n{task}"},
            {"role": "assistant", "content": f"```python\n{answer}\n```"},
        ]
    }


def real(task: str, answer: str, teacher: str = "t1", library: str = "numpy") -> RealRow:
    return RealRow(chat(task, answer), "mass", library, teacher, task)


def test_cap_per_item_prefers_new_teachers_and_drops_exact_duplicates():
    rows = [
        real("a", "x = 1", "t1"),
        real("a", "x = 1", "t1"),
        real("a", "x = 2", "t1"),
        real("a", "x = 3", "t2"),
        real("a", "x = 4", "t3"),
        real("b", "y = 1", "t1"),
    ]
    kept = cap_per_item(rows, cap=3)
    assert [(r.item, r.teacher, r.row["prompt"][-1]["content"]) for r in kept] == [
        ("a", "t1", "```python\nx = 1\n```"),
        ("a", "t2", "```python\nx = 3\n```"),
        ("a", "t3", "```python\nx = 4\n```"),
        ("b", "t1", "```python\ny = 1\n```"),
    ]


def test_cap_per_item_fills_with_the_same_teacher_when_no_other_is_left():
    rows = [real("a", f"x = {n}", "t1") for n in range(5)]
    assert len(cap_per_item(rows, cap=3)) == 3


def test_replay_rows_for_reproduces_rc_strict():
    assert replay_rows_for(2706 + 163, RC_STRICT_REPLAY_SHARE) == 752


def test_real_budget_is_the_largest_count_within_the_cap():
    budget = resolve_real_budget(2706, 444, 5000, RC_STRICT_REPLAY_SHARE)

    def share(real_rows: int) -> float:
        other = 2706 + real_rows
        return (444 + real_rows) / (other + replay_rows_for(other, RC_STRICT_REPLAY_SHARE))

    assert share(budget) <= 0.40 < share(budget + 1)
    assert resolve_real_budget(2706, 444, 100, RC_STRICT_REPLAY_SHARE) == 100


def test_real_budget_refuses_a_file_already_over_the_cap():
    with pytest.raises(ValueError, match="cap"):
        resolve_real_budget(100, 90, 10, 0.2)


def test_subsample_cuts_each_library_by_the_same_share_and_duplicates_first():
    numpy = [real(f"n{i}", f"v = {k}", f"t{k}", "numpy") for i in range(30) for k in (1, 2)]
    stdlib = [real(f"s{i}", "w = 0", "t1", "python-stdlib") for i in range(30)]
    kept = subsample_evenly([*numpy, *stdlib], 72, seed=7)
    by_library = Counter(r.library for r in kept)
    assert by_library == {"numpy": 48, "python-stdlib": 24}
    # numpy lost only second rows: all 30 of its items survive
    assert len({item_key(r.row) for r in kept if r.library == "numpy"}) == 30
    assert kept == [r for r in [*numpy, *stdlib] if r in kept]


def test_subsample_drops_a_same_teacher_duplicate_before_a_second_teacher():
    rows = [
        real("a", "x = 1", "t1"),
        real("a", "x = 2", "t2"),
        real("b", "y = 1", "t1"),
        real("b", "y = 2", "t1"),
    ]
    kept = subsample_evenly(rows, 3, seed=0)
    assert [r.item for r in kept].count("a") == 2 and [r.item for r in kept].count("b") == 1


def test_subsample_is_seeded():
    rows = [real(f"i{i}", "z = 0", "t1") for i in range(20)]
    assert subsample_evenly(rows, 10, seed=3) == subsample_evenly(rows, 10, seed=3)
    assert subsample_evenly(rows, 10, seed=3) != subsample_evenly(rows, 10, seed=4)


def test_scaled_replay_keeps_every_row_once_and_samples_the_rest_without_repeats():
    rows = [{"prompt": [{"n": n}]} for n in range(10)]
    scaled = scaled_replay(rows, 14, seed=1)
    counts = Counter(r["prompt"][0]["n"] for r in scaled)
    assert len(scaled) == 14 and set(counts) == set(range(10)) and sorted(counts.values()) == [1] * 6 + [2] * 4
    assert scaled_replay(rows, 14, seed=1) == scaled
    assert len(scaled_replay(rows, 25, seed=1)) == 25


def test_stdlib_minor_reads_the_release_line():
    row = chat("task", "pass", "=== array.array.index ===\nReleased in: Python 3.11\nChangelog entry")
    assert stdlib_minor(row) == 11
    assert stdlib_minor(chat("task", "pass", "Released in: NumPy 1.17.0")) is None


def test_natural_path_hits_match_whole_dotted_names_only():
    hit = chat("use functools.partial here", "pass")
    near = chat("use functools.partialmethod or myfunctools.partial", "pass")
    assert natural_path_hits(hit, ["functools.partial", "math.fma"]) == ["functools.partial"]
    assert natural_path_hits(near, ["functools.partial"]) == []
