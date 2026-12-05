import itertools
import json
import math
from fractions import Fraction

import pytest

from docs_over_priors.eval import code_update_arena, paired


def synthetic(item: str, passed: bool, *, control: bool = False, presentation: str = "module", seed: int = 0) -> dict:
    return {
        "id": item,
        "seed": seed,
        "family": "rename",
        "control": control,
        "presentation": presentation,
        "outcomes": [passed],
    }


def cua(item: str, upass: bool, *, sample: int | None = 0, condition: str = "documented", **changes) -> dict:
    row = {
        "benchmark": "code_update_arena",
        "id": item,
        "condition": condition,
        "new_all": upass,
        "upass": upass,
        "stale_unrun": False,
        **changes,
    }
    if sample is not None:
        row["sample"] = sample
    return row


def test_exact_binomial_matches_hand_computed_mcnemar_values():
    assert paired.exact_binomial_p(0, 0) == 1.0
    assert paired.exact_binomial_p(5, 5) == 1.0
    assert paired.exact_binomial_p(1, 9) == pytest.approx(2 * (1 + 10) / 1024)
    assert paired.exact_binomial_p(9, 1) == paired.exact_binomial_p(1, 9)
    assert paired.exact_binomial_p(0, 8) == pytest.approx(2 / 256)
    # Hundreds of discordant items must not overflow the float conversion.
    assert 0 < paired.exact_binomial_p(200, 330) < 1e-6


def test_one_sample_per_item_gets_the_exact_mcnemar_test():
    first = [cua(f"i{index}", index < 5) for index in range(20)]
    second = [cua(f"i{index}", index in (0, 1, 2, 3, 4) or index >= 12) for index in range(20)]
    entry = paired.compare_runs(first, second)["cua_documented_upass"]
    assert (entry["n"], entry["test"]) == (20, "mcnemar_exact")
    assert (entry["b_better"], entry["a_better"]) == (8, 0)
    assert entry["p"] == pytest.approx(2 / 256)
    assert entry["difference"] == pytest.approx(8 / 20)
    assert (entry["mean_a"], entry["mean_b"]) == (0.25, 0.65)
    assert entry["samples"] == {"a": 1, "b": 1}


def test_a_run_compared_with_itself_shows_no_difference():
    rows = [cua(f"i{index}", index % 2 == 0) for index in range(10)]
    entry = paired.compare_runs(rows, rows)["cua_documented_upass"]
    assert (entry["difference"], entry["p"], entry["b_better"], entry["a_better"]) == (0.0, 1.0, 0, 0)


def test_several_samples_use_per_item_means_with_a_sign_and_a_permutation_test():
    items = [f"i{index}" for index in range(30)]
    first = [cua(item, sample % 3 == 0, sample=sample) for item in items for sample in range(3)]
    second = [cua(item, sample % 3 != 2, sample=sample) for item in items for sample in range(3)]
    entry = paired.compare_runs(first, second, resamples=5000)["cua_documented_upass"]
    assert (entry["n"], entry["samples"], entry["test"]) == (30, {"a": 3, "b": 3}, "sign_and_permutation")
    assert entry["mean_a"] == pytest.approx(1 / 3) and entry["mean_b"] == pytest.approx(2 / 3)
    assert (entry["b_better"], entry["a_better"]) == (30, 0)
    assert entry["sign_p"] == pytest.approx(2 / 2**30)
    assert entry["p"] < 0.001
    assert entry["permutation_resamples"] == 5000


def test_the_permutation_test_is_unsurprised_by_a_balanced_difference_and_repeatable():
    differences = [0.5, -0.4, 0.3, -0.3, 0.2]
    assert paired.permutation_p(differences, 20000, 0) == paired.permutation_p(differences, 20000, 0)
    assert paired.permutation_p(differences, 20000, 0) > 0.3
    assert paired.permutation_p([0.0, 0.0], 100, 0) == 1.0
    skewed = [0.5] * 12 + [-0.25]
    assert paired.permutation_p(skewed, 20000, 0) < 0.01


def brute_force_p(differences: list[Fraction]) -> Fraction:
    """Exact two-sided sign-flip p by enumerating every sign pattern of the nonzero differences."""
    nonzero = [abs(value) for value in differences if value]
    observed = abs(sum(differences))
    hits = sum(
        abs(sum(sign * value for sign, value in zip(signs, nonzero, strict=True))) >= observed
        for signs in itertools.product((1, -1), repeat=len(nonzero))
    )
    return Fraction(hits, 2 ** len(nonzero))


def test_three_samples_per_item_count_the_sign_patterns_that_tie_the_observed_sum():
    # 8 items better by 1/3 and 2 worse by 1/3: sign patterns with 8 or more (or 2 or fewer) "+" tie or beat the
    # observed total, so p = 2 * (1 + 10 + 45) / 1024. Rounded magnitudes against an unrounded total dropped the
    # ties and gave about 2 * 11 / 1024.
    differences = [1 / 3] * 8 + [-1 / 3] * 2
    assert paired.permutation_p(differences, 20_000, 0) == pytest.approx(112 / 1024, rel=1e-12)
    items = [f"i{index}" for index in range(10)]
    first = [
        cua(item, sample == 0 and index >= 8, sample=sample) for index, item in enumerate(items) for sample in range(3)
    ]
    second = [
        cua(item, sample == 0 and index < 8, sample=sample) for index, item in enumerate(items) for sample in range(3)
    ]
    entry = paired.compare_runs(first, second, resamples=5000)["cua_documented_upass"]
    assert (entry["b_better"], entry["a_better"], entry["permutation"]) == (8, 2, "exact")
    assert entry["p"] == pytest.approx(112 / 1024, rel=1e-12)


def test_the_exact_path_matches_full_enumeration_on_mixed_thirds_and_sixths():
    numerators = [1, 2, -1, 3, 1, -2, 6, 4, -1, 5, 2, 0, -3, 1]
    exact = [Fraction(value, 6) for value in numerators]
    floats = [value / 6 for value in numerators]
    assert paired.permutation_p(floats, 10, 0) == pytest.approx(float(brute_force_p(exact)), rel=1e-12)
    clusters = ["a", "a", "b", "b", "c", "c", "d", "e", "e", "f", "g", "g", "h", "h"]
    totals: dict[str, Fraction] = {}
    for value, cluster in zip(exact, clusters, strict=True):
        totals[cluster] = totals.get(cluster, Fraction(0)) + value
    assert paired.cluster_permutation_p(floats, clusters, 10, 0) == pytest.approx(
        float(brute_force_p(list(totals.values()))), rel=1e-12
    )


def test_the_monte_carlo_fallback_counts_ties_between_equal_irrational_magnitudes():
    # pi / 10 has no small denominator, so the draws run; equal magnitudes must still tie the observed total.
    differences = [math.pi / 10] * 8 + [-math.pi / 10] * 2
    assert paired.sign_flip_test(differences, 20_000, 0)[1] == "monte_carlo"
    assert paired.permutation_p(differences, 20_000, 0) == pytest.approx(112 / 1024, abs=0.01)


def test_nonzero_grid_unit_does_not_snap_to_zero():
    assert paired.permutation_p([1e-9], 100, 0) == 1
    assert paired.permutation_p([1, 1e-9], 100_000, 0) == pytest.approx(0.5, abs=0.01)


def test_large_lattice_uses_the_same_rational_units_for_draws(monkeypatch):
    monkeypatch.setattr(paired, "EXACT_MAX_STEPS", 0)
    numerators = [1, 1, -2, 1, 2, -1, -1, 1]
    assert paired.permutation_p([n / 3 for n in numerators], 2000, 42) == paired.permutation_p(numerators, 2000, 42)


def test_upass_leaves_out_stale_unrun_samples_and_items_without_any_other():
    first = [
        cua("a", True, sample=0),
        cua("a", False, sample=1, stale_unrun=True),
        cua("b", False, stale_unrun=True),
        cua("c", True),
    ]
    second = [cua("a", False, sample=0), cua("a", True, sample=1), cua("b", True), cua("c", False)]
    report = paired.compare_runs(first, second, resamples=200)
    upass = report["cua_documented_upass"]
    assert upass["n"] == 2 and upass["unpaired"] == {"a": 0, "b": 1}
    assert upass["mean_a"] == 1.0 and upass["mean_b"] == pytest.approx(0.25)
    assert report["cua_documented_new_env_pass"]["n"] == 3


def test_synthetic_slices_are_matched_on_seed_and_id_and_split_by_presentation():
    first = [
        synthetic("x", True),
        synthetic("x-c", False, control=True),
        synthetic("y", False, presentation="in_place"),
        synthetic("x", False, seed=1),
        synthetic("lonely", True),
    ]
    second = [
        synthetic("x", True),
        synthetic("x-c", True, control=True),
        synthetic("y", True, presentation="in_place"),
        synthetic("x", True, seed=1),
    ]
    report = paired.compare_runs(first, second)
    assert {name: entry["n"] for name, entry in report.items()} == {
        "mutated": 3,
        "mutated_in_place": 1,
        "mutated_module": 2,
        "control": 1,
        "control_module": 1,
    }
    assert report["mutated"]["unpaired"] == {"a": 1, "b": 0}
    assert (report["mutated"]["b_better"], report["mutated"]["a_better"]) == (2, 0)
    assert report["control"]["difference"] == 1.0


def test_files_from_before_the_sample_index_count_as_one_sample_and_repeats_are_refused():
    assert paired.compare_runs([cua("a", True, sample=None)], [cua("a", False, sample=None)])["cua_documented_upass"][
        "samples"
    ] == {"a": 1, "b": 1}
    with pytest.raises(ValueError, match="repeats"):
        paired.collect_metrics([cua("a", True), cua("a", False)])
    with pytest.raises(ValueError, match="twice"):
        paired.collect_metrics([synthetic("x", True), synthetic("x", False)])


def passing(benchmark: str, item: str, passed: bool, *, seed: int | None = None, sample: int = 0) -> dict:
    row = {"benchmark": benchmark, "id": item, "sample": sample, "passed": passed, "status": "x"}
    return row if seed is None else {**row, "seed": seed}


def test_pass_fail_external_slices_are_paired_per_seed_and_item_and_left_out_of_the_synthetic_slices():
    first = [passing("general", "g", False, seed=0), passing("general", "g", True, seed=1)]
    first += [passing("natural", "n", False, seed=0), passing("humaneval", "HumanEval/1", False)]
    second = [passing("general", "g", True, seed=0), passing("general", "g", True, seed=1)]
    second += [passing("natural", "n", True, seed=0), passing("humaneval", "HumanEval/1", True)]
    report = paired.compare_runs(first, second)
    assert sorted(report) == ["general", "humaneval", "natural"]
    assert report["general"]["n"] == 2 and report["general"]["difference"] == 0.5
    assert (report["general"]["b_better"], report["general"]["a_better"]) == (1, 0)
    assert report["humaneval"]["test"] == "mcnemar_exact" and report["natural"]["difference"] == 1.0


def test_several_samples_of_a_pass_fail_item_are_averaged_and_a_repeated_sample_is_refused():
    first = [passing("humaneval", "HumanEval/1", False, sample=index) for index in range(3)]
    second = [passing("humaneval", "HumanEval/1", index > 0, sample=index) for index in range(3)]
    entry = paired.compare_runs(first, second)["humaneval"]
    assert entry["samples"] == {"a": 3, "b": 3} and math.isclose(entry["difference"], 2 / 3)
    with pytest.raises(ValueError, match="repeats"):
        paired.collect_metrics([passing("general", "g", True, seed=0), passing("general", "g", False, seed=0)])


def test_the_cli_prints_the_table_or_json_and_refuses_files_with_nothing_in_common(tmp_path, capsys):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text("".join(json.dumps(row) + "\n" for row in [cua("a", True), cua("b", False)]), encoding="utf-8")
    second.write_text("".join(json.dumps(row) + "\n" for row in [cua("a", True), cua("b", True)]), encoding="utf-8")
    assert paired.main(["--a", str(first), "--b", str(second)]) == 0
    table = capsys.readouterr().out
    assert "cua_documented_upass" in table and "mcnemar_exact" in table and "b - a" in table
    assert paired.main(["--a", str(first), "--b", str(second), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cua_documented_upass"]["n"] == 2
    assert math.isclose(report["cua_documented_upass"]["p"], 1.0)
    other = tmp_path / "c.jsonl"
    other.write_text(json.dumps(synthetic("x", True)) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        paired.main(["--a", str(first), "--b", str(other)])


def arena_id(api: str, update: int, item: int) -> str:
    return f"[{api}]:[add-argument]:[update-{update}]:[prog_syn-{item}]"


def test_an_arena_id_resolves_to_its_api_and_its_update_and_anything_else_is_refused():
    item = "[numpy.argsort]:[modify-output-semantics]:[update-2]:[prog_syn-7]"
    assert code_update_arena.resolve_cluster(item, "api") == "numpy.argsort"
    assert code_update_arena.resolve_cluster(item, "update") == "[numpy.argsort]:[modify-output-semantics]:[update-2]"
    with pytest.raises(ValueError):
        code_update_arena.resolve_cluster("cua-3", "api")
    with pytest.raises(ValueError):
        code_update_arena.resolve_cluster(item, "package")


def test_one_cluster_per_item_is_the_item_level_test_and_one_cluster_for_all_proves_nothing():
    differences = [1.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 0.5]
    singletons = [f"c{index}" for index in range(len(differences))]
    assert paired.cluster_permutation_p(differences, singletons, 5000, 3) == paired.permutation_p(differences, 5000, 3)
    assert paired.cluster_permutation_p(differences, ["one"] * len(differences), 5000, 3) == 1.0


def test_a_gain_carried_by_a_few_apis_is_significant_by_item_and_not_by_api():
    # 4 APIs x 10 items, every item better in b: 2 of the 16 API sign patterns reach the observed total.
    first = [cua(arena_id(f"m.f{api}", 0, item), False) for api in range(4) for item in range(10)]
    second = [cua(arena_id(f"m.f{api}", 0, item), True) for api in range(4) for item in range(10)]
    entry = paired.compare_runs(first, second, 20_000, clusters=True)["cua_documented_upass"]
    assert entry["p"] < 1e-6
    assert entry["cluster_p"]["api"]["clusters"] == 4
    assert entry["cluster_p"]["api"]["p"] == pytest.approx(2 / 16, abs=0.01)
    assert entry["cluster_p"]["update"] == entry["cluster_p"]["api"]


def test_updates_split_an_api_and_clusters_reach_only_the_arena_metrics():
    first = [cua(arena_id("m.f", item % 5, item), False) for item in range(10)] + [synthetic("x", False)]
    second = [cua(arena_id("m.f", item % 5, item), item != 0) for item in range(10)] + [synthetic("x", True)]
    report = paired.compare_runs(first, second, 2000, clusters=True)
    clusters = report["cua_documented_upass"]["cluster_p"]
    assert (clusters["api"]["clusters"], clusters["update"]["clusters"]) == (1, 5)
    assert clusters["api"]["p"] == 1.0 and clusters["update"]["p"] < clusters["api"]["p"]
    assert "cluster_p" not in report["mutated"]
    assert all("cluster_p" not in entry for entry in paired.compare_runs(first, second, 2000).values())


def test_a_half_keeps_only_its_arena_items():
    ids = [arena_id("m.f", 0, item) for item in range(40)]
    dev = {item for item in ids if code_update_arena.is_dev(item)}
    assert 0 < len(dev) < len(ids)
    rows = [cua(item, True) for item in ids] + [synthetic("x", True)]
    for half, expected in (("dev", len(dev)), ("test", len(ids) - len(dev))):
        report = paired.compare_runs(rows, rows, 100, half=half)
        assert set(report) == {"cua_documented_new_env_pass", "cua_documented_upass"}
        assert report["cua_documented_upass"]["n"] == expected
    with pytest.raises(ValueError):
        paired.compare_runs(rows, rows, 100, half="train")


def test_the_cli_adds_clustered_columns_only_when_asked(tmp_path, capsys):
    ids = [arena_id(f"m.f{item % 3}", item % 2, item) for item in range(12)]
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text("".join(json.dumps(cua(item, False)) + "\n" for item in ids), encoding="utf-8")
    second.write_text("".join(json.dumps(cua(item, True)) + "\n" for item in ids), encoding="utf-8")
    assert paired.main(["--a", str(first), "--b", str(second)]) == 0
    assert "api " not in capsys.readouterr().out
    assert paired.main(["--a", str(first), "--b", str(second), "--clusters", "--resamples", "500"]) == 0
    line = next(row for row in capsys.readouterr().out.splitlines() if row.startswith("cua_documented_upass"))
    assert " api " in line and "(3)" in line and " update " in line and "(6)" in line
