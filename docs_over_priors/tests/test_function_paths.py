import json

import pytest

from docs_over_priors.build import generation
from docs_over_priors.build.conflict_filter import ACCEPTED, Verdict
from docs_over_priors.build.generation import EXCLUDED_FUNCTION_PATH, generate_dataset, run_attempt
from docs_over_priors.build.splits import split_pairs
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.catalog.in_place import IN_PLACE, IN_PLACE_TARGETS, MODULE
from docs_over_priors.data_pipeline import cli
from docs_over_priors.data_pipeline.function_paths import (
    build_cua_paths,
    drop_excluded_items,
    flag_rows,
    item_paths,
    load_paths,
    row_paths,
)
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.pool import POOL_BY_NAME

CUA = frozenset({"re.sub", "re.split", "numpy.argsort", "math.comb", "re.findall", "pandas.concat"})
NOTICE = (
    "Standard library update notice\n\n=== re.sub -> re.replace ===\nUpdate description:\n    renamed\n\n"
    "=== textwrap.wrap ===\nUpdate description:\n    no change\nSee `=== re.split ===` in prose, not a heading."
)


def chat(user: str) -> dict:
    return {"prompt": [{"role": "system", "content": "=== re.findall ==="}, {"role": "user", "content": user}]}


def in_place_item(name: str, family: str = "rename", seed: int = 11):
    """The first in-place item over pool function `name` that the generator builds from `seed` on."""
    for attempt in range(seed, seed + 40):
        try:
            return generate_item(FAMILIES[family], POOL_BY_NAME[name], attempt, 3, split_pairs("train"), IN_PLACE)
        except ValueError:
            continue
    raise AssertionError(f"no in-place {family} item over {name}")


def item_row(item, name: str) -> dict:
    return {"id": f"x-{name}", "function": name, "meta": item.mutated.meta, "prompt": item.mutated.prompt}


def test_a_method_target_is_named_by_its_class_path():
    assert IN_PLACE_TARGETS["sub"].path == "re.sub"
    assert IN_PLACE_TARGETS["contains"].path == "pandas.Series.str.contains"


def test_notice_headings_name_the_real_path_and_a_rename_its_old_one():
    assert row_paths(chat(NOTICE)) == ("re.sub", "textwrap.wrap")


@pytest.mark.parametrize(("name", "family"), [("sub", "rename"), ("split", "default_flip"), ("comb", "arg_order")])
def test_an_in_place_notice_documents_exactly_the_paths_its_plan_calls(name, family):
    item = in_place_item(name, family)
    row = item_row(item, name)
    assert IN_PLACE_TARGETS[name].path in item_paths(row)
    assert set(row_paths(row)) == set(item_paths(row))


def test_items_calling_an_excluded_path_are_dropped_and_lib_api_items_kept():
    hit = item_row(in_place_item("sub"), "sub")
    clear = item_row(in_place_item("indent"), "indent")
    module = {"id": "m", "function": "sub", "meta": {"steps": [{"function": "sub"}]}}
    kept, dropped = drop_excluded_items([hit, clear, module], CUA)
    assert [item["id"] for item in kept] == ["x-indent", "m"]
    assert dropped == {"x-sub": ("re.sub",)}


def test_flag_rows_counts_each_row_once_and_each_path_per_row():
    rows = [chat(NOTICE), chat("=== re.sub ===\n=== re.split ==="), chat("=== textwrap.wrap ==="), chat("no notice")]
    report = flag_rows(rows, CUA)
    assert report["rows"] == 4 and report["flagged_rows"] == 2
    assert report["flagged"] == {0: ["re.sub"], 1: ["re.sub", "re.split"]}
    assert report["rows_by_path"] == {"re.sub": 2, "re.split": 1}


def test_cua_paths_come_from_api_path_and_a_malformed_list_is_refused(tmp_path):
    arena = [
        {"update": {"api_path": "re.sub"}},
        {"update": {"api_path": "math.comb"}},
        {"update": {"api_path": "re.sub"}},
    ]
    assert build_cua_paths(arena) == ["math.comb", "re.sub"]
    for bad in ([], {"paths": ["re.sub"]}, ["sub"]):
        (tmp_path / "bad.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_paths(tmp_path / "bad.json")


def test_exclude_paths_command_writes_the_kept_rows_and_the_report(tmp_path):
    rows = [chat(NOTICE), chat("=== textwrap.wrap ==="), chat("=== math.comb ===")]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "arena.jsonl").write_text("".join(json.dumps({"update": {"api_path": p}}) + "\n" for p in sorted(CUA)))
    cli.main(["cua-paths", "--arena", str(tmp_path / "arena.jsonl"), "--out", str(tmp_path / "paths.json")])
    cli.main(
        ["exclude-paths", "--paths", str(tmp_path / "paths.json"), "--rows", str(tmp_path / "rows.jsonl")]
        + ["--out", str(tmp_path / "kept.jsonl"), "--report", str(tmp_path / "report.json")]
    )
    kept = [json.loads(line) for line in (tmp_path / "kept.jsonl").read_text().splitlines()]
    assert kept == [rows[1]]
    assert json.loads((tmp_path / "report.json").read_text())["flagged"] == {"0": ["re.sub"], "2": ["math.comb"]}


def find_seed(family: str, presentation: str, path: str) -> int:
    """A train seed whose `presentation` attempt of `family` draws a plan calling `path`."""
    for seed in range(200):
        attempt = run_attempt(family, "train", seed, 3, False, presentation, excluded_paths=frozenset({path}))
        if attempt.verdict.reason == EXCLUDED_FUNCTION_PATH:
            return seed
    raise AssertionError(f"no {presentation} {family} attempt over {path}")


def test_the_generator_rejects_an_excluded_in_place_plan_before_the_sandbox_only_when_asked(monkeypatch):
    checked = []

    def fake_check(item):
        checked.append(item)
        return Verdict(reason=ACCEPTED)

    monkeypatch.setattr(generation, "check_conflict", fake_check)
    seed = find_seed("rename", IN_PLACE, "re.sub")
    checked.clear()
    excluded = run_attempt("rename", "train", seed, 3, False, IN_PLACE, excluded_paths=CUA)
    assert excluded.verdict.reason == EXCLUDED_FUNCTION_PATH and "re.sub" in excluded.verdict.detail
    assert excluded.item is None and not checked
    default = run_attempt("rename", "train", seed, 3, False, IN_PLACE)
    assert default.verdict.accepted and len(checked) == 1


def test_the_generator_never_excludes_a_lib_api_attempt(monkeypatch):
    monkeypatch.setattr(generation, "check_conflict", lambda item: Verdict(reason=ACCEPTED))
    every_path = frozenset(target.path for target in IN_PLACE_TARGETS.values())
    for seed in range(5):
        attempt = run_attempt("rename", "train", seed, 3, False, MODULE, excluded_paths=every_path)
        assert attempt.verdict.reason != EXCLUDED_FUNCTION_PATH


def test_datasets_drops_excluded_items_with_their_samples_and_scores(tmp_path, capsys):
    items, _ = generate_dataset("train", 4, 0, 4, 1, False, IN_PLACE)
    target = item_paths(items[0])[0]
    excluded = {item["id"] for item in items if target in item_paths(item)}
    assert 0 < len(excluded) < len(items)
    write_jsonl(tmp_path / "items.jsonl", items)
    write_jsonl(tmp_path / "samples.jsonl", [{"id": item["id"], "completions": ["x", "y"]} for item in items])
    scores = [
        {"id": item["id"], "index": index, "passed": False, "status": "failed"} for item in items for index in (0, 1)
    ]
    write_jsonl(tmp_path / "scores.jsonl", scores)
    (tmp_path / "paths.json").write_text(json.dumps([target]))
    argv = ["datasets", "--items", str(tmp_path / "items.jsonl"), "--samples", str(tmp_path / "samples.jsonl")]
    argv += ["--scores", str(tmp_path / "scores.jsonl"), "--out-dir", str(tmp_path / "out")]
    assert cli.main([*argv, "--exclude-function-paths", str(tmp_path / "paths.json")]) == 0
    assert f"excluded_function_path_items={len(excluded)}" in capsys.readouterr().out
    references = read_jsonl(tmp_path / "out" / "reference_sft.jsonl")
    assert len(references) == len(items) - len(excluded)
    excluded_prompts = [item["prompt"] for item in items if item["id"] in excluded]
    assert not any(row["prompt"][:-1] == prompt for row in references for prompt in excluded_prompts)
