"""Parity goldens for item generation: every field of fixed items and of two CLI-built datasets, hashed.

A drift names the case and the field (row bytes, doc, prompt, tests, code or meta) that moved. Regenerate on purpose
with `DOP_UPDATE_GOLDEN=1` (see `golden_files`).
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest

from docs_over_priors.build.cli import main, write_jsonl
from docs_over_priors.build.generation import build_control_row, build_row, run_attempt
from docs_over_priors.build.splits import FAMILY_ORDER
from docs_over_priors.tests.golden_files import check_golden, sha256_json, sha256_text

# (split, family, presentation, seed, difficulty, controls): the first seeds of run seed 7 that the filter accepts.
CASES = (
    ("train", "rename", "module", 700000, 1, False),
    ("train", "arg_order", "module", 703000, 2, False),
    ("train", "default_flip", "module", 706000, 3, False),
    ("train", "return_shape", "module", 709000, 4, False),
    ("train", "index_base", "module", 712000, 1, False),
    ("eval", "rename", "module", 1000700000, 2, True),
    ("eval", "arg_order", "module", 1000703000, 3, True),
    ("eval", "default_flip", "module", 1000706000, 4, True),
    ("eval", "return_shape", "module", 1000709000, 1, True),
    ("eval", "index_base", "module", 1000712001, 2, True),
    ("eval", "semantic_tweak", "module", 1000715000, 3, True),
    ("eval", "new_required_arg", "module", 1000718000, 4, True),
    ("eval", "deprecate_replace", "module", 1000721000, 1, True),
    ("eval", "rename", "module", 1000700002, 4, True),
    ("eval", "arg_order", "module", 1000703001, 1, True),
    ("eval", "default_flip", "module", 1000706001, 2, True),
    ("eval", "return_shape", "module", 1000709001, 3, True),
    ("eval", "index_base", "module", 1000712000, 4, True),
    ("eval", "semantic_tweak", "module", 1000715002, 1, True),
    ("eval", "new_required_arg", "module", 1000718002, 2, True),
    ("eval", "deprecate_replace", "module", 1000721001, 3, True),
    ("train", "rename", "in_place", 700000, 1, False),
    ("train", "arg_order", "in_place", 703000, 2, False),
    ("train", "default_flip", "in_place", 706000, 3, False),
    ("train", "return_shape", "in_place", 709000, 4, False),
    ("train", "index_base", "in_place", 712000, 2, False),
    ("eval", "rename", "in_place", 1000700000, 3, True),
    ("eval", "arg_order", "in_place", 1000703000, 4, True),
    ("eval", "default_flip", "in_place", 1000706000, 1, True),
    ("eval", "return_shape", "in_place", 1000709000, 2, True),
    ("eval", "semantic_tweak", "in_place", 1000715002, 3, True),
    ("eval", "new_required_arg", "in_place", 1000718000, 4, True),
    ("eval", "deprecate_replace", "in_place", 1000721000, 1, True),
)
DATASET_ARGUMENTS = {
    "train_n20_d2_controls": ["--split", "train", "--n", "20", "--seed", "0", "--difficulty", "2", "--controls"],
    "eval_n20_d2_controls_mixed": [
        *("--split", "eval", "--n", "20", "--seed", "0", "--difficulty", "2", "--controls"),
        *("--presentation", "mixed"),
    ],
}


def case_id(case: tuple) -> str:
    split, family, presentation, seed, difficulty, _ = case
    return f"{split}/{family}/{presentation}/d{difficulty}/{seed}"


def field_hashes(row: dict, line: str) -> dict[str, str]:
    """Row bytes plus the fields a refactor tends to move on their own."""
    return {
        "row": sha256_text(line),
        "doc": sha256_json(row["doc"]),
        "prompt": sha256_json(row["prompt"]),
        "tests": sha256_json(row["tests"]),
        "code": sha256_json([row["shim_source"], row["reference_solution"], row["naive_solution"]]),
        "meta": sha256_json(row["meta"]),
    }


def row_lines(tmp_path_factory, rows: list[dict]) -> list[str]:
    path = tmp_path_factory.mktemp("rows") / "rows.jsonl"
    write_jsonl(path, rows)
    return path.read_bytes().decode("utf-8").splitlines(keepends=True)


def attempt_rows(case: tuple) -> list[dict]:
    split, family, presentation, seed, difficulty, controls = case
    attempt = run_attempt(family, split, seed, difficulty, controls, presentation)
    assert attempt.verdict.accepted, (case_id(case), attempt.verdict)
    rows = [build_row(family, split, attempt, difficulty)]
    if controls:
        assert attempt.control_verdict is not None
        assert attempt.control_verdict.accepted, (case_id(case), attempt.control_verdict)
        rows.append(build_control_row(rows[0], attempt.item.control))
    return rows


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> dict[str, list[dict]]:
    with ThreadPoolExecutor(max_workers=8) as executor:
        built = list(executor.map(attempt_rows, CASES))
    return {case_id(case): rows for case, rows in zip(CASES, built, strict=True)}


def test_cases_cover_every_family_level_and_presentation():
    assert {case[1] for case in CASES} == set(FAMILY_ORDER)
    assert {case[4] for case in CASES} == {1, 2, 3, 4}
    assert {case[2] for case in CASES} == {"module", "in_place"}
    assert {case[0] for case in CASES} == {"train", "eval"}
    assert any(case[5] for case in CASES)
    assert len({case_id(case) for case in CASES}) == len(CASES)


def test_generated_items_match_the_golden_hashes(generated, tmp_path_factory):
    actual = {}
    for identifier, rows in generated.items():
        lines = row_lines(tmp_path_factory, rows)
        mutated, *control = rows
        entry = {"function": mutated["function"], "id": mutated["id"], "mutated": field_hashes(mutated, lines[0])}
        entry["control"] = field_hashes(control[0], lines[1]) if control else None
        actual[identifier] = entry
    check_golden("item_hashes", actual)


@pytest.mark.parametrize("name", DATASET_ARGUMENTS)
def test_cli_datasets_match_the_golden_bytes(name, tmp_path, capsys):
    out = tmp_path / "items.jsonl"
    assert main([*DATASET_ARGUMENTS[name], "--workers", "8", "--out", str(out)]) == 0
    stdout = capsys.readouterr().out.replace(str(out), "OUT")
    data = out.read_bytes()
    lines = data.decode("utf-8").splitlines(keepends=True)
    ids = [line.split('"', 4)[3] for line in lines]
    actual = {
        "file_sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "row_order_sha256": sha256_json(ids),
        "rows": {row_id: sha256_text(line) for row_id, line in zip(ids, lines, strict=True)},
        "stdout": stdout,
    }
    check_golden(f"dataset_{name}", {name: actual})
