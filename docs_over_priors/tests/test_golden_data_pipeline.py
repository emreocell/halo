"""Parity goldens for the data pipeline: the bytes every command writes from a tiny fixed items, samples and scores set.

The inputs are written here by hand, so a drift in item generation cannot move these goldens. Regenerate on purpose
with `DOP_UPDATE_GOLDEN=1` (see `golden_files`).
"""

from pathlib import Path

import pytest

from docs_over_priors.build.cli import write_jsonl
from docs_over_priors.data_pipeline.cli import main
from docs_over_priors.tests.golden_files import check_golden

TRAIN_STEPS = (
    ("rename", "reject_remainder", 700000, 1),
    ("arg_order", "sub", 703000, 2),
    ("default_flip", "most_common", 706000, 2),
    ("return_shape", "wrap", 709000, 3),
)
EVAL_SEED = 1_000_700_000


def answer(body: str) -> str:
    return f"Here is the solution.\n```python\ndef solve(x):\n    return {body}\n```"


def fake_item(family: str, function: str, seed: int, difficulty: int, split: str = "train") -> dict:
    identifier = f"{family}-{function}-d{difficulty}-{seed}"
    prompt = [
        {"role": "system", "content": "You write Python."},
        {"role": "user", "content": f"Docs for {function}.\nTask {identifier}."},
    ]
    return {
        "id": identifier,
        "seed": seed,
        "split": split,
        "family": family,
        "library": "stdlib",
        "function": function,
        "control": False,
        "doc": f"Docs for {function}.",
        "prompt": prompt,
        "shim_source": f"def {function}():\n    return {seed}\n",
        "tests": {"compare": "exact", "cases": [{"args": [1], "expected": 2}]},
        "reference_solution": f"def solve(x):\n    return x * {difficulty}  # {function}\n",
        "naive_solution": "def solve(x):\n    return x\n",
        "meta": {"difficulty": difficulty, "steps": [{"family": family, "function": function}], "family_seen": True},
    }


ITEMS = [fake_item(*step) for step in TRAIN_STEPS]
EVAL_ITEMS = [fake_item("semantic_tweak", "fmod", EVAL_SEED, 3, "eval")]
# One mixed group, one all-failed, one all-passed with a whitespace-only duplicate, one mixed with two distinct passes.
COMPLETIONS = [
    [answer("1"), answer("2"), "no code here", answer("3")],
    [answer("4"), "```python\nx = (\n```", answer("5"), answer("6")],
    [answer("7"), answer("7").replace("return 7", "return 7  "), answer("8"), answer("9")],
    [answer("10"), answer("11"), answer("12"), answer("11")],
]
VERDICTS = [
    [False, True, False, False],
    [False, False, False, False],
    [True, True, True, True],
    [True, False, True, True],
]
STATUSES = {True: "passed", False: "failed"}


def fixture_files(root: Path) -> dict[str, Path]:
    paths = {name: root / f"{name}.jsonl" for name in ("items", "eval_items", "samples", "scores")}
    write_jsonl(paths["items"], ITEMS)
    write_jsonl(paths["eval_items"], EVAL_ITEMS)
    write_jsonl(
        paths["samples"],
        [{"id": item["id"], "completions": texts} for item, texts in zip(ITEMS, COMPLETIONS, strict=True)],
    )
    write_jsonl(
        paths["scores"],
        [
            {"id": item["id"], "index": index, "passed": passed, "status": STATUSES[passed]}
            for item, verdicts in zip(ITEMS, VERDICTS, strict=True)
            for index, passed in enumerate(verdicts)
        ],
    )
    return paths


def read_outputs(directory: Path, stdout: str, replaced: dict[Path, str]) -> dict[str, str]:
    """Every file under `directory` as text, plus the command's stdout, with the temporary paths masked."""
    for path, label in replaced.items():
        stdout = stdout.replace(str(path), label)
    outputs = {path.name: path.read_bytes().decode("utf-8") for path in sorted(directory.iterdir())}
    return {**outputs, "stdout": stdout}


@pytest.mark.parametrize(
    ("name", "with_eval_items", "caps"),
    [("default", True, []), ("caps", False, ["--max-per-prompt", "1", "--easy-max-per-prompt", "0"])],
)
def test_datasets_command_bytes_match_the_golden_file(name, with_eval_items, caps, tmp_path, capsys):
    paths = fixture_files(tmp_path)
    out_dir = tmp_path / "out"
    eval_items = ["--eval-items", str(paths["eval_items"])] if with_eval_items else []
    argv = ["datasets", "--items", str(paths["items"]), "--samples", str(paths["samples"])]
    assert main([*argv, "--scores", str(paths["scores"]), "--out-dir", str(out_dir), *eval_items, *caps]) == 0
    outputs = read_outputs(out_dir, capsys.readouterr().out, {out_dir: "OUT"})
    check_golden(f"data_pipeline_datasets_{name}", outputs)


def test_stage_input_commands_bytes_match_the_golden_file(tmp_path, capsys):
    paths = fixture_files(tmp_path)
    prompts, score_input = tmp_path / "stage" / "prompts.jsonl", tmp_path / "stage" / "score_input.jsonl"
    assert main(["prompts", "--items", str(paths["items"]), "--out", str(prompts)]) == 0
    first = capsys.readouterr().out
    assert (
        main(
            [
                "score-input",
                "--items",
                str(paths["items"]),
                "--samples",
                str(paths["samples"]),
                "--out",
                str(score_input),
            ]
        )
        == 0
    )
    second = capsys.readouterr().out
    outputs = read_outputs(prompts.parent, first + second, {prompts: "PROMPTS", score_input: "SCORE_INPUT"})
    check_golden("data_pipeline_stage_inputs", outputs)
