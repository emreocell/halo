"""MBPP (Austin et al., 2021; CC-BY-4.0) as general replay tasks: the pinned Hub files and their conversion.

Only the `train`, `validation` and `prompt` splits of the `full` config are read; the `test` split is never
downloaded. A problem becomes a task when every assert calls one function with literal arguments and compares the
result with a literal, so its cases fit the scorer's stored suites.
"""

import ast
import hashlib
import os
import urllib.error
import urllib.request
import warnings
from pathlib import Path

from docs_over_priors.harness.expectations import Case, Suite, suite_to_data
from docs_over_priors.replay.tasks import MBPP, ReplayTask

REPOSITORY = "google-research-datasets/mbpp"
REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
LICENSE = "CC-BY-4.0"
ATTRIBUTION = (
    "MBPP: Austin, J., Odena, A., Nye, M., Bosma, M., Michalewski, H., Dohan, D., Jiang, E., Cai, C., Terry, M., "
    "Le, Q., Sutton, C. Program Synthesis with Large Language Models. arXiv:2108.07732 (2021). "
    "https://huggingface.co/datasets/google-research-datasets/mbpp, CC-BY-4.0."
)
SPLIT_SHA256 = {
    "train": "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae",
    "validation": "3f0ec060987432d99fe8fb409d31e6c67445b208a01741c5583517c80a10fe80",
    "prompt": "a053e4bb85ceb77430ae80592addb4ca4dc6ba087592f9e04537800ee88b7431",
}
ID_PREFIX = "mbpp-"
DOWNLOAD_TIMEOUT_SECONDS = 120

# Rejection reasons, counted in the task report.
SETUP_CODE = "setup_code"
TEST_SHAPE = "test_shape"
NON_LITERAL = "non_literal"
ENTRY_POINT = "entry_point"
UNENCODABLE = "unencodable"


class Unconvertible(ValueError):
    """An MBPP problem whose tests do not fit a stored suite; `reason` is one of the rejection reasons above."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def split_url(split: str) -> str:
    return f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/full/{split}-00000-of-00001.parquet"


def fetch_split(split: str, cache_dir: Path) -> Path:
    """The pinned parquet file of `split`, downloaded once into `cache_dir`; bytes off the pin are refused."""
    if split not in SPLIT_SHA256:
        raise ValueError(f"MBPP split {split!r} is not used for training")
    path = cache_dir / f"mbpp-{REVISION[:12]}-{split}.parquet"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SPLIT_SHA256[split]:
        return path
    try:
        with urllib.request.urlopen(split_url(split), timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            data = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"cannot download MBPP {split} from {split_url(split)}: {error}") from error
    if hashlib.sha256(data).hexdigest() != SPLIT_SHA256[split]:
        raise RuntimeError(f"MBPP {split} at {REVISION} does not match its pinned sha256 {SPLIT_SHA256[split]}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(data)
    os.replace(partial, path)
    return path


def read_split(path: Path) -> list[dict]:
    """Rows of one parquet file; needs pyarrow, which only this conversion step uses."""
    import pyarrow.parquet  # noqa: PLC0415

    return pyarrow.parquet.read_table(path).to_pylist()


def _parse_assert(line: str) -> tuple[str, list, object]:
    """(called function, literal arguments, literal expected value) of `assert f(...) == value`, `assert f(...)`,
    `assert not f(...)` or `assert f(...) is True/False/None`."""
    try:
        (statement,) = ast.parse(line.strip()).body
    except (SyntaxError, ValueError) as error:
        raise Unconvertible(TEST_SHAPE, f"not one statement: {line!r}") from error
    if not isinstance(statement, ast.Assert):
        raise Unconvertible(TEST_SHAPE, f"not an assert: {line!r}")
    test = statement.test
    if isinstance(test, ast.Compare):
        if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq | ast.Is):
            raise Unconvertible(TEST_SHAPE, f"not one equality: {line!r}")
        call, expected_node = test.left, test.comparators[0]
        if isinstance(test.ops[0], ast.Is) and not (
            isinstance(expected_node, ast.Constant) and expected_node.value in (True, False, None)
        ):
            raise Unconvertible(TEST_SHAPE, f"identity with a non-singleton: {line!r}")
    elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        call, expected_node = test.operand, ast.Constant(False)
    else:
        call, expected_node = test, ast.Constant(True)
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and not call.keywords):
        raise Unconvertible(TEST_SHAPE, f"not a direct call with positional arguments: {line!r}")
    try:
        args = [ast.literal_eval(argument) for argument in call.args]
        expected = ast.literal_eval(expected_node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as error:
        raise Unconvertible(NON_LITERAL, f"{line!r}") from error
    return call.func.id, args, expected


def convert(row: dict, split: str) -> ReplayTask:
    """The task for one MBPP row, its first assert shown as an example; raises Unconvertible when its tests cannot
    be stored as a suite."""
    task_id = f"{ID_PREFIX}{row['task_id']}"
    if row.get("test_setup_code", "").strip():
        raise Unconvertible(SETUP_CODE, task_id)
    tests = [line for line in row["test_list"] if line.strip()]
    if not tests:
        raise Unconvertible(TEST_SHAPE, f"{task_id} has no asserts")
    parsed = [_parse_assert(line) for line in tests]
    names = {name for name, _, _ in parsed}
    if len(names) != 1:
        raise Unconvertible(ENTRY_POINT, f"{task_id} calls {sorted(names)}")
    (name,) = names
    solution = row["code"].replace("\r\n", "\n").strip() + "\n"
    try:
        with warnings.catch_warnings():
            # Many references write regexes as plain strings ("\d"); the escape warning says nothing about the task.
            warnings.simplefilter("ignore", SyntaxWarning)
            module = ast.parse(solution)
    except SyntaxError as error:
        raise Unconvertible(ENTRY_POINT, f"{task_id} reference does not parse: {error}") from error
    definitions = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(definitions) != 1:
        raise Unconvertible(ENTRY_POINT, f"{task_id} reference does not define {name} once at top level")
    suite = Suite(tuple(Case(tuple(args), expected) for _, args, expected in parsed), entry_point=name)
    try:
        data = suite_to_data(suite)
    except (TypeError, ValueError) as error:
        raise Unconvertible(UNENCODABLE, f"{task_id}: {error}") from error
    statement = f"{' '.join(row['text'].split())}\nExample: `{tests[0].strip()}`"
    signature = f"{name}({ast.unparse(definitions[0].args)})"
    return ReplayTask(task_id, MBPP, split, statement, signature, solution, data)
