"""Select CodeUpdateArena items and score solutions against fresh and stale APIs.

UPass requires a fresh pass and a stale failure. Only items with a passing fresh
reference enter the reported rates.
"""

import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import decode_jsonl_lines
from docs_over_priors.eval import cua_program
from docs_over_priors.eval.cua_program import (
    INTEGRITY_ERROR,
    MAX_DETAIL_CHARS,
    ProgramLimits,
    child_environment,
    default_interpreter,
)
from docs_over_priors.eval.cua_program import RAN as RAN
from docs_over_priors.eval.cua_program import STAGE_ERROR as STAGE_ERROR
from docs_over_priors.eval.cua_program import ProgramRun as ProgramRun
from docs_over_priors.eval.settings import (
    ANSWER_INSTRUCTIONS,
    NO_GUARD,
    NO_INSTRUCTION,
    SYSTEM_GUARDS,
    append_answer_instruction,
    apply_system_guard,
)

DATASET_URL = "https://huggingface.co/datasets/leo-liuzy/CodeUpdateArena/resolve/main/arena-ungrouped.jsonl"
DATASET_FILE = "arena-ungrouped.jsonl"
DOWNLOAD_TIMEOUT_SECONDS = 120
DEFAULT_ITEMS = 150
DEFAULT_MAX_NEW_TOKENS = 1024
SAMPLE_SEED = 0

SYSTEM_MESSAGE = "You are an expert Python programmer."
UPDATE_HEADING = "API update (it is already applied to the library used in this task):"
# Diagnostic prompt styles: the same content reworded and reordered, or the standard turn with no system message.
PROMPT_STYLES = ("standard", "paraphrased", "no-system")
STANDARD_PROMPT, PARAPHRASED_PROMPT, NO_SYSTEM_PROMPT = PROMPT_STYLES
PARAPHRASED_SYSTEM_MESSAGE = "You write correct, complete Python code."
PARAPHRASED_UPDATE_HEADING = (
    "Note: the library has received the following change, and the environment your code runs in already includes it."
)
HALVES = ("dev", "test")
# `documented` skips the undocumented condition (a diagnostic that needs only the documented rates).
CONDITION_SETS = ("both", "documented")

REQUIRED_ROW_FIELDS = (
    "prog_syn_id",
    "problem",
    "solution_signature",
    "imports",
    "unit_tests",
    "ref_solution",
    "update",
)
REQUIRED_UPDATE_FIELDS = (
    "api_path",
    "package",
    "description",
    "docstring",
    "signature",
    "implementation",
    "update_type",
)
PROBE_MODULES = ("numpy", "pandas", "sympy", "torch")
HEAVY_PACKAGES = frozenset(PROBE_MODULES)
FAST_TIMEOUT_SECONDS = 10.0
HEAVY_TIMEOUT_SECONDS = 30.0
MAX_RESULT_BYTES = 1024 * 1024
WILSON_Z = 1.96

MAX_SOURCE_CHARS = 20_000
BANNED_IMPORTS = frozenset(
    {
        "builtins",
        "ctypes",
        "gc",
        "importlib",
        "multiprocessing",
        "os",
        "pathlib",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "sys",
        "weakref",
    }
)
BANNED_NAMES = frozenset(
    {"__import__", "breakpoint", "compile", "eval", "exec", "globals", "input", "locals", "open", "vars"}
)
BANNED_ATTRIBUTES = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__closure__",
        "__code__",
        "__del__",
        "__getattribute__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__spec__",
        "__subclasses__",
        "__traceback__",
        # Frames, closures and the collector: what a candidate would need to rewrite the scorer's state (cua_program).
        "_getframe",
        "ag_frame",
        "cell_contents",
        "cr_frame",
        "currentframe",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "f_trace",
        "get_objects",
        "get_referents",
        "get_referrers",
        "gi_frame",
        "setprofile",
        "settrace",
        "tb_frame",
        "tb_next",
    }
)
ATTRIBUTE_BUILTINS = frozenset({"delattr", "getattr", "setattr"})  # not hasattr: it returns only a bool
MISSING_MODULE = re.compile(r"No module named '([\w.]+)'")
# prog_syn_id: [api path]:[update type]:[update-N]:[prog_syn-M]; an update is the first three parts.
ITEM_ID = re.compile(r"^(?P<update>\[(?P<api>[^\]]+)\]:\[[^\]]+\]:\[update-\d+\]):\[prog_syn-\d+\]$")
CLUSTER_LEVELS = ("api", "update")

INFRA_STATUSES = frozenset({"timeout", "output_overflow", "crashed"})
STALE_UNRUN = "stale_unrun"


class ExternalEvalUnavailable(RuntimeError):
    """The benchmark's data cannot be obtained or is not in the expected shape."""


@dataclass(frozen=True)
class Options:
    data_path: Path | None
    cache_dir: Path
    count: int
    max_new_tokens: int
    samples: int = 1
    answer_instruction: str = NO_INSTRUCTION
    prompt_style: str = STANDARD_PROMPT
    half: str | None = None
    system_guard: str = NO_GUARD
    conditions: str = "both"
    first_seed: int = 0


@dataclass(frozen=True)
class ReferenceCheck:
    """`scorable` is true when the reference passes in the fresh environment; `stale_fails` when it fails there in the stale one.

    `stale_unrun` marks a stale run that timed out or crashed: it counts toward no ceiling.
    """

    scorable: bool
    stale_fails: bool
    reason: str = ""
    missing_module: str = ""
    stale_unrun: bool = False


@dataclass(frozen=True)
class CandidateScore:
    """Status `stale_unrun` is a pass whose stale-environment run timed out or crashed; UPass is undefined for it."""

    status: str
    passed: bool
    upass: bool
    detail: str = ""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("CodeUpdateArena")
    group.add_argument(
        "--cua-n", type=int, default=DEFAULT_ITEMS, help="items to score, sampled with a fixed seed; 0 = all"
    )
    group.add_argument(
        "--cua-data", type=Path, default=None, help=f"local copy of {DATASET_FILE} instead of a download"
    )
    group.add_argument("--cua-cache-dir", type=Path, default=None, help="where the downloaded data is kept")
    group.add_argument("--cua-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    group.add_argument(
        "--cua-samples",
        type=int,
        default=1,
        help="completions per item and condition, sampled with seeds 0, 1, ...; needs --temperature above 0 when > 1",
    )
    group.add_argument(
        "--cua-prompt-style",
        choices=PROMPT_STYLES,
        default=STANDARD_PROMPT,
        help="diagnostic only: `paraphrased` rewords and reorders the prompt; `no-system` drops the system message, "
        "so the chat template adds its own default",
    )
    group.add_argument("--cua-half", choices=HALVES, default=None, help="only the DEV or the TEST half of the items")
    group.add_argument(
        "--cua-system-guard",
        choices=list(SYSTEM_GUARDS),
        default=NO_GUARD,
        help="diagnostic only: append a fixed guard sentence to the system message",
    )
    group.add_argument(
        "--cua-conditions",
        choices=CONDITION_SETS,
        default="both",
        help="diagnostic only: `documented` skips the undocumented condition (no paired block is written)",
    )
    group.add_argument(
        "--cua-first-seed",
        type=int,
        default=0,
        help="sampling seed of the first sample; sample k uses this plus k, so runs whose seed ranges do not overlap share no sample",
    )


def options_from_args(args: argparse.Namespace) -> Options:
    cache_dir = args.cua_cache_dir or Path(tempfile.gettempdir()) / "docs_over_priors_external"
    return Options(
        args.cua_data,
        cache_dir,
        args.cua_n,
        args.cua_max_new_tokens,
        args.cua_samples,
        getattr(args, "answer_instruction", NO_INSTRUCTION),
        getattr(args, "cua_prompt_style", STANDARD_PROMPT),
        getattr(args, "cua_half", None),
        getattr(args, "cua_system_guard", NO_GUARD),
        getattr(args, "cua_conditions", "both"),
        getattr(args, "cua_first_seed", 0),
    )


def load_rows(options: Options) -> tuple[list[dict], str]:
    """Read the dataset (downloading it once into the cache) and return its rows and the file's SHA-256."""
    path = options.data_path or options.cache_dir / DATASET_FILE
    if options.data_path is None and not path.is_file():
        download(path)
    try:
        raw = path.read_bytes()
        rows = decode_jsonl_lines(raw.decode("utf-8").splitlines())
    except (OSError, ValueError) as error:
        raise ExternalEvalUnavailable(f"cannot read CodeUpdateArena data at {path}: {error}") from error
    for row in rows:
        _require_fields(row)
    return rows, hashlib.sha256(raw).hexdigest()


def download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(DATASET_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            partial.write_bytes(response.read())
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ExternalEvalUnavailable(
            f"cannot download CodeUpdateArena from {DATASET_URL} ({type(error).__name__}: {error}); "
            "run with network access or pass --cua-data with a local copy"
        ) from error
    os.replace(partial, path)


def _require_fields(row: dict) -> None:
    missing = [name for name in REQUIRED_ROW_FIELDS if name not in row]
    update = row.get("update")
    if not isinstance(update, dict):
        missing.append("update")
    else:
        missing += [f"update.{name}" for name in REQUIRED_UPDATE_FIELDS if name not in update]
    if missing:
        raise ExternalEvalUnavailable(f"CodeUpdateArena row {row.get('prog_syn_id')!r} lacks fields {missing}")


def select_rows(rows: list[dict], count: int) -> list[dict]:
    """A fixed-seed sample of `count` rows in id order; all rows when `count` is 0 or at least their number."""
    ordered = sorted(rows, key=lambda row: row["prog_syn_id"])
    if count <= 0 or count >= len(ordered):
        return ordered
    chosen = sorted(random.Random(SAMPLE_SEED).sample(range(len(ordered)), count))
    return [ordered[index] for index in chosen]


def is_dev(item_id: str) -> bool:
    """The DEV half: the last hex digit of sha256(id) is even."""
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[-1], 16) % 2 == 0


def resolve_cluster(item_id: str, level: str) -> str:
    """The API path (`api`) or the update (`update`: API path, update type and index) an item id names."""
    match = ITEM_ID.match(item_id)
    if match is None or level not in CLUSTER_LEVELS:
        raise ValueError(f"cannot cluster item {item_id!r} by {level!r}: expected a prog_syn_id and {CLUSTER_LEVELS}")
    return match[level]


def _paraphrased_messages(row: dict, documented: bool) -> list[dict[str, str]]:
    update = row["update"]
    task = (
        "Write a Python function for the problem below. Answer with a single ```python block containing the full "
        f"code, including any imports.\n\nFunction to write:\n{row['solution_signature'].strip()}\n\n"
        f"Problem description:\n{row['problem'].strip()}"
    )
    if documented:
        task += (
            f"\n\n{PARAPHRASED_UPDATE_HEADING}\nNew signature:\n{update['signature'].strip()}\n\n"
            f"{update['description'].strip()}\n\n{update['docstring'].strip()}"
        )
    return [{"role": "system", "content": PARAPHRASED_SYSTEM_MESSAGE}, {"role": "user", "content": task}]


def build_messages(
    row: dict, documented: bool, answer_instruction: str = NO_INSTRUCTION, style: str = STANDARD_PROMPT
) -> list[dict[str, str]]:
    """The chat prompt of one task; with `documented`, the update's text precedes the task, and a named
    `answer_instruction` ends the user turn. A diagnostic `style` other than `standard` changes the wording."""
    if style == PARAPHRASED_PROMPT:
        return append_answer_instruction(_paraphrased_messages(row, documented), answer_instruction)
    if style not in PROMPT_STYLES:
        raise ValueError(f"unknown CodeUpdateArena prompt style {style!r}")
    update = row["update"]
    task = (
        f"Task:\n{row['problem'].strip()}\n\nImplement this function:\n{row['solution_signature'].strip()}\n\n"
        "Reply with one ```python code block that holds the complete code, imports included."
    )
    if documented:
        notes = (
            f"{UPDATE_HEADING}\n{update['description'].strip()}\n\n{update['docstring'].strip()}\n\n"
            f"Signature after the update:\n{update['signature'].strip()}\n\n"
        )
        task = notes + task
    messages = [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": task}]
    if style == NO_SYSTEM_PROMPT:
        messages = messages[1:]
    return append_answer_instruction(messages, answer_instruction)


def extract_solution(text: str) -> str | None:
    """The first ```python block of `text`, else the first untagged block; unterminated fences yield None."""
    blocks: list[tuple[str, str]] = []
    tag: str | None = None
    body: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if tag is None and stripped.startswith("```"):
            tag, body = stripped[3:].strip().lower(), []
        elif tag is not None and stripped == "```":
            blocks.append((tag, "\n".join(body) + "\n"))
            tag = None
        elif tag is not None:
            body.append(line)
    for wanted in (("python", "py", "python3"), ("",)):
        for block_tag, code in blocks:
            if block_tag in wanted:
                return code
    return None


@dataclass
class _Scope:
    bound: set[str]
    declared_global: set[str]


def _parameter_names(arguments: ast.arguments) -> set[str]:
    every = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg]
    return {argument.arg for argument in every if argument is not None}


def _target_names(targets: list[ast.expr]) -> set[str]:
    return {
        node.id
        for target in targets
        for node in ast.walk(target)
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
    }


def _function_scope(arguments: ast.arguments, body: list[ast.stmt]) -> _Scope:
    """What a function binds itself. Nested scopes are skipped: missing a binding only makes the screen stricter."""
    bound, declared_global = _parameter_names(arguments), set()
    pending: list[ast.AST] = list(body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            bound.add(node.id)
        elif isinstance(node, ast.Global):
            declared_global.update(node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            continue
        elif isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        elif isinstance(node, ast.alias):
            bound.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
        pending.extend(ast.iter_child_nodes(node))
    return _Scope(bound - declared_global, declared_global)


class BuiltinUse(ast.NodeVisitor):
    """Finds the first read of a banned builtin that no enclosing function, lambda or comprehension rebinds.

    A parameter named `input` is the parameter, not the builtin; `eval("1")` and `x = eval` read the builtin. Module and
    class level bindings do not shadow, because a conditional one can leave the builtin reachable. Storing to a banned
    name is harmless and allowed.
    """

    def __init__(self) -> None:
        self.scopes: list[_Scope] = []
        self.found = ""

    def _is_local(self, name: str) -> bool:
        for scope in reversed(self.scopes):
            if name in scope.declared_global:
                return False
            if name in scope.bound:
                return True
        return False

    def visit_Name(self, node: ast.Name) -> None:
        banned = isinstance(node.ctx, ast.Load) and node.id in BANNED_NAMES
        if banned and not self.found and not self._is_local(node.id):
            self.found = node.id

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for outer in (*node.decorator_list, node.args, node.returns):
            if outer is not None:
                self.visit(outer)
        self.scopes.append(_function_scope(node.args, node.body))
        for statement in node.body:
            self.visit(statement)
        self.scopes.pop()

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)
        self.scopes.append(_Scope(_parameter_names(node.args), set()))
        self.visit(node.body)
        self.scopes.pop()

    def _visit_comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        self.visit(node.generators[0].iter)  # evaluated in the enclosing scope
        self.scopes.append(_Scope(_target_names([generator.target for generator in node.generators]), set()))
        for index, generator in enumerate(node.generators):
            if index:
                self.visit(generator.iter)
            for part in (generator.target, *generator.ifs):
                self.visit(part)
        for part in (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,):
            self.visit(part)
        self.scopes.pop()

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comprehension


def screen_candidate(code: str) -> str:
    """Reason to refuse `code` before it runs, or an empty string. A syntactic filter is not a security boundary."""
    if len(code) > MAX_SOURCE_CHARS:
        return f"source is longer than {MAX_SOURCE_CHARS} characters"
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        return f"does not parse: {type(error).__name__}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots = [(node.module or "").split(".")[0]]
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRIBUTES:
            return f"attribute '{node.attr}'"
        elif (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "__del__") or (
            isinstance(node, ast.Constant) and node.value == "__del__"
        ):
            return "a finalizer '__del__'"
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ATTRIBUTE_BUILTINS
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in BANNED_ATTRIBUTES
        ):
            return f"attribute '{node.args[1].value}'"
        else:
            continue
        banned = [root for root in roots if root in BANNED_IMPORTS]
        if banned:
            return f"import of '{banned[0]}'"
    visitor = BuiltinUse()
    visitor.visit(tree)
    return f"use of '{visitor.found}'" if visitor.found else ""


def limits_for(package: str) -> ProgramLimits:
    return ProgramLimits(HEAVY_TIMEOUT_SECONDS if package in HEAVY_PACKAGES else FAST_TIMEOUT_SECONDS)


def run_program(
    row: dict, solution: str, patched: bool, limits: ProgramLimits, python: str | None = None
) -> ProgramRun:
    """Assemble a CodeUpdateArena row and run its program."""
    update = row["update"]
    program = {
        "imports": row["imports"],
        "implementation": update["implementation"],
        "api_path": update["api_path"],
        "solution": solution,
        "unit_tests": row["unit_tests"],
        "patched": patched,
    }
    return cua_program.run_program(program, limits, python, max_result_bytes=MAX_RESULT_BYTES)


def probe_modules(python: str | None = None) -> dict[str, str | None]:
    """Version of each heavy library the child interpreter can import (None when it cannot)."""
    code = (
        "import importlib, json, sys\n"
        "found = {}\n"
        "for name in sys.argv[1:]:\n"
        "    try:\n"
        "        found[name] = str(importlib.import_module(name).__version__)\n"
        "    except Exception:\n"
        "        found[name] = None\n"
        "print(json.dumps(found))\n"
    )
    unknown = dict.fromkeys(PROBE_MODULES)
    with tempfile.TemporaryDirectory(prefix="dop-cua-probe-", ignore_cleanup_errors=True) as workdir:
        try:
            done = subprocess.run(
                [python or default_interpreter(), "-I", "-B", "-c", code, *PROBE_MODULES],
                cwd=workdir,
                env=child_environment(workdir),
                capture_output=True,
                text=True,
                timeout=HEAVY_TIMEOUT_SECONDS * len(PROBE_MODULES),
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return unknown
    lines = done.stdout.strip().splitlines()
    try:
        found = json.loads(lines[-1]) if lines else None
    except ValueError:
        return unknown
    return {name: found.get(name) for name in PROBE_MODULES} if isinstance(found, dict) else unknown


def check_reference(row: dict, python: str | None = None) -> ReferenceCheck:
    """Run the reference solution in the fresh and the stale environment."""
    limits = limits_for(row["update"]["package"])
    fresh = run_program(row, row["ref_solution"], True, limits, python)
    if not fresh.all_passed:
        match = MISSING_MODULE.search(fresh.detail)
        if match:
            return ReferenceCheck(False, False, "missing_dependency", match.group(1).split(".")[0])
        reason = fresh.status if fresh.status in INFRA_STATUSES | {INTEGRITY_ERROR} else "reference_fails"
        return ReferenceCheck(False, False, reason)
    stale = run_program(row, row["ref_solution"], False, limits, python)
    if not stale.reached_verdict:
        return ReferenceCheck(True, False, stale_unrun=True)
    return ReferenceCheck(True, not stale.all_passed)


def score_candidate(row: dict, text: str, python: str | None = None) -> CandidateScore:
    """UPass needs every test to pass with the update applied and at least one to fail without it.

    A stale run that times out or crashes proves nothing about the candidate, so it is `stale_unrun`, not a UPass. An
    `integrity_error` in either run (the tests that ran are not the ones sent) fails the sample.
    """
    code = extract_solution(text)
    if code is None:
        return CandidateScore("no_code", False, False)
    refusal = screen_candidate(code)
    if refusal:
        return CandidateScore("rejected", False, False, refusal)
    limits = limits_for(row["update"]["package"])
    fresh = run_program(row, code, True, limits, python)
    if fresh.status == INTEGRITY_ERROR:
        return CandidateScore(INTEGRITY_ERROR, False, False, fresh.detail)
    if not fresh.all_passed:
        return CandidateScore(fresh.status if fresh.status in INFRA_STATUSES else "failed", False, False, fresh.detail)
    stale = run_program(row, code, False, limits, python)
    if stale.status == INTEGRITY_ERROR:
        return CandidateScore(INTEGRITY_ERROR, False, False, f"stale run: {stale.detail}"[:MAX_DETAIL_CHARS])
    if not stale.reached_verdict:
        return CandidateScore(STALE_UNRUN, True, False, f"stale run {stale.status}: {stale.detail}"[:MAX_DETAIL_CHARS])
    return CandidateScore("scored", True, not stale.all_passed)


def wilson_interval(passed: int, total: int) -> tuple[float, float] | None:
    if not total:
        return None
    rate = passed / total
    denominator = 1 + WILSON_Z**2 / total
    centre = (rate + WILSON_Z**2 / (2 * total)) / denominator
    half = WILSON_Z * math.sqrt(rate * (1 - rate) / total + WILSON_Z**2 / (4 * total**2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(passed: int, total: int) -> dict:
    interval = wilson_interval(passed, total)
    return {
        "passed": passed,
        "total": total,
        "rate": passed / total if total else None,
        "wilson95": list(interval) if interval else None,
    }


def summarize_condition(scores: dict[str, CandidateScore]) -> dict:
    values = list(scores.values())
    decided = [score for score in values if score.status != STALE_UNRUN]
    return {
        "pass": _rate(sum(score.passed for score in values), len(values)),
        "upass": _rate(sum(score.upass for score in decided), len(decided)),
        "stale_unrun": len(values) - len(decided),
        "statuses": dict(sorted(Counter(score.status for score in values).items())),
    }


def _pooled_rate(passed: int, total: int) -> dict:
    """No Wilson interval: the samples of one item are not independent, so that interval would be too narrow."""
    return {"passed": passed, "total": total, "rate": passed / total if total else None}


def _item_mean(fractions: list[float]) -> dict:
    """Mean of per-item fractions with a normal 95% interval whose standard error comes from the items."""
    items = len(fractions)
    if not items:
        return {"items": 0, "mean": None, "stderr": None, "ci95": None}
    mean = statistics.fmean(fractions)
    if items == 1:
        return {"items": 1, "mean": mean, "stderr": None, "ci95": None}
    stderr = statistics.stdev(fractions) / math.sqrt(items)
    return {
        "items": items,
        "mean": mean,
        "stderr": stderr,
        "ci95": [max(0.0, mean - WILSON_Z * stderr), min(1.0, mean + WILSON_Z * stderr)],
    }


def summarize_samples(samples: dict[str, list[CandidateScore]]) -> dict:
    """One condition over all its samples per item: pooled rates, per-item fractions and their item-level interval.

    UPass leaves out the samples whose stale run timed out or crashed, as in the single-sample summary.
    """
    flat = [score for scores in samples.values() for score in scores]
    decided = [score for score in flat if score.status != STALE_UNRUN]
    per_item = {}
    for key, scores in samples.items():
        decided_here = [score for score in scores if score.status != STALE_UNRUN]
        per_item[key] = {
            "pass": sum(score.passed for score in scores) / len(scores),
            "upass": sum(score.upass for score in decided_here) / len(decided_here) if decided_here else None,
        }
    upass_fractions = [entry["upass"] for entry in per_item.values() if entry["upass"] is not None]
    return {
        "pass": _pooled_rate(sum(score.passed for score in flat), len(flat)),
        "upass": _pooled_rate(sum(score.upass for score in decided), len(decided)),
        "stale_unrun": len(flat) - len(decided),
        "item_mean": {
            "pass": _item_mean([entry["pass"] for entry in per_item.values()]),
            "upass": _item_mean(upass_fractions),
        },
        "per_item": per_item,
        "statuses": dict(sorted(Counter(score.status for score in flat).items())),
    }


def summarize_packages(
    scorable: list[dict], checks: dict[str, ReferenceCheck], scores: dict[str, dict[str, CandidateScore]]
) -> dict:
    by_package: dict[str, list[dict]] = defaultdict(list)
    for row in scorable:
        by_package[row["update"]["package"]].append(row)
    summary = {}
    for package, rows in sorted(by_package.items()):
        entry = {
            "items": len(rows),
            "reference_upass_ceiling": sum(checks[row["prog_syn_id"]].stale_fails for row in rows),
            "reference_stale_unrun": sum(checks[row["prog_syn_id"]].stale_unrun for row in rows),
            "stale_unrun": {},
        }
        for condition, condition_scores in scores.items():
            members = [condition_scores[row["prog_syn_id"]] for row in rows]
            entry[condition] = {
                "pass": sum(score.passed for score in members),
                "upass": sum(score.upass for score in members),
            }
            entry["stale_unrun"][condition] = sum(score.status == STALE_UNRUN for score in members)
        summary[package] = entry
    return summary


def summarize_pairs(scores: dict[str, dict[str, CandidateScore]]) -> dict:
    documented, undocumented = scores["documented"], scores["undocumented"]
    undecided = {key for key in documented if STALE_UNRUN in (documented[key].status, undocumented[key].status)}
    pairs = {}
    for name in ("passed", "upass"):
        keys = [key for key in documented if name == "passed" or key not in undecided]
        pairs[name] = {
            "documented_only": sum(
                getattr(documented[key], name) and not getattr(undocumented[key], name) for key in keys
            ),
            "undocumented_only": sum(
                getattr(undocumented[key], name) and not getattr(documented[key], name) for key in keys
            ),
            "both": sum(getattr(documented[key], name) and getattr(undocumented[key], name) for key in keys),
        }
    pairs["upass_excluded_stale_unrun"] = len(undecided)
    return pairs


def check_references(rows: list[dict], workers: int, python: str | None = None) -> dict[str, ReferenceCheck]:
    with ThreadPoolExecutor(max_workers=workers) as executor:
        checks = list(executor.map(lambda row: check_reference(row, python), rows))
    return {row["prog_syn_id"]: check for row, check in zip(rows, checks, strict=True)}


def summarize_references(rows: list[dict], checks: dict[str, ReferenceCheck]) -> dict:
    unscorable = Counter(check.reason for check in checks.values() if not check.scorable)
    return {
        "sampled": len(rows),
        "scorable": sum(check.scorable for check in checks.values()),
        "unscorable": dict(sorted(unscorable.items())),
        "missing_modules": dict(
            sorted(Counter(c.missing_module for c in checks.values() if c.missing_module).items())
        ),
        "upass_ceiling": sum(check.scorable and check.stale_fails for check in checks.values()),
        "stale_unrun": sum(check.stale_unrun for check in checks.values()),
    }


def run(
    options: Options,
    generate: Callable[[list[list[dict]], int, int], list[str]],
    workers: int,
    *,
    record: Callable[[dict], None] | None = None,
) -> dict:
    """Score the documented and the undocumented condition on the items whose reference solution passes.

    `generate(prompts, seed, max_new_tokens)` returns one answer text per prompt and is called once per condition and
    sample. The `pass` and `upass` blocks describe sample 0; with more samples a `samples` block pools all of them.
    Raises ExternalEvalUnavailable when the data cannot be obtained.
    """
    if options.samples < 1:
        raise ValueError("samples must be at least 1")
    if options.first_seed < 0:
        raise ValueError("first_seed must be non-negative")
    rows, digest = load_rows(options)
    sampled = select_rows(rows, options.count)
    if options.half is not None:
        sampled = [row for row in sampled if is_dev(row["prog_syn_id"]) == (options.half == "dev")]
    modules = probe_modules()
    checks = check_references(sampled, workers)
    scorable = [row for row in sampled if checks[row["prog_syn_id"]].scorable]
    result = {
        "status": "ok",
        "dataset": {"url": DATASET_URL, "sha256": digest, "rows": len(rows), "sampled": len(sampled)},
        "libraries": modules,
        "answer_instruction": {
            "name": options.answer_instruction,
            "text": ANSWER_INSTRUCTIONS[options.answer_instruction],
        },
        "references": summarize_references(sampled, checks),
        "conditions": {},
    }
    if options.prompt_style != STANDARD_PROMPT:
        result["prompt_style"] = options.prompt_style
    if options.half is not None:
        result["half"] = options.half
    if options.system_guard != NO_GUARD:
        result["system_guard"] = {"name": options.system_guard, "text": SYSTEM_GUARDS[options.system_guard]}
    if options.conditions != "both":
        result["conditions_run"] = options.conditions
    if options.first_seed:
        result["first_seed"] = options.first_seed
    if not scorable:
        return result
    scores: dict[str, dict[str, CandidateScore]] = {}
    sampled_scores: dict[str, dict[str, list[CandidateScore]]] = {}
    ids = [row["prog_syn_id"] for row in scorable]
    conditions = (("documented", True), ("undocumented", False))[: 1 if options.conditions == "documented" else 2]
    for condition, documented in conditions:
        prompts = [
            apply_system_guard(
                build_messages(row, documented, options.answer_instruction, options.prompt_style),
                options.system_guard,
            )
            for row in scorable
        ]
        by_sample = []
        for sample in range(options.samples):
            # The seed is what makes samples differ; sample 0 keeps the seed of a single-sample run.
            texts = generate(prompts, SAMPLE_SEED + options.first_seed + sample, options.max_new_tokens)
            if len(texts) != len(scorable):
                raise ValueError(f"{len(texts)} answers for {len(scorable)} prompts")
            with ThreadPoolExecutor(max_workers=workers) as executor:
                judged = list(executor.map(lambda pair: score_candidate(*pair), zip(scorable, texts, strict=True)))
            by_sample.append(judged)
            if record is not None:
                for row, answer, score in zip(scorable, texts, judged, strict=True):
                    completion = _completion_row(row, condition, sample, answer, score, checks[row["prog_syn_id"]])
                    if options.prompt_style != STANDARD_PROMPT:
                        completion["prompt_style"] = options.prompt_style
                    if options.system_guard != NO_GUARD:
                        completion["system_guard"] = options.system_guard
                    record(completion)
        scores[condition] = {key: by_sample[0][index] for index, key in enumerate(ids)}
        sampled_scores[condition] = {key: [judged[index] for judged in by_sample] for index, key in enumerate(ids)}
    result["conditions"] = {name: summarize_condition(condition_scores) for name, condition_scores in scores.items()}
    if len(scores) == 2:
        result["paired"] = summarize_pairs(scores)
    result["by_package"] = summarize_packages(scorable, checks, scores)
    if options.samples > 1:
        result["samples"] = {
            "per_item": options.samples,
            "seeds": [SAMPLE_SEED + options.first_seed + sample for sample in range(options.samples)],
            "conditions": {name: summarize_samples(by_item) for name, by_item in sampled_scores.items()},
        }
    return result


def _completion_row(
    row: dict, condition: str, sample: int, text: str, score: CandidateScore, check: ReferenceCheck
) -> dict:
    update = row["update"]
    return {
        "benchmark": "code_update_arena",
        "id": row["prog_syn_id"],
        "package": update["package"],
        "update_type": update["update_type"],
        "api_path": update["api_path"],
        "signature": update["signature"],
        "condition": condition,
        "sample": sample,
        "status": score.status,
        "error": next(iter(score.detail.splitlines()), ""),
        "text": text,
        "code": extract_solution(text),
        "new_all": score.passed,
        "old_all": None if score.status == STALE_UNRUN or not score.passed else not score.upass,
        "stale_unrun": score.status == STALE_UNRUN,
        "upass": score.upass,
        "reference_upass": check.stale_fails,
    }


def format_summary(result: dict) -> str:
    if result["status"] == "skipped":
        return f"code_update_arena: SKIPPED ({result['reason']})"
    references = result["references"]
    available = [name for name, version in result["libraries"].items() if version]
    lines = [
        f"code_update_arena (evaluation only): sampled {references['sampled']}, scorable {references['scorable']}, "
        f"unscorable {references['unscorable']}, missing modules {references['missing_modules']}, "
        f"UPass ceiling of the references {references['upass_ceiling']} "
        f"(stale run unavailable for {references['stale_unrun']}); heavy libraries importable: {available or 'none'}"
    ]
    for name, condition in result["conditions"].items():
        line = f"  {name:<13} {_describe('pass', condition['pass'])}  {_describe('UPass', condition['upass'])}"
        if condition["stale_unrun"]:
            line += f"  ({condition['stale_unrun']} stale-run timeouts or crashes excluded from the UPass total)"
        lines.append(line)
    samples = result.get("samples")
    if samples:
        lines.append(f"  pooled over {samples['per_item']} samples per item (interval from the items):")
        for name, condition in samples["conditions"].items():
            lines.append(
                f"  {name:<13} {_describe_pooled('pass', condition, 'pass')}  {_describe_pooled('UPass', condition, 'upass')}"
            )
    return "\n".join(lines)


def _describe_pooled(label: str, condition: dict, kind: str) -> str:
    rate, interval = condition[kind], condition["item_mean"][kind]["ci95"]
    if rate["rate"] is None:
        return f"{label} n/a"
    text = f"{label} {rate['passed']}/{rate['total']} = {rate['rate']:.1%}"
    return f"{text} [{interval[0]:.0%}-{interval[1]:.0%}]" if interval else text


def _describe(label: str, rate: dict) -> str:
    if rate["rate"] is None:
        return f"{label} n/a"
    low, high = rate["wilson95"]
    return f"{label} {rate['passed']}/{rate['total']} = {rate['rate']:.1%} [{low:.0%}-{high:.0%}]"


def main(argv: list[str] | None = None) -> int:
    """Check that the evaluator reproduces the benchmark's own reference solutions in this environment."""
    parser = argparse.ArgumentParser(
        prog="python -m docs_over_priors.eval.code_update_arena",
        description=main.__doc__,
        epilog="Example: python -m docs_over_priors.eval.code_update_arena --cua-n 150",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        options = options_from_args(args)
        rows, _ = load_rows(options)
        sampled = select_rows(rows, options.count)
        checks = check_references(sampled, args.workers)
    except ExternalEvalUnavailable as error:
        sys.stderr.write(f"code_update_arena unavailable: {error}\n")
        return 3
    sys.stdout.write(
        json.dumps({"libraries": probe_modules(), **summarize_references(sampled, checks)}, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
