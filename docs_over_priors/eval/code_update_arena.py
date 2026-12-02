"""CodeUpdateArena adapter: an evaluation-only transfer benchmark, never used for training.

CodeUpdateArena (leo-liuzy/CodeUpdateArena, MIT licence; Liu et al., arXiv 2407.06249)
pairs a synthetic update of a library function with a programming task that needs
it. A program is the update's implementation, an optional patch of the real library,
the model's solution and the task's unit tests, executed in a throwaway interpreter.

Headline metric, UPass: every test passes with the update applied (fresh environment)
and at least one test fails without it (stale environment). Also reported: plain
pass in the fresh environment, with the update documented in the prompt and without
it, per package, and the UPass ceiling of the reference solutions. Items whose own
reference solution does not pass in the fresh environment are not scored, and so
are those whose libraries are not installed; both are counted in the output.

Needs network access once for the data (a local copy works through `--cua-data`).

    python -m docs_over_priors.eval.code_update_arena --cua-n 150    # checks the reference solutions only
"""

import argparse
import ast
import hashlib
import importlib
import json
import math
import os
import random
import re
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.harness.containment import IS_WINDOWS, ContainedProcess
from docs_over_priors.harness.sandbox import CappedReader

try:
    import resource
except ImportError:  # Windows has no resource module; the parent applies a Job Object instead.
    resource = None

DATASET_URL = "https://huggingface.co/datasets/leo-liuzy/CodeUpdateArena/resolve/main/arena-ungrouped.jsonl"
DATASET_FILE = "arena-ungrouped.jsonl"
DOWNLOAD_TIMEOUT_SECONDS = 120
DEFAULT_ITEMS = 150
DEFAULT_MAX_NEW_TOKENS = 1024
SAMPLE_SEED = 0

SYSTEM_MESSAGE = "You are an expert Python programmer."
UPDATE_HEADING = "API update (it is already applied to the library used in this task):"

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
MEMORY_BYTES = 8 * 1024**3
FILE_BYTES = 16 * 1024**2
MAX_RESULT_BYTES = 1024 * 1024
MAX_STDERR_BYTES = 4096
MAX_DETAIL_CHARS = 300
DRAIN_SECONDS = 2.0
WILSON_Z = 1.96

MAX_SOURCE_CHARS = 20_000
BANNED_IMPORTS = frozenset(
    {
        "builtins",
        "ctypes",
        "importlib",
        "multiprocessing",
        "os",
        "pathlib",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "sys",
    }
)
BANNED_NAMES = frozenset(
    {"__import__", "breakpoint", "compile", "eval", "exec", "globals", "input", "locals", "open", "vars"}
)
BANNED_ATTRIBUTES = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__code__",
        "__getattribute__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__spec__",
        "__subclasses__",
    }
)
MISSING_MODULE = re.compile(r"No module named '([\w.]+)'")

RAN = "ran"
STAGE_ERROR = "stage_error"
INFRA_STATUSES = frozenset({"timeout", "output_overflow", "crashed"})
STALE_UNRUN = "stale_unrun"
CHILD_COMMAND = (
    "import sys; sys.path.insert(0, {root!r}); "
    "from docs_over_priors.eval.code_update_arena import run_child; run_child()"
)


class ExternalEvalUnavailable(RuntimeError):
    """The benchmark's data cannot be obtained or is not in the expected shape."""


@dataclass(frozen=True)
class Options:
    data_path: Path | None
    cache_dir: Path
    count: int
    max_new_tokens: int
    samples: int = 1


@dataclass(frozen=True)
class ProgramLimits:
    timeout_seconds: float
    memory_bytes: int = MEMORY_BYTES

    @property
    def cpu_seconds(self) -> int:
        return math.ceil(self.timeout_seconds) + 1


@dataclass(frozen=True)
class ProgramRun:
    """`status` is `ran` (stage `done`), `stage_error` (a stage raised), `timeout`, `output_overflow` or `crashed`."""

    status: str
    stage: str
    tests: tuple[tuple[str, bool], ...]
    detail: str

    @property
    def all_passed(self) -> bool:
        return self.status == RAN and bool(self.tests) and all(passed for _, passed in self.tests)

    @property
    def reached_verdict(self) -> bool:
        """False for a timeout, a crash or an output overflow: the program says nothing about the API."""
        return self.status in (RAN, STAGE_ERROR)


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


def options_from_args(args: argparse.Namespace) -> Options:
    cache_dir = args.cua_cache_dir or Path(tempfile.gettempdir()) / "docs_over_priors_external"
    return Options(args.cua_data, cache_dir, args.cua_n, args.cua_max_new_tokens, args.cua_samples)


def load_rows(options: Options) -> tuple[list[dict], str]:
    """Read the dataset (downloading it once into the cache) and return its rows and the file's SHA-256."""
    path = options.data_path or options.cache_dir / DATASET_FILE
    if options.data_path is None and not path.is_file():
        download(path)
    try:
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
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


def build_messages(row: dict, documented: bool) -> list[dict[str, str]]:
    """The chat prompt of one task; with `documented`, the update's text precedes the task."""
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
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": task}]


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
        else:
            continue
        banned = [root for root in roots if root in BANNED_IMPORTS]
        if banned:
            return f"import of '{banned[0]}'"
    visitor = BuiltinUse()
    visitor.visit(tree)
    return f"use of '{visitor.found}'" if visitor.found else ""


# ---- child side: runs inside the throwaway interpreter and must be treated as compromised -------------------------


def run_child() -> None:
    """Entry point of the child interpreter: read one request on stdin, run its program, report on the result fd.

    Containment comes from the parent (process tree kill, wall clock, empty environment, temp working directory),
    the rlimits set here and, for real runs, the container around the whole evaluation. The tests run in this very
    process, so a program written to forge a pass could; the benchmark scores a model's honest attempts.
    """
    request = json.loads(sys.stdin.buffer.readline())
    nonce = request.pop("nonce")
    apply_limits(request["memory_bytes"], request["cpu_seconds"])
    result_fd = isolate_stdio()
    block_network()
    try:
        payload = execute_program(request)
    except (
        BaseException
    ) as error:  # aqg: top-level boundary - a request that cannot even be run is reported, not raised
        payload = {"stage": "child", "tests": [], "error": describe_error(error)}
    data = memoryview(f"{nonce} {json.dumps(payload)}\n".encode())
    while data:
        data = data[os.write(result_fd, data) :]
    # No interpreter shutdown: thread pools and atexit hooks of the libraries under test must not hold the exit.
    os._exit(0)


def apply_limits(memory_bytes: int, cpu_seconds: int) -> None:
    if resource is None:
        return
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_BYTES, FILE_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def isolate_stdio() -> int:
    """Send fds 1 and 2 to the null device and return a private duplicate of the original stdout."""
    result_fd = os.dup(1)
    null_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null_fd, 1)
    os.dup2(null_fd, 2)
    os.close(null_fd)
    sys.stdout = sys.stderr = open(os.devnull, "w")  # noqa: SIM115 - lives as long as the process
    return result_fd


def block_network() -> None:
    def refuse(*_args, **_kwargs):
        raise OSError("network access is disabled")

    socket.socket.connect = socket.socket.connect_ex = refuse
    socket.create_connection = socket.getaddrinfo = refuse


def describe_error(error: BaseException) -> str:
    try:
        text = f"{type(error).__name__}: {error}"
    except BaseException:  # aqg: top-level boundary - an exception's __str__ may raise anything
        text = type(error).__name__
    return text[:MAX_DETAIL_CHARS]


def execute_program(request: dict) -> dict:
    """Run imports, the update, an optional patch, the solution and the tests in one namespace, stage by stage."""
    namespace: dict = {"__name__": "cua_program"}
    stage = "imports"
    try:
        exec(compile(request["imports"], "<imports>", "exec"), namespace)
        stage = "implementation"
        exec(compile(request["implementation"], "<implementation>", "exec"), namespace)
        if request["patched"]:
            stage = "patch"
            patch_library(namespace, request["implementation"], request["api_path"])
        stage = "solution"
        exec(compile(request["solution"], "<solution>", "exec"), namespace)
        stage = "tests"
        exec(compile(request["unit_tests"], "<tests>", "exec"), namespace)
        outcomes = run_tests(namespace, request["unit_tests"])
    except BaseException as error:  # aqg: top-level boundary - candidate code may raise anything
        return {"stage": stage, "tests": [], "error": describe_error(error)}
    return {"stage": "done", "tests": outcomes, "error": ""}


def patch_library(namespace: dict, implementation: str, api_path: str) -> None:
    """Install the update's function at `api_path`; an update that renames the function lands under its own name."""
    defined = [node.name for node in ast.parse(implementation).body if isinstance(node, ast.FunctionDef)]
    if not defined:
        raise ValueError("the update defines no function")
    *parents, attribute = api_path.split(".")
    owner = importlib.import_module(parents[0])
    for part in parents[1:]:
        owner = getattr(owner, part)
    name = attribute if attribute in defined else defined[-1]
    setattr(owner, name, namespace[name])


def run_tests(namespace: dict, unit_tests: str) -> list[list]:
    names = [
        node.name
        for node in ast.parse(unit_tests).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test")
    ]
    outcomes = []
    for name in names:
        try:
            namespace[name]()
            outcomes.append([name, True, ""])
        except BaseException as error:  # aqg: top-level boundary - a test may fail with anything
            outcomes.append([name, False, describe_error(error)])
    return outcomes


# ---- parent side --------------------------------------------------------------------------------------------------


def default_interpreter() -> str:
    # A Windows venv's python.exe is a launcher that starts the real interpreter as a second process, which the
    # Job Object's process cap would refuse.
    return sys._base_executable if IS_WINDOWS else sys.executable


def limits_for(package: str) -> ProgramLimits:
    return ProgramLimits(HEAVY_TIMEOUT_SECONDS if package in HEAVY_PACKAGES else FAST_TIMEOUT_SECONDS)


def child_environment(workdir: str) -> dict[str, str]:
    """No inherited variable except the dynamic-loader path; one thread per math library; no GPU."""
    environment = {
        "PYTHONHASHSEED": "0",
        "PYTHONUTF8": "1",
        "TMPDIR": workdir,
        "TEMP": workdir,
        "TMP": workdir,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    if IS_WINDOWS:
        environment["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    elif "LD_LIBRARY_PATH" in os.environ:
        environment["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    return environment


def run_program(
    row: dict, solution: str, patched: bool, limits: ProgramLimits, python: str | None = None
) -> ProgramRun:
    """Execute one assembled program in a fresh child interpreter and decode its report."""
    update = row["update"]
    nonce = secrets.token_hex(16)
    request = {
        "nonce": nonce,
        "imports": row["imports"],
        "implementation": update["implementation"],
        "api_path": update["api_path"],
        "solution": solution,
        "unit_tests": row["unit_tests"],
        "patched": patched,
        "memory_bytes": limits.memory_bytes,
        "cpu_seconds": limits.cpu_seconds,
    }
    root = Path(__file__).resolve().parents[2]
    command = [python or default_interpreter(), "-I", "-B", "-c", CHILD_COMMAND.format(root=str(root))]
    with tempfile.TemporaryDirectory(prefix="dop-cua-", ignore_cleanup_errors=True) as workdir:
        stdout, stderr, status = _run_child(command, workdir, (json.dumps(request) + "\n").encode("utf-8"), limits)
    if status != RAN:
        return ProgramRun(
            status, "", (), f"no result within {limits.timeout_seconds}s" if status == "timeout" else status
        )
    return _decode(stdout, stderr, nonce)


def _run_child(command: list[str], workdir: str, request: bytes, limits: ProgramLimits) -> tuple[bytes, bytes, str]:
    child = ContainedProcess(command, workdir, child_environment(workdir), limits.memory_bytes, limits.cpu_seconds)
    timed_out = False
    try:
        stdout = CappedReader(child.process.stdout, MAX_RESULT_BYTES, on_overflow=child.kill)
        stderr = CappedReader(child.process.stderr, MAX_STDERR_BYTES)
        threading.Thread(target=_feed, args=(child.process.stdin, request), daemon=True).start()
        try:
            child.process.wait(timeout=limits.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
    finally:
        child.close()
    drained = stdout.join(DRAIN_SECONDS) and stderr.join(DRAIN_SECONDS)
    if drained:
        child.process.stdout.close()
        child.process.stderr.close()
    if stdout.overflowed:
        return b"", b"", "output_overflow"
    if timed_out:
        return b"", b"", "timeout"
    if not drained:
        return b"", b"", "crashed"
    return bytes(stdout.data), bytes(stderr.data), RAN


def _feed(stdin, request: bytes) -> None:
    try:
        stdin.write(request)
        stdin.close()
    except OSError:
        pass  # the child died first; its output tells the story


def _decode(stdout: bytes, stderr: bytes, nonce: str) -> ProgramRun:
    try:
        text = stdout.decode("utf-8")
        prefix = f"{nonce} "
        if not text.startswith(prefix) or text.count("\n") != 1 or not text.endswith("\n"):
            raise ValueError("the result channel does not hold exactly one line from the child")
        payload = json.loads(text[len(prefix) :])
        tests = tuple((str(name), bool(passed)) for name, passed, _ in payload["tests"])
        failure = next((f"{name}: {error}" for name, passed, error in payload["tests"] if not passed), "")
        if payload["stage"] != "done":
            return ProgramRun(STAGE_ERROR, str(payload["stage"]), (), str(payload["error"])[:MAX_DETAIL_CHARS])
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        tail = stderr.decode("utf-8", "replace").strip()[-MAX_DETAIL_CHARS:]
        return ProgramRun("crashed", "", (), f"{type(error).__name__}: {error}; {tail}"[:MAX_DETAIL_CHARS])
    return ProgramRun(RAN, "done", tests, failure[:MAX_DETAIL_CHARS])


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
        return ReferenceCheck(False, False, fresh.status if fresh.status in INFRA_STATUSES else "reference_fails")
    stale = run_program(row, row["ref_solution"], False, limits, python)
    if not stale.reached_verdict:
        return ReferenceCheck(True, False, stale_unrun=True)
    return ReferenceCheck(True, not stale.all_passed)


def score_candidate(row: dict, text: str, python: str | None = None) -> CandidateScore:
    """UPass needs every test to pass with the update applied and at least one to fail without it.

    A stale run that times out or crashes proves nothing about the candidate, so it is `stale_unrun`, not a UPass.
    """
    code = extract_solution(text)
    if code is None:
        return CandidateScore("no_code", False, False)
    refusal = screen_candidate(code)
    if refusal:
        return CandidateScore("rejected", False, False, refusal)
    limits = limits_for(row["update"]["package"])
    fresh = run_program(row, code, True, limits, python)
    if not fresh.all_passed:
        return CandidateScore(fresh.status if fresh.status in INFRA_STATUSES else "failed", False, False, fresh.detail)
    stale = run_program(row, code, False, limits, python)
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
    rows, digest = load_rows(options)
    sampled = select_rows(rows, options.count)
    modules = probe_modules()
    checks = check_references(sampled, workers)
    scorable = [row for row in sampled if checks[row["prog_syn_id"]].scorable]
    result = {
        "status": "ok",
        "dataset": {"url": DATASET_URL, "sha256": digest, "rows": len(rows), "sampled": len(sampled)},
        "libraries": modules,
        "references": summarize_references(sampled, checks),
        "conditions": {},
    }
    if not scorable:
        return result
    scores: dict[str, dict[str, CandidateScore]] = {}
    sampled_scores: dict[str, dict[str, list[CandidateScore]]] = {}
    ids = [row["prog_syn_id"] for row in scorable]
    for condition, documented in (("documented", True), ("undocumented", False)):
        prompts = [build_messages(row, documented) for row in scorable]
        by_sample = []
        for sample in range(options.samples):
            # The seed is what makes samples differ; sample 0 keeps the seed of a single-sample run.
            texts = generate(prompts, SAMPLE_SEED + sample, options.max_new_tokens)
            if len(texts) != len(scorable):
                raise ValueError(f"{len(texts)} answers for {len(scorable)} prompts")
            with ThreadPoolExecutor(max_workers=workers) as executor:
                judged = list(executor.map(lambda pair: score_candidate(*pair), zip(scorable, texts, strict=True)))
            by_sample.append(judged)
            if record is not None:
                for row, answer, score in zip(scorable, texts, judged, strict=True):
                    record(_completion_row(row, condition, sample, answer, score, checks[row["prog_syn_id"]]))
        scores[condition] = {key: by_sample[0][index] for index, key in enumerate(ids)}
        sampled_scores[condition] = {key: [judged[index] for judged in by_sample] for index, key in enumerate(ids)}
    result["conditions"] = {name: summarize_condition(condition_scores) for name, condition_scores in scores.items()}
    result["paired"] = summarize_pairs(scores)
    result["by_package"] = summarize_packages(scorable, checks, scores)
    if options.samples > 1:
        result["samples"] = {
            "per_item": options.samples,
            "seeds": [SAMPLE_SEED + sample for sample in range(options.samples)],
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
        prog="python -m docs_over_priors.eval.code_update_arena", description=main.__doc__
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
