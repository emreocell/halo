"""Ask a Mistral API model to write new general Python tasks, then keep only those that survive our checks.

python -m docs_over_priors.replay.api_tasks generate --count 30 --out-dir DIR     (needs MISTRAL_API_KEY)
python -m docs_over_priors.replay.api_tasks check --raw DIR/raw.jsonl --out-dir DIR

The API model writes a statement, a signature, a reference solution and hidden cases; it never writes a training
answer. Every reference runs only in the sandbox harness, against the model's own cases.
"""

import argparse
import ast
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.harness.expectations import Case, Suite, suite_to_data
from docs_over_priors.replay import api_overlap
from docs_over_priors.replay.tasks import ReplayTask, find_reference_problem, general_replay_tasks

ENDPOINT = "https://api.mistral.ai/v1/chat/completions"
KEY_VARIABLE = "MISTRAL_API_KEY"
DEFAULT_MODEL = "mistral-large-4-0"
# USD per million tokens of Mistral Large 4 (https://docs.mistral.ai/models/mistral-large-4-0).
INPUT_USD_PER_MILLION = 0.7
OUTPUT_USD_PER_MILLION = 2.1
BUDGET_USD = 1.0
TEMPERATURE = 0.8
# Reasoning models spend most of the budget thinking before the JSON answer.
MAX_TOKENS = 16000
# A reasoning reply of 16k tokens can take several minutes.
REQUEST_TIMEOUT_SECONDS = 900
RETRIES = 3
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MIN_CASES, MAX_CASES = 6, 10
SOURCE = "mistral-api"
RAW_FILE = "raw.jsonl"
TASKS_FILE = "tasks.json"
REPORT_FILE = "probe_report.json"
SIGNATURE = re.compile(r"solve\((?:[A-Za-z_]\w*(?:, [A-Za-z_]\w*)*)?\)")
DIFFICULTIES = ("easy", "medium", "medium", "hard")

TOPICS = (
    "text wrapping and column layout",
    "run-length and delta encodings",
    "merging and scheduling intervals",
    "grid and matrix transformations",
    "parsing key=value configuration lines",
    "comparing dotted version strings",
    "number to words and back",
    "bit manipulation on small integers",
    "state machines driven by event lists",
    "tokenizing and evaluating arithmetic expressions",
    "reachability on small edge lists",
    "dynamic programming on sequences",
    "joins and grouping over lists of records",
    "unit and base conversion",
    "check digits and checksums",
    "clock-time arithmetic without dates",
    "histogram bucketing",
    "path normalisation",
    "matching brackets and nested markup",
    "sliding windows over lists",
    "cache eviction simulation",
    "replaying inventory or ledger events",
    "ranking with tie-breaking rules",
    "splitting quoted CSV lines",
    "computing the difference of two sequences",
    "edit distance variants",
    "fixed-point money and rounding",
    "binary search on answers",
    "constrained permutations and combinations",
    "flattening and merging nested dictionaries",
)

SYSTEM_PROMPT = (
    "You write self-contained Python programming tasks for an automatic benchmark. Answer with one JSON object and "
    "nothing else."
)
USER_TEMPLATE = """Write one new Python task about: {topic}. Difficulty: {difficulty}.

Return a JSON object with these keys:
- "prompt": the task statement, one to four sentences. Hidden tests judge the answer, so state every rule they need, \
including empty inputs, ties, ordering and the type of the result. No code, no examples that restate the tests.
- "signature": exactly `solve(...)` with plain parameter names, no annotations or defaults.
- "reference_solution": a correct, readable Python function `solve` using only the standard library, no input, no \
printing, no randomness, no time or file access.
- "cases": {min_cases} to {max_cases} hidden tests, each {{"args": [...], "expected": ...}}. "args" lists the positional \
arguments. Use only JSON values: lists, strings, integers, floats, booleans, null, and objects with string keys. No \
tuples, sets or NaN. Include empty and boundary inputs and at least one tricky case. "expected" is exactly what the \
reference returns.

Avoid textbook exercises (FizzBuzz, palindromes, Fibonacci, two-sum, anagrams). Make the task specific."""


class Rejected(ValueError):
    """A candidate task that cannot be kept; `reason` is the key counted in the report."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def _slug(topic: str) -> str:
    return "-".join(re.findall(r"[a-z]+", topic.lower())[:3])


def _request(model: str, key: str, topic: str, difficulty: str) -> dict:
    body = {
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    topic=topic, difficulty=difficulty, min_cases=MIN_CASES, max_cases=MAX_CASES
                ),
            },
        ],
    }
    request = urllib.request.Request(
        ENDPOINT,
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    for attempt in range(RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUSES or attempt == RETRIES:
                raise RuntimeError(f"Mistral API answered HTTP {error.code} for {topic!r}") from None
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == RETRIES:
                raise RuntimeError(f"Mistral API unreachable for {topic!r}: {type(error).__name__}") from None
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def answer_text(content: object) -> object:
    """The answer of a reply: a plain string as is, or the text chunks of a reasoning model's chunk list without its
    thinking chunks; anything else is returned unchanged so parsing rejects it."""
    if not isinstance(content, list):
        return content
    return "".join(
        chunk["text"]
        for chunk in content
        if isinstance(chunk, dict) and chunk.get("type") == "text" and "text" in chunk
    )


def cost_usd(usage: dict) -> float:
    return (
        usage.get("prompt_tokens", 0) * INPUT_USD_PER_MILLION
        + usage.get("completion_tokens", 0) * OUTPUT_USD_PER_MILLION
    ) / 1e6


def run_generate(args: argparse.Namespace) -> None:
    key = os.environ.get(KEY_VARIABLE)
    if not key:
        raise SystemExit(f"{KEY_VARIABLE} is not set; start this through the key wrapper")
    jobs = [
        (index, TOPICS[index % len(TOPICS)], DIFFICULTIES[index % len(DIFFICULTIES)]) for index in range(args.count)
    ]
    spent = 0.0

    def ask(job: tuple[int, str, str]) -> dict | None:
        nonlocal spent
        index, topic, difficulty = job
        if spent >= args.budget:
            return None
        try:
            reply = _request(args.model, key, topic, difficulty)
        except RuntimeError as error:
            # One lost request must not discard the replies already paid for.
            sys.stderr.write(f"skipped job {index}: {error}\n")
            return None
        usage = reply.get("usage", {})
        spent += cost_usd(usage)
        return {
            "index": index,
            "topic": topic,
            "difficulty": difficulty,
            "model": reply.get("model", args.model),
            "usage": usage,
            "content": answer_text(reply["choices"][0]["message"]["content"]),
        }

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = [record for record in executor.map(ask, jobs) if record is not None]
    write_jsonl(args.out_dir / RAW_FILE, records)
    sys.stdout.write(
        f"requested={len(jobs)} received={len(records)} cost_usd={spent:.4f} out={args.out_dir / RAW_FILE}\n"
    )


def parse_candidate(record: dict) -> ReplayTask:
    """The task in one raw API reply, with its cases stored as a suite; raises Rejected when the reply is unusable."""
    try:
        data = json.loads(record["content"])
    except (KeyError, TypeError, ValueError) as error:
        raise Rejected("not_json", str(error)) from error
    if not isinstance(data, dict):
        raise Rejected("schema", "reply is not an object")
    statement, signature, solution, cases = (
        data.get(key) for key in ("prompt", "signature", "reference_solution", "cases")
    )
    if not all(isinstance(text, str) and text.strip() for text in (statement, signature, solution)):
        raise Rejected("schema", "prompt, signature and reference_solution must be non-empty strings")
    if not isinstance(cases, list) or not all(
        isinstance(case, dict) and isinstance(case.get("args"), list) and "expected" in case for case in cases
    ):
        raise Rejected("schema", "cases must be a list of {args, expected}")
    if not SIGNATURE.fullmatch(signature):
        raise Rejected("signature", signature)
    if not MIN_CASES <= len(cases) <= MAX_CASES:
        raise Rejected("case_count", str(len(cases)))
    arity = len(ast.parse(f"def {signature}: pass").body[0].args.args)
    if any(len(case["args"]) != arity for case in cases):
        raise Rejected("arity", f"{signature} called with other argument counts")
    try:
        tests = suite_to_data(Suite(tuple(Case(tuple(case["args"]), case["expected"]) for case in cases)))
    except (TypeError, ValueError) as error:
        raise Rejected("unencodable", str(error)) from error
    task_id = f"mistral-{_slug(record['topic'])}-{record['index']:02d}"
    return ReplayTask(
        task_id, SOURCE, "generated", " ".join(statement.split()), signature, solution.strip() + "\n", tests
    )


def _task_row(task: ReplayTask, record: dict) -> dict:
    """The task in the general-task JSON schema; the reference solution is for validation, never a training target."""
    return {
        "id": task.id,
        "category": _slug(record["topic"]),
        "difficulty": record["difficulty"],
        "split": "replay",
        "signature": task.signature,
        "prompt": task.statement,
        "reference_solution": task.reference_solution,
        "tests": task.tests,
    }


def validate(records: list[dict], workers: int) -> tuple[list[tuple[ReplayTask, dict]], Counter, list[dict]]:
    """Parse every reply and run each reference in the sandbox; returns the kept (task, record) pairs, the rejection
    counts and one line per rejection."""
    rejected: Counter = Counter()
    notes: list[dict] = []
    parsed: list[tuple[ReplayTask, dict]] = []
    catalog_prompts = {task.statement for task in general_replay_tasks()}
    for record in records:
        try:
            task = parse_candidate(record)
            if task.statement in catalog_prompts or task.statement in {kept.statement for kept, _ in parsed}:
                raise Rejected("duplicate_statement")
        except Rejected as error:
            rejected[error.reason] += 1
            notes.append(
                {"index": record["index"], "topic": record["topic"], "reason": error.reason, "detail": str(error)}
            )
            continue
        parsed.append((task, record))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        problems = list(executor.map(lambda pair: find_reference_problem(pair[0]), parsed))
    kept = []
    for (task, record), problem in zip(parsed, problems, strict=True):
        if problem is None:
            kept.append((task, record))
        else:
            rejected[problem] += 1
            notes.append({"index": record["index"], "topic": record["topic"], "reason": problem, "detail": task.id})
    return kept, rejected, notes


def run_check(args: argparse.Namespace) -> None:
    records = read_jsonl(args.raw)
    kept, rejected, notes = validate(records, args.workers)
    corpora = api_overlap.build_corpora(args.cache_dir, args.humaneval_data)
    tasks = [task for task, _ in kept]
    overlap_report = api_overlap.check_overlap(tasks, corpora)
    flagged = api_overlap.flagged_reasons(overlap_report)
    for task_id, reasons in flagged.items():
        for reason in reasons:
            rejected[f"overlap_{reason}"] += 1
        notes.append({"id": task_id, "reason": "overlap", "detail": reasons})
    clean = [(task, record) for task, record in kept if task.id not in flagged]
    usage = Counter()
    for record in records:
        usage.update({key: value for key, value in record.get("usage", {}).items() if isinstance(value, int)})
    report = {
        "models": sorted({record["model"] for record in records}),
        "replies": len(records),
        "valid_before_overlap": len(kept),
        "kept": len(clean),
        "rejected": dict(sorted(rejected.items())),
        "rejections": notes,
        "tokens": dict(usage),
        "cost_usd": round(cost_usd(usage), 4),
        "overlap": overlap_report,
        "diversity": api_overlap.measure_diversity([task for task, _ in clean], general_replay_tasks()),
        "topics": dict(Counter(record["topic"] for _, record in clean)),
        "difficulties": dict(Counter(record["difficulty"] for _, record in clean)),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / TASKS_FILE).write_text(
        json.dumps([_task_row(task, record) for task, record in clean], indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (args.out_dir / REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(
        f"replies={len(records)} valid={len(kept)} kept={len(clean)} rejected={dict(sorted(rejected.items()))} "
        f"cost_usd={report['cost_usd']}\n"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.replay.api_tasks", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="ask the API model for tasks; writes raw replies")
    generate.add_argument("--count", type=int, default=30)
    generate.add_argument("--model", default=DEFAULT_MODEL)
    generate.add_argument("--budget", type=float, default=BUDGET_USD, help="USD; no new request starts past it")
    generate.add_argument("--workers", type=int, default=4)
    generate.add_argument("--out-dir", type=Path, required=True)
    generate.set_defaults(handler=run_generate)
    check = commands.add_parser("check", help="sandbox-validate raw replies and check overlap and diversity")
    check.add_argument("--raw", type=Path, required=True)
    check.add_argument("--out-dir", type=Path, required=True)
    check.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    check.add_argument("--cache-dir", type=Path, default=Path(tempfile.gettempdir()) / "docs_over_priors_external")
    check.add_argument("--humaneval-data", type=Path, default=None)
    check.set_defaults(handler=run_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.handler(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
