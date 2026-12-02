"""Score a model on OpenAI HumanEval (MIT) as an evaluation-only regression check on general coding.

    python -m docs_over_priors.eval.run_eval --model <model> --external humaneval

The model completes each function in one python block under the eval's system message. The prompt's own source runs
first, so its imports and helper functions exist as in the standard protocol, then the answer, then the dataset's
`check(entry_point)` in the CUA program runner. A problem whose canonical solution does not pass in this sandbox
(a banned import or builtin) is left out and listed.
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.jsonl import decode_jsonl_lines
from docs_over_priors.eval import cua_program
from docs_over_priors.eval.code_update_arena import ExternalEvalUnavailable
from docs_over_priors.eval.cua_program import RAN, STAGE_ERROR, ProgramLimits
from docs_over_priors.eval.pass_rates import describe_rate, rate_summary
from docs_over_priors.harness.extraction import extract_code_block
from docs_over_priors.harness.screening import find_violations

NAME = "humaneval"
REVISION = "b9453e8f1865df0a0057a1383767caa400acfbcf"
DATASET_URL = f"https://raw.githubusercontent.com/openai/human-eval/{REVISION}/data/HumanEval.jsonl.gz"
DATASET_FILE = "HumanEval.jsonl.gz"
PINNED_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
LICENSE = "MIT"
DOWNLOAD_TIMEOUT_SECONDS = 120
DEFAULT_MAX_NEW_TOKENS = 1024
SAMPLE_SEED = 0
TIMEOUT_SECONDS = 10.0
MAX_RESULT_BYTES = 1024 * 1024
MAX_DETAIL_CHARS = 300
REQUIRED_FIELDS = ("task_id", "prompt", "entry_point", "canonical_solution", "test")
INSTRUCTION = "Complete the following Python function and answer with a single ```python code block."

PASSED = "passed"
FAILED = "failed"
ERROR = "error"
INFRA_STATUSES = frozenset({"timeout", "output_overflow", "crashed"})


@dataclass(frozen=True)
class Options:
    data_path: Path | None
    cache_dir: Path
    max_new_tokens: int
    samples: int = 1


@dataclass(frozen=True)
class Verdict:
    """`status` is `passed`, `failed` (a check raised), `error` (the program raised before the check), `no_code`,
    `syntax_error`, `rejected` (screened out before running) or a transport outcome (`timeout`, `crashed`, ...)."""

    status: str
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status == PASSED


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("HumanEval")
    group.add_argument(
        "--humaneval-data", type=Path, default=None, help=f"local copy of {DATASET_FILE} (or its .jsonl) to use"
    )
    group.add_argument("--humaneval-cache-dir", type=Path, default=None, help="where the downloaded data is kept")
    group.add_argument("--humaneval-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    group.add_argument(
        "--humaneval-samples",
        type=int,
        default=1,
        help="completions per problem, sampled with seeds 0, 1, ...; needs --temperature above 0 when > 1",
    )


def options_from_args(args: argparse.Namespace) -> Options:
    cache_dir = args.humaneval_cache_dir or Path(tempfile.gettempdir()) / "docs_over_priors_external"
    return Options(args.humaneval_data, cache_dir, args.humaneval_max_new_tokens, args.humaneval_samples)


def load_problems(options: Options) -> tuple[list[dict], str]:
    """Read the dataset (downloading the pinned file once into the cache) and return its rows and the file's SHA-256."""
    path = options.data_path or options.cache_dir / DATASET_FILE
    if options.data_path is None and not path.is_file():
        download(path)
    try:
        raw = path.read_bytes()
        text = (gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode("utf-8")
        rows = decode_jsonl_lines(text.splitlines())
    except (OSError, ValueError, EOFError) as error:
        raise ExternalEvalUnavailable(f"cannot read HumanEval data at {path}: {error}") from error
    for row in rows:
        missing = [name for name in REQUIRED_FIELDS if not isinstance(row.get(name), str)]
        if missing:
            raise ExternalEvalUnavailable(f"HumanEval row {row.get('task_id')!r} lacks string fields {missing}")
    if len({row["task_id"] for row in rows}) != len(rows):
        raise ExternalEvalUnavailable("HumanEval data repeats a task_id")
    return sorted(rows, key=lambda row: int(row["task_id"].rsplit("/", 1)[-1])), hashlib.sha256(raw).hexdigest()


def download(path: Path) -> None:
    """Fetch the pinned file; bytes that differ from the pinned hash are refused, never cached."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(DATASET_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            data = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ExternalEvalUnavailable(
            f"cannot download HumanEval from {DATASET_URL} ({type(error).__name__}: {error}); "
            "run with network access or pass --humaneval-data with a local copy"
        ) from error
    if hashlib.sha256(data).hexdigest() != PINNED_SHA256:
        raise ExternalEvalUnavailable(f"the download from {DATASET_URL} does not match sha256 {PINNED_SHA256}")
    partial.write_bytes(data)
    os.replace(partial, path)


def build_messages(problem: dict) -> list[dict[str, str]]:
    task = f"{INSTRUCTION}\n\n```python\n{problem['prompt'].rstrip()}\n```"
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": task}]


def run_check(problem: dict, solution: str, limits: ProgramLimits | None = None) -> cua_program.ProgramRun:
    """Run `solution` after the problem's prompt and call the dataset's `check` on the entry point."""
    program = {
        "imports": problem["prompt"],
        "implementation": "",
        "api_path": "",
        "solution": solution,
        "unit_tests": f"{problem['test']}\n\ndef test_humaneval():\n    check({problem['entry_point']})\n",
        "patched": False,
    }
    return cua_program.run_program(
        program, limits or ProgramLimits(TIMEOUT_SECONDS), None, max_result_bytes=MAX_RESULT_BYTES
    )


def judge_code(problem: dict, code: str, limits: ProgramLimits | None = None) -> Verdict:
    """Screen `code` with the harness allowlist, then run it against the problem's check."""
    try:
        violations = find_violations(code)
    except SyntaxError as error:
        return Verdict("syntax_error", str(error))
    except ValueError as error:
        return Verdict("rejected", str(error))
    if violations:
        return Verdict("rejected", "; ".join(violations[:3]))
    run = run_check(problem, code, limits)
    if run.status in INFRA_STATUSES:
        return Verdict(run.status, run.detail)
    if run.status == STAGE_ERROR:
        return Verdict(ERROR, f"{run.stage}: {run.detail}"[:MAX_DETAIL_CHARS])
    if run.status == RAN and run.all_passed:
        return Verdict(PASSED)
    return Verdict(FAILED, run.detail)


def score_candidate(problem: dict, text: str, limits: ProgramLimits | None = None) -> Verdict:
    code = extract_code_block(text)
    if code is None:
        return Verdict("no_code", "expected exactly one ```python block")
    return judge_code(problem, code, limits)


def check_canonical(problem: dict) -> Verdict:
    return judge_code(problem, problem["prompt"] + problem["canonical_solution"])


def check_references(problems: list[dict], workers: int) -> dict[str, Verdict]:
    with ThreadPoolExecutor(max_workers=workers) as executor:
        verdicts = list(executor.map(check_canonical, problems))
    return {problem["task_id"]: verdict for problem, verdict in zip(problems, verdicts, strict=True)}


def summarize_references(problems: list[dict], references: dict[str, Verdict]) -> dict:
    """The ceiling: how many canonical solutions pass in this sandbox, and why each other one cannot run."""
    return {
        "problems": len(problems),
        "ceiling": sum(verdict.passed for verdict in references.values()),
        "unscorable": {
            task_id: {"status": verdict.status, "detail": verdict.detail}
            for task_id, verdict in references.items()
            if not verdict.passed
        },
    }


def run(
    options: Options,
    generate: Callable[[list[list[dict]], int, int], list[str]],
    workers: int,
    *,
    record: Callable[[dict], None] | None = None,
) -> dict:
    """Pass@1 on the problems whose canonical solution passes here; `pass_at_1` describes sample 0.

    With more samples a `samples` block adds the pooled pass rate and pass@K. Raises ExternalEvalUnavailable when the
    data cannot be obtained.
    """
    if options.samples < 1:
        raise ValueError("samples must be at least 1")
    problems, digest = load_problems(options)
    references = check_references(problems, workers)
    scorable = [problem for problem in problems if references[problem["task_id"]].passed]
    result = {
        "status": "ok",
        "eval_only": True,
        "dataset": {
            "name": "openai/human-eval",
            "license": LICENSE,
            "url": DATASET_URL,
            "revision": REVISION,
            "sha256": digest,
            "pinned_sha256": PINNED_SHA256,
            "matches_pin": digest == PINNED_SHA256,
        },
        "references": summarize_references(problems, references),
        "n": len(scorable),
        "max_new_tokens": options.max_new_tokens,
    }
    prompts = [build_messages(problem) for problem in scorable]
    by_sample: list[list[Verdict]] = []
    for sample in range(options.samples):
        # The seed is what makes samples differ; sample 0 keeps the seed of a single-sample run.
        texts = generate(prompts, SAMPLE_SEED + sample, options.max_new_tokens)
        if len(texts) != len(scorable):
            raise ValueError(f"{len(texts)} answers for {len(scorable)} prompts")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            verdicts = list(executor.map(lambda pair: score_candidate(*pair), zip(scorable, texts, strict=True)))
        by_sample.append(verdicts)
        if record is not None:
            for problem, text, verdict in zip(scorable, texts, verdicts, strict=True):
                record(_completion_row(problem, sample, text, verdict))
    first = by_sample[0]
    result["pass_at_1"] = rate_summary(sum(v.passed for v in first), len(first))
    result["statuses"] = dict(sorted(Counter(v.status for v in first).items()))
    if options.samples > 1:
        result["samples"] = _summarize_samples(by_sample)
    return result


def _summarize_samples(by_sample: list[list[Verdict]]) -> dict:
    """No interval on the pooled rate: the samples of one problem are not independent. pass@K counts problems."""
    flat = [verdict for verdicts in by_sample for verdict in verdicts]
    solved = [any(verdict.passed for verdict in problem_samples) for problem_samples in zip(*by_sample, strict=True)]
    return {
        "per_problem": len(by_sample),
        "seeds": [SAMPLE_SEED + sample for sample in range(len(by_sample))],
        "pooled_pass": {"passed": sum(v.passed for v in flat), "total": len(flat)},
        "pass_at_k": rate_summary(sum(solved), len(solved)),
        "statuses": dict(sorted(Counter(v.status for v in flat).items())),
    }


def _completion_row(problem: dict, sample: int, text: str, verdict: Verdict) -> dict:
    return {
        "benchmark": NAME,
        "id": problem["task_id"],
        "entry_point": problem["entry_point"],
        "sample": sample,
        "status": verdict.status,
        "detail": verdict.detail,
        "passed": verdict.passed,
        "text": text,
        "code": extract_code_block(text),
    }


def format_summary(result: dict) -> str:
    if result["status"] == "skipped":
        return f"humaneval: SKIPPED ({result['reason']})"
    references = result["references"]
    skipped = sorted(references["unscorable"])
    lines = [
        f"humaneval (evaluation only): {references['problems']} problems, canonical ceiling {references['ceiling']}, "
        f"scored {result['n']}, left out {skipped}",
        f"  pass@1 {describe_rate(result['pass_at_1'])}  statuses {result['statuses']}",
    ]
    samples = result.get("samples")
    if samples:
        pooled = samples["pooled_pass"]
        lines.append(
            f"  {samples['per_problem']} samples per problem: pooled {pooled['passed']}/{pooled['total']}, "
            f"pass@{samples['per_problem']} {describe_rate(samples['pass_at_k'])}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Check that the evaluator reproduces HumanEval's canonical solutions in this environment."""
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.eval.humaneval", description=main.__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        problems, digest = load_problems(options_from_args(args))
    except ExternalEvalUnavailable as error:
        sys.stderr.write(f"humaneval unavailable: {error}\n")
        return 3
    summary = summarize_references(problems, check_references(problems, args.workers))
    sys.stdout.write(json.dumps({"sha256": digest, **summary}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
