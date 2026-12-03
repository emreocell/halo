"""Pass@1 over the 500 held-out problems in MBPP full/test."""

import argparse
import textwrap
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.eval import python_benchmark
from docs_over_priors.eval.benchmark_data import TestSplit
from docs_over_priors.eval.pass_rates import describe_rate, rate_summary
from docs_over_priors.eval.python_benchmark import Verdict
from docs_over_priors.eval.settings import SAMPLE_SEED
from docs_over_priors.harness.extraction import extract_code_block
from docs_over_priors.harness.sandbox import require_container
from docs_over_priors.replay import mbpp

NAME = "mbpp_test"
DATASET = TestSplit(
    mbpp.REPOSITORY,
    "full",
    mbpp.REVISION,
    mbpp.LICENSE,
    "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77",
    500,
)
DEFAULT_MAX_NEW_TOKENS = 384


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mbpp-test-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)


def options_from_args(args: argparse.Namespace) -> int:
    return args.mbpp_test_max_new_tokens


def build_messages(problem: dict) -> list[dict[str, str]]:
    task = f"{problem['text'].strip()}\n\nYour code should pass this test:\n{problem['test_list'][0].strip()}"
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": task}]


def score_candidate(problem: dict, text: str) -> tuple[str | None, Verdict]:
    code = extract_code_block(text)
    if code is None:
        return None, Verdict("no_code", "expected exactly one ```python block")
    require_container("MBPP test items")
    checks = "\n".join(problem["test_list"])
    setup = problem["test_setup_code"]
    tests = f"{setup}\n\ndef test_mbpp():\n{textwrap.indent(checks, '    ')}\n"
    return code, python_benchmark.judge_code(code, lambda: python_benchmark.run_suite("", code, tests, None))


def run(
    max_new_tokens: int,
    generate: Callable[[list[list[dict]], int, int], list[str]],
    workers: int,
    *,
    record: Callable[[dict], None] | None = None,
) -> dict:
    require_container("MBPP test items")
    problems = DATASET.load()
    ids = [f"mbpp-test-{problem['task_id']}" for problem in problems]
    if len(ids) != len(set(ids)):
        raise ValueError("MBPP test task IDs must be unique")
    texts = generate([build_messages(problem) for problem in problems], SAMPLE_SEED, max_new_tokens)
    if len(texts) != len(problems):
        raise ValueError(f"{len(texts)} answers for {len(problems)} MBPP test prompts")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        scores = list(executor.map(score_candidate, problems, texts))
    if record is not None:
        for item_id, text, (code, verdict) in zip(ids, texts, scores, strict=True):
            record(
                {
                    "benchmark": NAME,
                    "id": item_id,
                    "sample": 0,
                    "status": verdict.status,
                    "detail": verdict.detail,
                    "passed": verdict.passed,
                    "text": text,
                    "code": code,
                }
            )
    verdicts = [verdict for _, verdict in scores]
    return {
        "status": "ok",
        "eval_only": True,
        "dataset": DATASET.describe(),
        "n": len(problems),
        "seed": SAMPLE_SEED,
        "max_new_tokens": max_new_tokens,
        "pass_at_1": rate_summary(sum(v.passed for v in verdicts), len(problems)),
        "statuses": dict(sorted(Counter(v.status for v in verdicts).items())),
    }


def format_summary(result: dict) -> str:
    if result["status"] == "skipped":
        return f"{NAME}: SKIPPED ({result['reason']})"
    return f"{NAME}: pass@1 {describe_rate(result['pass_at_1'])}  statuses {result['statuses']}"
