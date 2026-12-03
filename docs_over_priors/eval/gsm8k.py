"""Zero-shot exact final-number match on GSM8K main/test."""

import argparse
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from docs_over_priors.eval.benchmark_data import TestSplit
from docs_over_priors.eval.pass_rates import describe_rate, rate_summary
from docs_over_priors.eval.settings import SAMPLE_SEED

NAME = "gsm8k"
DATASET = TestSplit(
    "openai/gsm8k",
    "main",
    "740312add88f781978c0658806c59bc2815b9866",
    "MIT",
    "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    1319,
)
DEFAULT_MAX_NEW_TOKENS = 512
SUBSET_SEED = 0
SYSTEM_MESSAGE = "You are a careful math problem solver."
INSTRUCTION = 'Solve the problem and end your response with a line in the format "#### <number>".'
FINAL_NUMBER = re.compile(r"####[ \t]+([+\-−]?)([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.([0-9]*))?")


@dataclass(frozen=True)
class Options:
    count: int
    max_new_tokens: int


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gsm8k-n", type=int, default=DATASET.size, help="fixed seeded sample size from GSM8K test")
    parser.add_argument("--gsm8k-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)


def options_from_args(args: argparse.Namespace) -> Options:
    return Options(args.gsm8k_n, args.gsm8k_max_new_tokens)


def extract_number(text: str) -> str | None:
    """Read the last line and canonicalize sign, thousands separators and insignificant zeros."""
    lines = text.strip().splitlines()
    match = FINAL_NUMBER.fullmatch(lines[-1].strip()) if lines else None
    if match is None:
        return None
    sign, integer, decimals = match.groups()
    integer = integer.replace(",", "").lstrip("0") or "0"
    fraction = (decimals or "").rstrip("0")
    negative = sign in ("-", "−") and bool(fraction or integer != "0")
    return ("-" if negative else "") + integer + (f".{fraction}" if fraction else "")


def build_messages(problem: dict) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": f"{problem['question'].strip()}\n\n{INSTRUCTION}"},
    ]


def run(
    options: Options,
    generate: Callable[[list[list[dict]], int, int], list[str]],
    workers: int,
    *,
    record: Callable[[dict], None] | None = None,
) -> dict:
    problems = DATASET.load()
    indices = sorted(random.Random(SUBSET_SEED).sample(range(len(problems)), options.count))
    expected = [extract_number(problems[index]["answer"]) for index in indices]
    if None in expected:
        raise ValueError("GSM8K test has a reference without a final number")
    texts = generate([build_messages(problems[index]) for index in indices], SAMPLE_SEED, options.max_new_tokens)
    if len(texts) != len(indices):
        raise ValueError(f"{len(texts)} answers for {len(indices)} GSM8K prompts")
    statuses: Counter[str] = Counter()
    for index, text, target in zip(indices, texts, expected, strict=True):
        prediction = extract_number(text)
        passed = prediction == target
        status = "passed" if passed else "missing_number" if prediction is None else "wrong_number"
        statuses[status] += 1
        if record is not None:
            record(
                {
                    "benchmark": NAME,
                    "id": f"gsm8k-test-{index}",
                    "sample": 0,
                    "status": status,
                    "passed": passed,
                    "text": text,
                    "prediction": prediction,
                    "expected": target,
                }
            )
    return {
        "status": "ok",
        "eval_only": True,
        "dataset": DATASET.describe(),
        "n": len(indices),
        "seed": SAMPLE_SEED,
        "subset_seed": SUBSET_SEED,
        "max_new_tokens": options.max_new_tokens,
        "system_message": SYSTEM_MESSAGE,
        "pass_at_1": rate_summary(statuses["passed"], len(indices)),
        "statuses": dict(sorted(statuses.items())),
    }


def format_summary(result: dict) -> str:
    if result["status"] == "skipped":
        return f"{NAME}: SKIPPED ({result['reason']})"
    return f"{NAME}: pass@1 {describe_rate(result['pass_at_1'])}  statuses {result['statuses']}"
