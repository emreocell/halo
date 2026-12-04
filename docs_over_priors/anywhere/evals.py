"""The evaluator flags of the final run and of the side-effect pass, as the argument lists `run_eval` receives."""

from docs_over_priors.eval.settings import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_ITEMS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEEDS,
    DEFAULT_TEMPERATURE,
)

FINAL_EXTERNALS = ("code_update_arena", "natural", "general", "humaneval")
SIDE_EFFECT_EXTERNALS = ("mbpp_test", "gsm8k", "faithqa")
QUEUE_SIDE_EFFECT_EXTERNALS = ("mbpp_test", "faithqa")
FINAL_DIFFICULTY = 3
FINAL_CUA_ITEMS = 670
FINAL_CUA_SAMPLES = 3
SIDE_EFFECT_GSM8K_ITEMS = 500


def build_final_arguments() -> list[str]:
    """The flags of the final HF run: seeds 0 1 2, 128 items, difficulty 3, mixed presentation, all pools, the four
    externals, 670 CodeUpdateArena items at 3 samples, in the order `hf_jobs eval` emits them."""
    arguments = [
        "--seeds",
        *map(str, DEFAULT_SEEDS),
        "--n",
        str(DEFAULT_ITEMS),
        "--difficulty",
        str(FINAL_DIFFICULTY),
        "--presentation",
        "mixed",
        "--pools",
        "all",
        "--max-new-tokens",
        str(DEFAULT_MAX_NEW_TOKENS),
        "--temperature",
        str(DEFAULT_TEMPERATURE),
        "--batch-size",
        str(DEFAULT_BATCH_SIZE),
        "--cua-n",
        str(FINAL_CUA_ITEMS),
        "--cua-samples",
        str(FINAL_CUA_SAMPLES),
    ]
    for external in FINAL_EXTERNALS:
        arguments += ["--external", external]
    return arguments


def build_side_effect_arguments(externals: tuple[str, ...] = SIDE_EFFECT_EXTERNALS) -> list[str]:
    """The side-effect pass as the earlier MBPP/GSM8K/FaithfulnessQA runs were made: external-only, one seed, greedy;
    `externals` narrows it (the queue runs MBPP test and FaithfulnessQA only)."""
    arguments = [
        "--external-only",
        "--seeds",
        "0",
        "--max-new-tokens",
        str(DEFAULT_MAX_NEW_TOKENS),
        "--temperature",
        "0",
        "--batch-size",
        str(DEFAULT_BATCH_SIZE),
    ]
    if "gsm8k" in externals:
        arguments += ["--gsm8k-n", str(SIDE_EFFECT_GSM8K_ITEMS)]
    for external in externals:
        arguments += ["--external", external]
    return arguments
