"""Rejection-sampling SFT rows: completions that passed the hidden tests, as chat conversations."""

from docs_over_priors.data_pipeline.groups import ScoredGroup
from docs_over_priors.data_pipeline.sft_rows import build_sft_row
from docs_over_priors.harness.extraction import extract_code_block


def normalize_code(text: str) -> str:
    """Code of the answer's block with line endings and trailing blanks removed, for duplicate detection."""
    code = extract_code_block(text)
    if code is None:
        raise ValueError("a passing completion must hold a python block")
    return "\n".join(line.rstrip() for line in code.replace("\r\n", "\n").strip().split("\n"))


def select_passing(
    groups: list[ScoredGroup], max_per_prompt: int, easy_max_per_prompt: int | None = None
) -> list[dict]:
    """Up to `max_per_prompt` distinct passing completions per prompt, in sampling order.

    A hard prompt has at least one failing completion. Easy prompts, where every
    completion passed, are capped at `easy_max_per_prompt` (default: the same cap), so a
    small value shifts the data toward what the model gets wrong.
    """
    easy_cap = max_per_prompt if easy_max_per_prompt is None else easy_max_per_prompt
    rows = []
    for group in groups:
        cap = max_per_prompt if group.passes < group.size else easy_cap
        seen: set[str] = set()
        for text, passed in zip(group.completions, group.passed, strict=True):
            if len(seen) == cap:
                break
            if not passed:
                continue
            code = normalize_code(text)
            if code in seen:
                continue
            seen.add(code)
            rows.append(build_sft_row(group.item["prompt"], text))
    return rows
