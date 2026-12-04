"""Stage 3c: a second, different task for every change that already has a verified item."""

from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.drafts import VARIANT_ATTEMPT, Ask, Draft, parse_draft, variant_prompt


def variant_drafts(
    candidates: dict[str, Candidate], firsts: dict[str, Draft], ask: Ask, helper: str
) -> tuple[list[Draft], dict]:
    """One variant draft per verified change (`firsts` maps a candidate id to its verified draft), and outcome counts."""
    prompts = [{"id": key, "prompt": variant_prompt(candidates[key], first)} for key, first in firsts.items()]
    replies = ask(prompts)
    variants, outcomes = [], {}
    for key in firsts:
        reply = replies.get(key)
        draft, reason = (
            (None, "unanswered") if reply is None else parse_draft(reply, candidates[key], VARIANT_ATTEMPT, helper)
        )
        outcomes[reason] = outcomes.get(reason, 0) + 1
        if draft is not None:
            variants.append(draft)
    return variants, dict(sorted(outcomes.items()))
