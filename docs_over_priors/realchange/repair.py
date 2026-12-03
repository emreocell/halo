"""Stage 3b: one repair attempt per draft whose container run showed a fixable fault."""

from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.drafts import REPAIR_ATTEMPT, Ask, Draft, parse_draft, repair_prompt
from docs_over_priors.realchange.verification import Verdict, failure_message


def repair_drafts(
    candidates: dict[str, Candidate], drafts: list[Draft], verdicts: list[Verdict], ask: Ask, helper: str
) -> tuple[list[Draft], dict]:
    """Second-attempt drafts for the first attempt's repairable failures, and a count of each outcome."""
    by_candidate = {draft.candidate: draft for draft in drafts}
    requests, prompts = [], []
    for verdict in verdicts:
        candidate = candidates[verdict.candidate]
        message = "" if verdict.kept else failure_message(verdict, candidate.version)
        if message:
            requests.append(candidate)
            prompts.append(
                {"id": candidate.id, "prompt": repair_prompt(candidate, by_candidate[candidate.id], message)}
            )
    replies = ask(prompts)
    repaired, outcomes = [], {}
    for candidate in requests:
        reply = replies.get(candidate.id)
        draft, reason = (
            (None, "unanswered") if reply is None else parse_draft(reply, candidate, REPAIR_ATTEMPT, helper)
        )
        outcomes[reason] = outcomes.get(reason, 0) + 1
        if draft is not None:
            repaired.append(draft)
    return repaired, dict(sorted(outcomes.items()))
