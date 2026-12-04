"""Stage 1: spans -> helper replies -> gated candidates, with the yield of every gate."""

from collections import Counter
from collections.abc import Callable

from docs_over_priors.realchange.candidates import Candidate, extraction_prompt, gate_reply, merge_candidates
from docs_over_priors.realchange.pages import VERSIONS, Page
from docs_over_priors.realchange.spans import Span

Ask = Callable[[list[dict]], dict[str, str]]


def extract_candidates(
    spans: list[Span], pages: list[Page], ask: Ask, versions: tuple[str, ...] = VERSIONS
) -> tuple[list[Candidate], dict]:
    """One helper request per span; returns the unique gated candidates and a report of what each gate removed."""
    by_url = {page.source.url: page for page in pages}
    replies = ask([{"id": span.id, "prompt": extraction_prompt(span, versions)} for span in spans])
    found: list[Candidate] = []
    outcomes: Counter[str] = Counter()
    unanswered = 0
    for span in spans:
        if span.id not in replies:
            unanswered += 1
            continue
        candidates, counts = gate_reply(replies[span.id], span, by_url, versions)
        found.extend(candidates)
        outcomes.update(counts)
    unique, duplicates = merge_candidates(found)
    report = {
        "spans": len(spans),
        "spans_unanswered": unanswered,
        "proposed": sum(outcomes.values()) - outcomes["unparsable"],
        "outcomes": dict(sorted(outcomes.items())),
        "duplicates": duplicates,
        "candidates": len(unique),
        "by_version": dict(sorted(Counter(candidate.version for candidate in unique).items())),
        "by_kind": dict(sorted(Counter(candidate.kind for candidate in unique).items())),
        "by_source": dict(sorted(Counter(candidate.source_kind for candidate in unique).items())),
    }
    return unique, report
