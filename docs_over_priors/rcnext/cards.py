"""Delta cards for pool items (the kill test's probe and card), and the check that a carded sample does not quote one.

A mass item is probed exactly as in the kill test. A translated stdlib item has no plain first assert, so its probe
program calls its first case directly after the suite's helpers. The card text and its place (between the notice and
the task) are the kill test's. A sample leaks when it repeats what only the card says: its marker phrases, an outcome
it reports, the OLD version string or the probed call, each unless the plain prompt already holds it.
"""

from docs_over_priors.killtests.cards import MARKER, TESTS, VALUE_CHARS, Probe, build_probe, probed_reference
from docs_over_priors.rcnext.items import SUITE_HELPERS
from docs_over_priors.realchange.verifykit import Run

LEAK_PHRASES = ("executed check", "old release", "reference solution", "the card")
MIN_OUTCOME_CHARS = 8  # shorter outcome text ("returned 3") is too common to count as a quote
OUTCOME_PREFIX_CHARS = 40
OUTCOME_VERBS = ("returned ", "raised ")


def pool_probe(item: dict) -> Probe | None:
    """The item's OLD and NEW probe runs, or None when its tests start with no plain call."""
    if item["probe_call"] is None:
        return build_probe(item)
    body = "\n".join(f"    {line}" for line in [*SUITE_HELPERS.splitlines(), "pass"])
    program = TESTS.format(setup=body, call=item["probe_call"], chars=VALUE_CHARS, marker=MARKER)
    reference, segment = probed_reference(item["reference_code"], item["gate_names"])
    return Probe(
        item["id"],
        segment,
        item["probe_call"],
        Run(item["runtime_old"], reference, program),
        Run(item["runtime_new"], reference, program),
    )


def _outcome_text(outcome: str | None) -> str | None:
    if not outcome:
        return None
    for verb in OUTCOME_VERBS:
        if outcome.startswith(verb):
            return outcome[len(verb) :]
    return outcome


def card_facts(item: dict, probe: Probe, old: tuple, new: tuple) -> list[str]:
    """The strings only the card carries: a sample holding any of them quotes the card."""
    plain = item["messages"][1]["content"]
    facts = []
    for outcome in (*old, *new):
        text = _outcome_text(outcome)
        if text and len(text) >= MIN_OUTCOME_CHARS:
            facts.append(text[:OUTCOME_PREFIX_CHARS])
    facts.append(probe.call)
    if item["version_old"] not in plain:
        facts.append(item["version_old"])
    return [fact for fact in dict.fromkeys(facts) if fact and fact not in plain]


def leaks(text: str, facts: list[str]) -> list[str]:
    """The card phrases and facts a sample repeats (case-insensitive phrases, exact facts)."""
    lowered = text.lower()
    return [phrase for phrase in LEAK_PHRASES if phrase in lowered] + [fact for fact in facts if fact in text]
