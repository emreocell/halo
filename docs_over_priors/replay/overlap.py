"""Keep replay data apart from the held-out evals: HumanEval and the eval split of the general tasks.

An identical user prompt raises. A near-duplicate is dropped: n-gram containment in either direction at or above
`DROP_CONTAINMENT`, or a verbatim normalised substring of `exact_chars` or more. Prose compares task statements with
HumanEval prompts and general eval statements; code compares solutions with HumanEval's prompt plus canonical
solution and the general eval references.
"""

from dataclasses import dataclass

from docs_over_priors.data_pipeline.leakage import LeakageError, prompt_fingerprint
from docs_over_priors.eval import humaneval
from docs_over_priors.eval.contamination import (
    CHANNELS,
    CODE,
    EXACT_FLAG_CHARS,
    EXACT_MIN_CHARS,
    FLAG_CONTAINMENT,
    PROSE,
    WORD,
    Channel,
    Document,
    exact_matches,
    nearest_matches,
    normalise,
)
from docs_over_priors.general_tasks import eval_records, load_tasks

# Task statements are one or two sentences, too short for the 13-word grams of the CodeUpdateArena check.
PROSE_CHANNEL = Channel(PROSE, 6, True, WORD)
CODE_CHANNEL = CHANNELS[CODE]
DROP_CONTAINMENT = FLAG_CONTAINMENT
EXACT_CHARS = {PROSE: EXACT_MIN_CHARS, CODE: EXACT_FLAG_CHARS}
TOP_MATCHES = 5
SCORE_DIGITS = 4


@dataclass(frozen=True)
class HeldOut:
    """Fingerprints of the held-out user prompts and their prose and code documents."""

    fingerprints: frozenset[str]
    documents: dict[str, list[Document]]
    description: dict


def load_held_out(options: humaneval.Options) -> HeldOut:
    """Every HumanEval problem (scorable or not) and every general eval task; raises when HumanEval is unavailable."""
    problems, digest = humaneval.load_problems(options)
    general = load_tasks("eval")
    fingerprints = {prompt_fingerprint({"prompt": humaneval.build_messages(problem)}) for problem in problems}
    fingerprints.update(prompt_fingerprint(record) for record in eval_records(general))
    prose = [Document(f"{p['task_id']}#prompt", normalise(p["prompt"], PROSE_CHANNEL)) for p in problems]
    prose += [Document(f"{task.id}#statement", normalise(task.prompt, PROSE_CHANNEL)) for task in general]
    code = [
        Document(f"{p['task_id']}#solution", normalise(p["prompt"] + p["canonical_solution"], CODE_CHANNEL))
        for p in problems
    ]
    code += [Document(f"{task.id}#reference", normalise(task.reference_solution, CODE_CHANNEL)) for task in general]
    description = {
        "humaneval": {"problems": len(problems), "revision": humaneval.REVISION, "sha256": digest},
        "general_eval_tasks": len(general),
    }
    return HeldOut(frozenset(fingerprints), {PROSE: prose, CODE: code}, description)


def require_distinct_prompts(records: list[dict], held_out: HeldOut) -> None:
    """Raise LeakageError when a record's user prompt is identical to a held-out prompt."""
    leaked = [
        record.get("id", index)
        for index, record in enumerate(records)
        if prompt_fingerprint(record) in held_out.fingerprints
    ]
    if leaked:
        raise LeakageError(f"{len(leaked)} replay prompts equal a held-out prompt, first: {leaked[0]!r}")


def find_near_duplicates(texts: dict[str, str], name: str, held_out: HeldOut) -> tuple[dict[str, dict], dict]:
    """Ids of `texts` (id -> raw text) that near-duplicate a held-out document of channel `name`, with their match,
    and a summary of the closest matches."""
    channel = PROSE_CHANNEL if name == PROSE else CODE_CHANNEL
    documents = [Document(key, normalise(text, channel)) for key, text in texts.items()]
    reference = held_out.documents[name]
    nearest = sorted(nearest_matches(documents, reference, channel), key=lambda pair: pair.rank(), reverse=True)
    flagged = {
        pair.train.doc_id: {"held_out": pair.cua.doc_id, "containment": round(pair.containment, SCORE_DIGITS)}
        for pair in nearest
        if pair.containment >= DROP_CONTAINMENT
    }
    exact = [match for match in exact_matches(documents, reference) if match.chars >= EXACT_CHARS[name]]
    for match in exact:
        flagged.setdefault(match.train_id, {"held_out": match.cua_id, "exact_chars": match.chars})
    summary = {
        "ngram_size": channel.ngram_size,
        "documents": len(documents),
        "max_containment": round(nearest[0].containment, SCORE_DIGITS) if nearest else 0.0,
        "exact_substrings_over_threshold": len(exact),
        "flagged": len(flagged),
        "closest": [
            {
                "id": pair.train.doc_id,
                "held_out": pair.cua.doc_id,
                "containment": round(pair.containment, SCORE_DIGITS),
                "jaccard": round(pair.jaccard, SCORE_DIGITS),
            }
            for pair in nearest[:TOP_MATCHES]
        ],
    }
    return flagged, summary


def describe_settings() -> dict:
    return {
        "drop_containment": DROP_CONTAINMENT,
        "exact_chars": EXACT_CHARS,
        "ngram_sizes": {PROSE: PROSE_CHANNEL.ngram_size, CODE: CODE_CHANNEL.ngram_size},
    }
