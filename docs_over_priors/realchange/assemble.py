"""Stage 4: pick each candidate's verified draft, drop overlaps and degenerate tests, and write the items.

The degenerate battery is fixed, trusted code (constants, `sorted`, `len` and the like over each case's arguments) run by
the harness sandbox on the workstation; no drafted code runs here.
"""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.build.conflict_filter import check_degenerate
from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.drafts import VARIANT_ATTEMPT, Draft
from docs_over_priors.realchange.items import build_row
from docs_over_priors.realchange.overlap import OverlapHit, split_overlaps
from docs_over_priors.realchange.reasons import Reason
from docs_over_priors.realchange.recheck import split_by_text
from docs_over_priors.realchange.verification import Verdict

ANSWER_FORMAT = "```python\n{code}```"


@dataclass(frozen=True)
class Assembly:
    """`stages` counts candidates through the pipeline; the other fields say why each one left it."""

    rows: list[dict]
    stages: dict
    overlap_hits: dict[str, list[OverlapHit]]
    degenerate: dict[str, str]
    unkept: dict[str, str]


def pick_verified(
    drafts: dict[int, list[Draft]], verdicts: dict[int, list[Verdict]]
) -> tuple[dict[str, tuple[Draft, Verdict]], dict[str, str]]:
    """Per candidate the first non-variant attempt whose verdict is `kept`, and for the others the last reason."""
    chosen: dict[str, tuple[Draft, Verdict]] = {}
    reasons: dict[str, str] = {}
    for attempt in sorted(attempt for attempt in drafts if attempt < VARIANT_ATTEMPT):
        by_candidate = {draft.candidate: draft for draft in drafts[attempt]}
        for verdict in verdicts[attempt]:
            if verdict.candidate in chosen:
                continue
            if verdict.kept:
                chosen[verdict.candidate] = (by_candidate[verdict.candidate], verdict)
            else:
                reasons[verdict.candidate] = verdict.reason
    return chosen, {key: reason for key, reason in reasons.items() if key not in chosen}


def pick_variants(
    drafts: dict[int, list[Draft]], verdicts: dict[int, list[Verdict]], chosen: dict[str, tuple[Draft, Verdict]]
) -> dict[str, list[tuple[Draft, Verdict]]]:
    """The verified variants (second, third, ... task) of each candidate that also has a first item, in attempt order."""
    variants: dict[str, list[tuple[Draft, Verdict]]] = {}
    for attempt in sorted(attempt for attempt in drafts if attempt >= VARIANT_ATTEMPT):
        by_candidate = {draft.candidate: draft for draft in drafts[attempt]}
        for verdict in verdicts.get(attempt, []):
            if verdict.kept and verdict.candidate in chosen:
                variants.setdefault(verdict.candidate, []).append((by_candidate[verdict.candidate], verdict))
    return variants


def assemble(
    candidates: dict[str, Candidate],
    drafts: dict[int, list[Draft]],
    verdicts: dict[int, list[Verdict]],
    arena: dict[str, list[str]],
    natural: dict[str, str] | list[dict],
    reasons: dict[str, Reason] | None = None,
) -> Assembly:
    """`natural` is the path map of the pilot or, for the stricter path, name and text check, the natural records."""
    chosen, unkept = pick_verified(drafts, verdicts)
    variants = pick_variants(drafts, verdicts, chosen)
    screen = split_by_text if isinstance(natural, list) else split_overlaps
    clear, overlap_hits = screen([candidates[key] for key in chosen], arena, natural)
    rows, degenerate, verdict_of = [], {}, {}
    for candidate in clear:
        for draft, verdict in (chosen[candidate.id], *variants.get(candidate.id, [])):
            row = build_row(len(rows), candidate, draft, verdict, (reasons or {}).get(candidate.id))
            problem = check_degenerate(row["tests"])
            if problem is not None:
                degenerate[row["id"]] = problem.reason
            else:
                rows.append(row)
                verdict_of[row["id"]] = verdict
    attempted = {draft.candidate for attempt in drafts.values() for draft in attempt}
    stages = {
        "candidates": len(candidates),
        "drafted": len(attempted),
        "verified": len(chosen),
        "verified_by_attempt": dict(sorted(Counter(draft.attempt for draft, _ in chosen.values()).items())),
        "verified_variants": sum(len(found) for found in variants.values()),
        "dropped_overlap": len(overlap_hits),
        "dropped_degenerate": len(degenerate),
        "kept": len(rows),
        "kept_changes": len({row["meta"]["change"] for row in rows}),
        "kept_variants": sum(row["meta"]["task_variant"] > 1 for row in rows),
        "kept_by_version": dict(sorted(Counter(row["meta"]["python_version"] for row in rows).items())),
        "kept_by_kind": dict(sorted(Counter(row["meta"]["change_kind"] for row in rows).items())),
        "kept_by_source": dict(sorted(Counter(row["meta"]["source"].rsplit("-", 1)[0] for row in rows).items())),
        "kept_with_reason": sum(row["meta"]["reason"] is not None for row in rows),
        "kept_by_change_type": dict(sorted(Counter(row["meta"]["change_type"] for row in rows).items())),
        "kept_with_failing_habit_solution": sum(habit_fails(verdict_of[row["id"]], row) for row in rows),
    }
    return Assembly(rows, stages, overlap_hits, degenerate, unkept)


def habit_fails(verdict: Verdict, row: dict) -> bool:
    """Whether the row's habit solution fails on the interpreter that introduced the change."""
    return verdict.statuses["naive"][row["meta"]["python_version"]]["status"] != "passed"


def contamination_rows(rows: list[dict]) -> list[dict]:
    """One chat per row in the form `eval.contamination` reads: the item's prompt and the reference as the answer."""
    return [
        {
            "messages": [
                *row["prompt"],
                {"role": "assistant", "content": ANSWER_FORMAT.format(code=row["reference_solution"])},
            ]
        }
        for row in rows
    ]


def write_outputs(result: Assembly, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "items.jsonl", result.rows)
    write_jsonl(out / "contamination_input.jsonl", contamination_rows(result.rows))
    detail = {
        "stages": result.stages,
        "overlap": {
            key: [{"path": hit.path, "against": hit.against, "detail": hit.detail} for hit in hits]
            for key, hits in result.overlap_hits.items()
        },
        "degenerate": result.degenerate,
        "not_verified": result.unkept,
    }
    (out / "assembly.json").write_text(
        json.dumps(detail, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
