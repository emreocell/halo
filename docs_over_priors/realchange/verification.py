"""Verification: turn drafts into container jobs and judge what the four interpreters answered.

An item is kept only when its reference passes under the interpreter that introduced the change and under 3.12 (the
runtime the training pipeline scores in) and fails under the one before, and that failure is not a syntax error: the
change is real and the task exercises it. Judging reuses the harness's `judge`, so a run here and a scored answer
agree on what a pass is.
"""

from collections import Counter
from dataclasses import dataclass

from docs_over_priors.catalog.shim import UNPATCHED_SHIM
from docs_over_priors.harness import wire
from docs_over_priors.harness.expectations import Case, Suite
from docs_over_priors.harness.sandbox import DEFAULT_LIMITS, RAN, CallOutcome
from docs_over_priors.harness.scoring import PASSED, ScoreResult, judge
from docs_over_priors.harness.screening import ALLOWED_IMPORTS
from docs_over_priors.realchange.candidates import Candidate
from docs_over_priors.realchange.drafts import Draft
from docs_over_priors.realchange.pages import PREVIOUS
from docs_over_priors.realchange.trivial_answers import (
    BATTERY_UNAVAILABLE,
    SEPARATOR,
    TRIVIAL_ANSWER_PASSES,
    battery_job,
    judge_battery_run,
)

PILOT_INTERPRETERS = ("3.9", "3.10", "3.11", "3.12")
INTERPRETERS = ("3.6", "3.7", "3.8", "3.9", "3.10", "3.11", "3.12")
SCORING_RUNTIME = "3.12"
REFERENCE = "reference"
NAIVE = "naive"
BATTERY = "battery"
KEPT = "kept"
SYNTAX_ERROR = "SyntaxError"
# The ways a reference may fail on the old release and still show the change: a wrong value or a raised error.
OLD_EVIDENCE = frozenset({"failed", "error", "load_error"})


def interpreters_for(version: str) -> tuple[str, ...]:
    """The runs a change needs: the release before it, the release that introduced it and the scoring runtime."""
    return tuple(dict.fromkeys((PREVIOUS[version], version, SCORING_RUNTIME)))


def job_id(draft: Draft, role: str) -> str:
    return f"{draft.candidate}#{draft.attempt}:{role}"


def suite_of(draft: Draft) -> Suite:
    return Suite(tuple(Case(args, expected) for args, expected in draft.cases), entry_point=draft.entry_point)


def build_jobs(
    drafts: list[Draft], candidates: dict[str, Candidate] | None = None, *, battery: bool = False
) -> list[dict]:
    """A reference job and a habit-solution job per draft, the sandbox's own call arguments and limits.

    With `candidates`, each job names the interpreters it runs under (`interpreters_for`); without, every one runs
    under the pilot's four. With `battery`, each draft also gets a degenerate-answer battery job under the scoring
    runtime.
    """
    jobs = []
    for draft in drafts:
        interpreters = (
            list(interpreters_for(candidates[draft.candidate].version)) if candidates else list(PILOT_INTERPRETERS)
        )
        calls = [wire.encode(list(args)) for args, _ in draft.cases]
        for role, source in ((REFERENCE, draft.reference), (NAIVE, draft.naive)):
            jobs.append(
                {
                    "job": job_id(draft, role),
                    "candidate": source,
                    "shim": UNPATCHED_SHIM,
                    "entry_point": draft.entry_point,
                    "calls": calls,
                    "interpreters": interpreters,
                    "allowed_imports": sorted(ALLOWED_IMPORTS),
                    "timeout_seconds": DEFAULT_LIMITS.timeout_seconds,
                    "memory_bytes": DEFAULT_LIMITS.memory_bytes,
                }
            )
        if battery:
            jobs.append(battery_job(job_id(draft, BATTERY), suite_of(draft), [SCORING_RUNTIME]))
    return jobs


def _outcome(entry: list) -> CallOutcome:
    kind, body = entry
    return CallOutcome(True, wire.decode(body)) if kind == "ok" else CallOutcome(False, error=str(body))


def judge_run(run: dict, suite: Suite) -> ScoreResult:
    """The score of one container run: `passed`, or why not (`failed`, `error`, `load_error`, `timeout`, ...)."""
    if run["status"] != RAN:
        return ScoreResult(run["status"], run["detail"])
    try:
        return judge(suite, tuple(_outcome(entry) for entry in run["outcomes"]))
    except (ValueError, TypeError) as error:
        return ScoreResult("crashed", f"unreadable outcomes: {error}")


@dataclass(frozen=True)
class Verdict:
    """The matrix of statuses per role and interpreter, and the decision it supports."""

    candidate: str
    attempt: int
    reason: str
    statuses: dict[str, dict[str, dict[str, str]]]
    pythons: dict[str, str]

    @property
    def kept(self) -> bool:
        return self.reason == KEPT

    def to_json(self) -> dict:
        return {
            "candidate": self.candidate,
            "attempt": self.attempt,
            "reason": self.reason,
            "statuses": self.statuses,
            "pythons": self.pythons,
        }


def decide(statuses: dict[str, dict[str, dict[str, str]]], version: str) -> str:
    """`kept` or the first rule the reference's matrix breaks."""
    reference = statuses[REFERENCE]
    old = PREVIOUS[version]
    if reference[version]["status"] != PASSED:
        return "reference_fails_new"
    if reference[SCORING_RUNTIME]["status"] != PASSED:
        return "reference_fails_scoring_runtime"
    if reference[old]["status"] == PASSED:
        return "reference_passes_old"
    if SYNTAX_ERROR in reference[old]["detail"]:
        return "old_failure_is_syntax"
    if reference[old]["status"] not in OLD_EVIDENCE:
        return "old_failure_not_evidence"
    return KEPT


def judge_all(
    drafts: list[Draft], candidates: dict[str, Candidate], results: dict[str, dict], *, battery: bool = False
) -> list[Verdict]:
    """One verdict per draft from the container results ({interpreter: {"python", "runs"}}).

    With `battery`, a kept draft is dropped when a battery candidate passes every case (`trivial_answer_passes`) or
    its battery job did not run (`battery_unavailable`); the labels are recorded under the `battery` role. Raises
    ValueError when `battery` is asked for and the results hold no battery job at all.
    """
    runs = {version: {run["job"]: run for run in result["runs"]} for version, result in results.items()}
    if battery and drafts and not any(job.endswith(f":{BATTERY}") for found in runs.values() for job in found):
        raise ValueError("the runs hold no battery job: prepare the jobs with --degenerate-battery")
    verdicts = []
    for draft in drafts:
        suite = suite_of(draft)
        statuses: dict[str, dict[str, dict[str, str]]] = {REFERENCE: {}, NAIVE: {}}
        for role in (REFERENCE, NAIVE):
            for version in interpreters_for(candidates[draft.candidate].version):
                run = runs.get(version, {}).get(job_id(draft, role))
                score = judge_run(run, suite) if run else ScoreResult("not_run")
                statuses[role][version] = {"status": score.status, "detail": score.detail}
        reason = decide(statuses, candidates[draft.candidate].version)
        if battery:
            passers = judge_battery_run(runs.get(SCORING_RUNTIME, {}).get(job_id(draft, BATTERY)), suite)
            status = BATTERY_UNAVAILABLE if passers is None else TRIVIAL_ANSWER_PASSES if passers else PASSED
            statuses[BATTERY] = {SCORING_RUNTIME: {"status": status, "detail": SEPARATOR.join(passers or [])}}
            if reason == KEPT and status != PASSED:
                reason = status
        verdicts.append(
            Verdict(draft.candidate, draft.attempt, reason, statuses, {v: r["python"] for v, r in results.items()})
        )
    return verdicts


def failure_message(verdict: Verdict, version: str) -> str:
    """What a run showed, in the words a repair prompt gives the helper; empty when repair cannot help."""
    reference = verdict.statuses[REFERENCE]
    old = PREVIOUS[version]
    if verdict.reason == "reference_fails_new":
        return f"your reference failed on Python {version}: {reference[version]['status']}: {reference[version]['detail']}"
    if verdict.reason == "reference_passes_old":
        return (
            f"your reference also passed on Python {old}, so the task does not need the change: make the problem and "
            f"cases depend on the new behaviour"
        )
    if verdict.reason == "old_failure_is_syntax":
        return f"on Python {old} your reference failed only with a syntax error: avoid new syntax, use the changed API"
    return ""


def summarize(verdicts: list[Verdict], candidates: dict[str, Candidate]) -> dict:
    """Counts per reason, version and kind for the report."""
    return {
        "drafts": len(verdicts),
        "reasons": dict(sorted(Counter(verdict.reason for verdict in verdicts).items())),
        "kept_by_version": dict(sorted(Counter(candidates[v.candidate].version for v in verdicts if v.kept).items())),
        "kept_by_kind": dict(sorted(Counter(candidates[v.candidate].kind for v in verdicts if v.kept).items())),
        "naive_fails_new": sum(
            v.kept and v.statuses[NAIVE][candidates[v.candidate].version]["status"] != PASSED for v in verdicts
        ),
    }
