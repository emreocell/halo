"""Draft records of the mass real-change pool: their schema, their task prompt, and the STRICT verification of each.

A draft record is the verify-kit input (`id`, `runtime_old`, `runtime_new`, `reference_code`, `tests_code`) plus the
change it exposes and its labels: `candidate_id` (the change), `library`, `function`, `api`, `change_type`, both
versions, the changelog `text` and `url`, the drafted `doc` snippet and `reason`, the task text `prompt` and its
`entry_point`, and the `helper` that drafted it. The pandas drafts made on another machine already carry this schema.
"""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass

from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.catalog.update_notice import NUMPY, PANDAS, STANDARD_LIBRARY, package_wording
from docs_over_priors.realchange.mined import CPYTHON, CPYTHON_RUNTIMES, LADDER_LIBRARIES, LATEST_RUNTIMES, plain_rst
from docs_over_priors.realchange.mined import NUMPY as NUMPY_LIBRARY
from docs_over_priors.realchange.recheck import classify_change
from docs_over_priors.realchange.strict_gate import ChangeNames, change_names, decide, diagnostic_tests
from docs_over_priors.realchange.trivial_answers import (
    BATTERY_UNAVAILABLE,
    SEPARATOR,
    TRIVIAL_ANSWER_PASSES,
    battery_tests,
    constant_expected,
    parse_passers,
)
from docs_over_priors.realchange.verifykit import Run

PANDAS_LIBRARY = "pandas"
REQUIRED_FIELDS = (
    "id",
    "candidate_id",
    "library",
    "function",
    "api",
    "change_type",
    "version_old",
    "version_new",
    "runtime_old",
    "runtime_new",
    "text",
    "url",
    "doc",
    "reason",
    "prompt",
    "entry_point",
    "reference_code",
    "tests_code",
    "helper",
    "helper_provider",
)
WORDINGS = {
    CPYTHON: STANDARD_LIBRARY,
    NUMPY_LIBRARY: NUMPY,
    PANDAS_LIBRARY: PANDAS,
    **{name: package_wording(library.title, library.modules[0]) for name, library in LADDER_LIBRARIES.items()},
}
RELEASE_NAMES = {
    CPYTHON: "Python",
    NUMPY_LIBRARY: "NumPy",
    PANDAS_LIBRARY: "pandas",
    **{name: library.title for name, library in LADDER_LIBRARIES.items()},
}
LATEST = {**LATEST_RUNTIMES, PANDAS_LIBRARY: "pandas-2.2.3"}
MAX_TASKS_PER_CHANGE = 2
ANSWER_FORMAT = "```python\n{code}```"
CLOSING = "Reply with one ```python code block that holds the complete function, imports included."


def validate_record(record: dict) -> None:
    """Raise ValueError when a draft record lacks a field of the schema or names a library without a notice."""
    missing = [name for name in REQUIRED_FIELDS if name not in record]
    if missing:
        raise ValueError(f"draft {record.get('id')!r} lacks {', '.join(missing)}")
    if record["library"] not in WORDINGS:
        raise ValueError(f"draft {record['id']!r}: no update notice for library {record['library']!r}")


def render_notice(record: dict) -> str:
    """The update notice of a record: the library's wording, the changed API, its release, the snippet and reason."""
    wording = WORDINGS[record["library"]]
    lines = [
        wording.title,
        "",
        wording.intro,
        "",
        f"=== {record['api']} ===",
        f"Released in: {RELEASE_NAMES[record['library']]} {record['version_new']}",
        f"Documentation ({record['url']}):",
        *(f"    {line}" for line in record["doc"].strip().splitlines()),
    ]
    if record["reason"]:
        lines += ["Reason:", f"    {record['reason'].strip()}"]
    return "\n".join(lines)


def task_messages(record: dict) -> list[dict[str, str]]:
    """The chat prompt a teacher (and later the student) answers: the notice, the task and the reply format."""
    user = f"{render_notice(record)}\n\n{record['prompt'].strip()}\n\n{CLOSING}"
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]


def gate_names(record: dict) -> ChangeNames:
    return change_names(
        record["function"],
        record["text"],
        module=record.get("module", record["library"]),
        api=record["api"],
        entry_point=record["entry_point"],
    )


@dataclass(frozen=True)
class VerificationRuns:
    """The container runs one record needs: verify-kit's OLD and NEW, the OLD diagnostic and the newest runtime.

    `battery` (opt-in) runs the degenerate-answer battery as the tests on NEW; `battery_requested` tells a record whose
    tests did not parse (no battery run) from a gate without the battery.
    """

    old: Run
    new: Run
    diagnostic: Run | None
    latest: Run
    battery: Run | None = None
    battery_requested: bool = False

    def all(self) -> list[Run]:
        return [run for run in (self.old, self.new, self.diagnostic, self.latest, self.battery) if run is not None]


def verification_runs(record: dict, *, battery: bool = False) -> VerificationRuns:
    """The runs of a record; a record whose tests do not parse gets no diagnostic (or battery) run and fails the gate.

    With `battery`, the record also gets the degenerate-answer battery run on NEW (`trivial_answers`).
    """
    reference, tests = record["reference_code"], record["tests_code"]
    try:
        diagnostic = Run(record["runtime_old"], reference, diagnostic_tests(tests))
    except (SyntaxError, ValueError):
        diagnostic = None
    battery_run = None
    if battery:
        try:
            battery_run = Run(record["runtime_new"], reference, battery_tests(tests, record["entry_point"]))
        except (SyntaxError, ValueError):
            battery_run = None
    return VerificationRuns(
        Run(record["runtime_old"], reference, tests),
        Run(record["runtime_new"], reference, tests),
        diagnostic,
        Run(LATEST[record["library"]], reference, tests),
        battery_run,
        battery,
    )


def record_digest(record: dict) -> str:
    """A digest of a record's content: a verification row holds only for the record it was judged on."""
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()


def _battery_evidence(record: dict, runs: VerificationRuns, verdicts: dict[str, dict]) -> dict:
    """The battery's labels of passing candidates (None when it did not run), its verdict and the constant expected."""
    verdict = verdicts.get(runs.battery.key) if runs.battery else None
    try:
        constant = constant_expected(record["tests_code"], record["entry_point"])
    except SyntaxError:
        constant = ""
    trivial = parse_passers(verdict) if verdict is not None else None
    return {"trivial": trivial, "constant_expected": constant, "verdict": verdict}


def judge_record(record: dict, runs: VerificationRuns, verdicts: dict[str, dict]) -> dict:
    """The verification row of a record: the gate's decision, its rule and evidence, and every verdict.

    The diagnostic runs only for a record verify-kit keeps; without its verdict the gate refuses. With the battery
    requested, a record the STRICT gate keeps (`strict_gate`) is kept only when its battery ran and no candidate passed
    every assert (`battery`).
    """
    old, new = verdicts[runs.old.key], verdicts[runs.new.key]
    diagnostic = verdicts.get(runs.diagnostic.key) if runs.diagnostic else None
    try:
        names = gate_names(record)
        result = decide(old, new, diagnostic, record["reference_code"], names)
    except SyntaxError:
        result = None
    gate = (
        result.to_json()
        if result
        else {"kept": False, "rule": "reference_does_not_parse", "evidence": "", "names": []}
    )
    battery = {}
    if runs.battery_requested:
        evidence = _battery_evidence(record, runs, verdicts)
        battery = {"battery": evidence, "strict_gate": gate}
        if gate["kept"] and evidence["trivial"] != []:
            rule = TRIVIAL_ANSWER_PASSES if evidence["trivial"] else BATTERY_UNAVAILABLE
            gate = {**gate, "kept": False, "rule": rule, "evidence": SEPARATOR.join(evidence["trivial"] or [])[:300]}
    return {
        "id": record["id"],
        "candidate_id": record["candidate_id"],
        "record_sha256": record_digest(record),
        "verifykit_kept": bool(new["passed"] and not old["passed"] and not old["infra"]),
        "gate": gate,
        "old": old,
        "new": new,
        "diagnostic_old": diagnostic,
        "latest": {"runtime": runs.latest.runtime, **verdicts[runs.latest.key]}
        if runs.latest.key in verdicts
        else None,
        **battery,
    }


def pick_per_change(records: list[dict], kept_ids: set[str], limit: int = MAX_TASKS_PER_CHANGE) -> list[dict]:
    """The kept records, at most `limit` per change: first tasks before variants, otherwise in input order."""
    taken: Counter[str] = Counter()
    picked = []
    for record in sorted(records, key=lambda record: record.get("task_variant", 1)):
        if record["id"] in kept_ids and taken[record["candidate_id"]] < limit:
            taken[record["candidate_id"]] += 1
            picked.append(record)
    return picked


def funnel(records: list[dict], judged: dict[str, dict]) -> dict:
    """Counts per gate outcome, overall and per library, release pair and change type."""
    by: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        row = judged.get(record["id"])
        outcome = "not_verified" if row is None else ("kept" if row["gate"]["kept"] else row["gate"]["rule"])
        by["outcome"][outcome] += 1
        by["rule"][row["gate"]["rule"] if row and row["gate"]["kept"] else "-"] += 1
        for name, value in (
            ("library", record["library"]),
            ("runtimes", f"{record['runtime_old']} -> {record['runtime_new']}"),
            ("change_type", record["change_type"]),
        ):
            by[f"{name}:{value}"][outcome] += 1
    return {key: dict(sorted(counter.items())) for key, counter in sorted(by.items())}


def overlap_hits(record: dict, arena: dict[str, list[str]], natural: list[dict]) -> tuple[str, ...]:
    """Why a record's change overlaps CodeUpdateArena or the natural slice (function path, name or text), or ()."""
    paths = tuple(dict.fromkeys((record["function"], record["api"])))
    module = record.get("module", record["library"]).split(".")[0]
    text = f"{plain_rst(record['text'])}\n{record['doc']}"
    return classify_change(record["candidate_id"], record["api"], module, paths, text, arena, natural).hits


def in_train_range(record: dict) -> bool:
    """A standard-library record trains only on a change of Python 3.11 or earlier; other libraries always."""
    release = ".".join(record["version_new"].split(".")[:2])
    return record["library"] != CPYTHON or release in CPYTHON_RUNTIMES


def item_row(record: dict, judged: dict) -> dict:
    """The item of a kept record: the record, its chat prompt and its verification (gate rule and runtimes)."""
    return {
        **record,
        "messages": task_messages(record),
        "verification": {
            "gate": judged["gate"],
            "old": judged["old"],
            "new": judged["new"],
            "latest": judged["latest"],
        },
    }


def contamination_row(item: dict) -> dict:
    """One chat in the form `eval.contamination` reads: the item's prompt and its reference as the answer."""
    answer = ANSWER_FORMAT.format(code=item["reference_code"])
    return {"messages": [*item["messages"], {"role": "assistant", "content": answer}]}
