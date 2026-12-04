"""report.md of the mass real-change pool: funnel per library, release pair and change type, teachers, examples, spend.

Every section reads the files the stages wrote; a stage that has not run is reported as not run, never estimated.
"""

import json
from collections import Counter
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl

EXAMPLES = 10
SNIPPET_CHARS = 300


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _rows(path: Path) -> list[dict]:
    return read_jsonl(path) if path.exists() else []


def _table(header: tuple[str, ...], rows: list[tuple]) -> list[str]:
    lines = [f"| {' | '.join(header)} |", f"|{'|'.join('---' if n == 0 else '---:' for n in range(len(header)))}|"]
    return lines + [f"| {' | '.join(str(cell) for cell in row)} |" for row in rows]


def _funnel_table(summary: dict, prefix: str) -> list[str]:
    keys = sorted(key for key in summary if key.startswith(prefix))
    outcomes = sorted({name for key in keys for name in summary[key]})
    rows = [(key[len(prefix) :], *(summary[key].get(name, 0) for name in outcomes)) for key in keys]
    return _table((prefix.rstrip(":"), *outcomes), rows)


def _example(item: dict, rows: list[dict]) -> list[str]:
    gate = item["verification"]["gate"]
    lines = [
        f"### {item['id']}",
        "",
        f"`{item['api']}` · {item['change_type']} · `{item['runtime_old']}` → `{item['runtime_new']}` · "
        f"gate `{gate['rule']}`",
        "",
        f"Doc: {item['doc'][:SNIPPET_CHARS]}",
        "",
        f"Task: {item['prompt'][:SNIPPET_CHARS]}",
        "",
        f"OLD failure: `{gate['evidence'][:160]}`",
    ]
    for row in rows[:1]:
        lines += ["", f"Teacher row ({row['meta']['teacher']}):", "", row["prompt"][-1]["content"][:600]]
    return [*lines, ""]


def render(work: Path, out: Path, spent: dict[str, float], caps: dict[str, float]) -> str:
    scope = _json(work / "scope.json")
    outcomes = Counter(row["outcome"] for row in _rows(work / "draft_outcomes.jsonl"))
    verification = _json(work / "verification_summary.json") or {}
    assembly = _json(work / "assembly.json")
    teachers = _json(work / "teacher_summary.json")
    longplan = _json(work / "longplan_summary.json")
    contamination = {name: _json(out / f"contamination_{name}.json") for name in ("items", "rows")}
    items = _rows(out / "items.jsonl")
    rows = _rows(out / "teacher_rows_longplan.jsonl") or _rows(out / "teacher_rows.jsonl")
    lines = ["# Mass real-change pool", ""]
    lines += ["## Funnel", ""]
    if scope:
        lines += [f"Mined rows {scope['mined_rows']}, in scope {scope['in_scope']}; dropped: {scope['dropped']}.", ""]
        lines += _table(("release", "in scope"), list(scope["in_scope_by_release"].items())) + [""]
    lines += [
        f"Helper drafting: {dict(sorted(outcomes.items())) if outcomes else 'not run'}.",
        "",
        "STRICT verification, every draft by outcome:",
        "",
    ]
    for prefix in ("library:", "runtimes:", "change_type:"):
        lines += [*_funnel_table(verification, prefix), ""]
    if verification.get("rule"):
        lines += [f"Gate rules of the kept drafts: {verification['rule']}.", ""]
    if assembly:
        lines += [f"Assembly: {assembly['stages']}.", ""]
    lines += ["## Teachers", ""]
    if teachers:
        # A summary written before the OLD check has no OLD counts.
        stats = [(name, s["answers"], s["with_code"], s["passed"], s.get("passed_old_too", "not run"),
                  s.get("old_infra", "not run"), s["items_passed"], s["kept_rows"])
                 for name, s in teachers.items() if isinstance(s, dict)]  # fmt: skip
        header = ("teacher", "answers", "one fence", "passed NEW", "also passed OLD", "OLD infra", "items passed NEW",
                  "rows kept")  # fmt: skip
        lines += _table(header, stats)
        lines += ["", f"Rows {teachers['rows']} on {teachers['items_with_rows']} of {len(items)} items.", ""]
    else:
        lines += ["Not run.", ""]
    lines += [f"Long plan: {longplan if longplan else 'not run'}.", "", "## Contamination (CodeUpdateArena)", ""]
    for name, report in contamination.items():
        if report:
            flags = {channel: report[channel]["flagged"] for channel in ("prose", "code")}
            lines.append(f"- {name}: flagged {flags}, CodeUpdateArena rows {report['cua']['rows']}")
        else:
            lines.append(f"- {name}: not run")
    lines += ["", "## Spend (USD, journaled token counts at the meter's rates)", ""]
    lines += _table(("provider", "spent", "cap"), [(name, f"{spent[name]:.4f}", caps[name]) for name in caps])
    lines += ["", "## Examples", ""]
    by_item: dict[str, list[dict]] = {}
    for row in rows:
        by_item.setdefault(row["meta"]["item"], []).append(row)
    step = max(1, len(items) // EXAMPLES)
    for item in items[::step][:EXAMPLES]:
        lines += _example(item, by_item.get(item["id"], []))
    return "\n".join(lines).rstrip() + "\n"
