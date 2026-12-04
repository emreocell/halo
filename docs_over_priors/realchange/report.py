"""Render the pilot's report.md from the stage artifacts: yield per step, version and change type, cost and examples."""

import json
from collections import Counter
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.realchange.pages import PREVIOUS, VERSIONS
from docs_over_priors.realchange.verification import KEPT

# USD per second of an 8-core, 4 GiB Modal Sandbox (the published sandbox rates: 0.00003942 per core-second and
# 0.00000672 per GiB-second); the container seconds the run reports are an upper bound of what was billed.
SANDBOX_USD_PER_SECOND = 8 * 0.00003942 + 4 * 0.00000672
EXAMPLE_COUNT = 5
COLUMNS = ("candidates", "drafted", "verified", "kept", "items")


def _json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def helper_spend(work: Path) -> dict[str, float]:
    """USD per helper stage, summed from the request journals."""
    spend: Counter[str] = Counter()
    for journal in sorted(work.glob("*.journal.jsonl")):
        spend[journal.name.split("-", 1)[0]] += sum(row["cost"] for row in read_jsonl(journal))
    return {stage: round(cost, 4) for stage, cost in spend.items()}


def repeated_spend(work: Path) -> float:
    """USD spent on requests whose prompt id had already been answered earlier in the same journal."""
    repeated = 0.0
    for journal in sorted(work.glob("*.journal.jsonl")):
        answered: set[str] = set()
        for row in read_jsonl(journal):
            if not row["error"]:
                repeated += row["cost"] if row["id"] in answered else 0.0
                answered.add(row["id"])
    return round(repeated, 4)


def modal_seconds(work: Path) -> float:
    return sum(
        result["seconds"]
        for path in sorted(work.glob("runs-*.json"))
        for result in _json(path).values()  # type: ignore[union-attr]
    )


def funnel(work: Path, rows: list[dict]) -> dict[str, dict[str, Counter]]:
    """Per version and per change kind: candidates, drafted, verified and kept counts."""
    candidates = {row["id"]: row for row in read_jsonl(work / "candidates.jsonl")}
    drafted = {row["candidate"] for path in work.glob("drafts-*.jsonl") for row in read_jsonl(path)}
    verified = {
        row["candidate"] for path in work.glob("verdicts-*.jsonl") for row in read_jsonl(path) if row["reason"] == KEPT
    }
    items = Counter(row["meta"]["change"] for row in rows)
    table: dict[str, dict[str, Counter]] = {"version": {}, "kind": {}, "source": {}}
    for key, candidate in candidates.items():
        for axis, value in (
            ("version", candidate["version"]),
            ("kind", candidate["kind"]),
            ("source", candidate["source_kind"]),
        ):
            counts = table[axis].setdefault(value, Counter())
            counts["candidates"] += 1
            counts["drafted"] += key in drafted
            counts["verified"] += key in verified
            counts["kept"] += key in items
            counts["items"] += items[key]
    return table


def _table(title: str, counts: dict[str, Counter]) -> list[str]:
    lines = [
        f"| {title} | candidates | drafted | verified | kept changes | kept items |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    total: Counter[str] = Counter()
    for name in sorted(counts):
        lines.append(f"| {name} | " + " | ".join(str(counts[name][column]) for column in COLUMNS) + " |")
        total.update(counts[name])
    lines.append("| **all** | " + " | ".join(f"**{total[column]}**" for column in COLUMNS) + " |")
    return lines


def pick_examples(rows: list[dict]) -> list[dict]:
    """Up to EXAMPLE_COUNT rows spread over the versions and change kinds, in a stable order."""
    chosen, seen = [], set()
    for row in sorted(
        rows, key=lambda item: (item["meta"]["python_version"], item["meta"]["change_kind"], item["id"])
    ):
        key = (row["meta"]["python_version"], row["meta"]["change_kind"])
        if key not in seen:
            seen.add(key)
            chosen.append(row)
    step = max(len(chosen) // EXAMPLE_COUNT, 1)
    return chosen[::step][:EXAMPLE_COUNT]


def quoted_entry(doc: str) -> str:
    """The changelog quote of an update notice: the lines between its `Changelog entry` and `Signature` lines."""
    lines = doc.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("Changelog entry")) + 1
    end = next(index for index, line in enumerate(lines) if index >= start and line.startswith("Signature"))
    return " ".join(line.strip() for line in lines[start:end])


def _example(row: dict) -> list[str]:
    meta = row["meta"]
    old = meta["old_version"]
    reference = meta["verified"]["reference"]
    user = row["prompt"][1]["content"]
    problem = user.split("Problem:\n", 1)[1].split("\n\nImplement this function", 1)[0]
    return [
        f"### `{row['function']}`, {meta['change_kind']}, Python {meta['python_version']}",
        "",
        f"- Source: {meta['source_url']} (fetched {meta['fetched_on']}, page sha256 `{meta['page_sha256'][:16]}...`)",
        f"- Documentation snippet (quoted from the page): {quoted_entry(row['doc'])}",
        f"- Task: {problem}",
        f"- Reference under Python {meta['python_version']}: {reference[meta['python_version']]['status']}; "
        f"under {old}: {reference[old]['status']} {reference[old]['detail'][:110]}",
        "",
        "```python",
        row["reference_solution"].strip(),
        "```",
        "",
    ]


def render(work: Path, pages: Path, out: Path, contamination: dict | None) -> str:
    rows = read_jsonl(out / "items.jsonl")
    assembly = _json(out / "assembly.json")
    stages = assembly["stages"]  # type: ignore[index]
    extract, draft = _json(work / "extract_report.json"), _json(work / "draft_report.json")
    verify = {
        attempt: _json(work / f"verify_report-{attempt}.json")
        for attempt in (1, 2, 3)
        if (work / f"verify_report-{attempt}.json").exists()
    }
    variant = _json(work / "variant_report.json")
    fetch = _json(pages.parent / "fetch_stdout.json")
    scoring = _json(out / "scoring_check.json")
    helper, seconds = helper_spend(work), modal_seconds(work)
    tables = funnel(work, rows)
    pythons = next(iter(verify.values()))["pythons"]
    lines = [
        "# Real-change pilot: standard-library behaviour changes of Python 3.10 to 3.12 as TRAIN items",
        "",
        f"**{stages['kept']} verified, overlap-free items** covering {stages['kept_changes']} real changes, from "
        f"{stages['candidates']} mined candidates ({stages['kept_variants']} items are a second, different task on a change that "
        f"already has one). `items.jsonl` is in the item format of the build pipeline (`split: train`, `family: real_change`).",
        "",
        "## Yield per step",
        "",
        "| step | count |",
        "|---|---:|",
        f"| pages fetched with Firecrawl | {len(fetch['pages'])} |",
        f"| spans read by the helper | {extract['spans']} |",
        f"| changes the helper proposed | {extract['proposed']} |",
        f"| refused by the extraction gates (quote not verbatim, module, version, kind, signature) | {extract['proposed'] - extract['candidates'] - extract['duplicates']} |",
        f"| duplicates merged | {extract['duplicates']} |",
        f"| **candidates** | {extract['candidates']} |",
        f"| helper refused as untestable or its code screened out or malformed | {extract['candidates'] - draft['drafted']} |",
        f"| **drafted** (task, reference, habit solution, 3 to 6 tests; statically valid) | {draft['drafted']} |",
        f"| verified on attempt 1 (reference passes new and 3.12, fails old) | {verify[1]['reasons'].get(KEPT, 0)} |",
        f"| verified after one repair attempt | {stages['verified_by_attempt'].get('2', 0)} more |",
        f"| **verified changes** (one task each) | {stages['verified']} |",
        f"| second tasks drafted for those changes / verified | {variant['drafted']} / {stages['verified_variants']} |",
        f"| changes dropped for overlap with CodeUpdateArena or the natural slice | {stages['dropped_overlap']} |",
        f"| items dropped by the degenerate-answer gate | {stages['dropped_degenerate']} |",
        f"| **kept items** ({stages['kept_changes']} changes) | {stages['kept']} |",
        "",
        "Why drafts failed verification (attempt 1): "
        + ", ".join(f"{reason} {count}" for reason, count in verify[1]["reasons"].items() if reason != KEPT)
        + ".",
        "",
        "## Yield per Python version and change type",
        "",
        "`version` is the release that introduced the change (old interpreter = the release before it).",
        "",
        *_table("version", tables["version"]),
        "",
        *_table("change type", tables["kind"]),
        "",
        *_table("source", tables["source"]),
        "",
        f"Kept items whose habit solution (written from the old behaviour) also fails on the new release: "
        f"{stages['kept_with_failing_habit_solution']} of {stages['kept']}; on the others the old habit still passes, so those items "
        f"prove the change exists but are weak conflicts.",
        "",
        "## Verification",
        "",
        "Every reference and habit solution ran only in Modal Sandboxes (network blocked, 8 CPU, 4 GiB, the harness's own runner with "
        "its 10 s and 512 MiB per-call limits), once under each of: "
        + ", ".join(
            f"Python {pythons[version]}"
            for version in sorted(pythons, key=lambda name: tuple(map(int, name.split("."))))
        )
        + " (official `python:<version>-slim-bookworm` images pinned by digest, see `modal_verify.py`). "
        "A draft is kept only if its reference passes on the release that introduced the change and on 3.12 (the runtime the training "
        "pipeline scores in) and fails on the release before it with a wrong value or a raised error, not a syntax error. "
        "The per-item matrix is in `meta.verified`.",
        "",
        "End-to-end check: the final items went through `data_pipeline score-input` and `modal/score_batch.py` (Python 3.12 container), "
        f"the scorer the sampling and RFT stages use: {scoring['reference_solutions'].get('passed', 0)} of {scoring['items']} reference "
        f"solutions pass; the habit solutions give {scoring['habit_solutions']}.",
        "",
        "## Overlap and contamination",
        "",
    ]
    hits = assembly["overlap"]  # type: ignore[index]
    against = Counter(hit["against"] for items in hits.values() for hit in items)
    lines += [
        f"- Function-level overlap drops {len(hits)} verified candidates ({dict(against)}); "
        "CodeUpdateArena's 54 update targets and the natural slice's functions are compared by dotted path.",
    ]
    if contamination is not None:
        for channel in ("prose", "code"):
            section = contamination[channel]
            lines.append(
                f"- Contamination against CodeUpdateArena, {channel}: flagged={section['flagged']}, "
                f"max containment {section['ngram']['max_containment']}, exact substring matches of 50+ characters "
                f"{section['exact_substring']['matches']} (longest {section['exact_substring']['longest_chars']}), "
                f"max Jaccard {section['ngram']['jaccard']['max']}."
            )
    lines += [
        "",
        "## Cost",
        "",
        f"- Firecrawl: {fetch['credits_spent']} credits (budget 40; balance {fetch['credits_before']} -> {fetch['credits_after']}).",
        "- Helper (Baseten Model APIs, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, USD): "
        + ", ".join(f"{stage} {cost}" for stage, cost in helper.items())
        + f"; total {round(sum(helper.values()), 4)} (budget 15), of which {repeated_spend(work)} went to requests an "
        "accidental concurrent run of the same stage repeated.",
        f"- Modal: {round(seconds)} sandbox-seconds across all runs, at most {round(seconds * SANDBOX_USD_PER_SECOND, 2)} USD at the published sandbox rates "
        "(cap 1.5); the reference-scoring check of the final items is not included.",
        "",
        "## Examples",
        "",
    ]
    for row in pick_examples(rows):
        lines += _example(row)
    versions = ", ".join(f"{version} (old {PREVIOUS[version]})" for version in VERSIONS)
    lines += [
        "## Caveats",
        "",
        f"- Versions covered: {versions}; the 3.13 and 3.14 changes stay in the evaluation-only natural slice.",
        "- The runtime that scores these items is the real Python 3.12 standard library: the documented behaviour is the behaviour "
        "the interpreter has, so an item whose change dates from 3.10 or 3.11 is one the model may already know. "
        "Whether the documentation changes its answer is what a base-model pass rate with and without the notice would show; that run is not part of this pilot.",
        "- Expected values come from the helper and were checked by running the reference; a wrong expected value fails the reference and drops the item, "
        "but a test the reference and the habit solution both pass for the wrong reason is not detected beyond the old-release failure.",
        "- `data_pipeline` leakage checks accept only generated (family, function) pairs, so `check_train_items` refuses these rows until the real-change "
        "family is added to it; scoring (`score-input`, `score_batch`) reads them unchanged.",
        "",
    ]
    return "\n".join(lines)
