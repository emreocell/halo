"""Draft pandas release-note tasks for verify-kit without executing generated code."""

import argparse
import ast
import hashlib
import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.distill.teachers import latest_requests, query_teacher
from docs_over_priors.realchange.helper import DEFAULT_HELPER, HELPERS, NEBIUS_HELPERS, parse_json_reply

logger = logging.getLogger(__name__)

RUNTIMES = ("pandas-1.3.5", "pandas-1.5.3", "pandas-2.0.3", "pandas-2.1.4", "pandas-2.2.3")
BUG_FIX = re.compile(
    r"^\s*(?:bug\b|fix(?:ed|es)? (?:a |the )?(?:bug|regression)\b|regression\b)",
    re.IGNORECASE,
)
DOCUMENTED_CHANGE = re.compile(
    r"\b(?:documented (?:behavior|behaviour|default|semantics|contract)|"
    r"the default (?:is now|changed|was changed)|now defaults? to|"
    r"default (?:value|behavior|behaviour) (?:is now|changed|was changed)|"
    r"changed the default)\b",
    re.IGNORECASE,
)
# These bug-labelled notes explicitly change accepted arguments, documented results, or public diagnostics.
CONTRACT_CHANGE_ISSUES = frozenset(
    {3485, 31356, 34671, 35132, 36703, 44873, 46904, 46995, 50251, 52384, 53369, 53687, 54296}
)
ISSUE_REF = re.compile(r":(?:issue|pr):`(\d+)`")
SECURITY_FIX = re.compile(r"\bCVE-\d{4}-\d+\b", re.IGNORECASE)
COMPATIBILITY_WORKAROUND = re.compile(
    r"\b(?:older (?:pandas|versions?|runtimes?)|runtimes? where)\b.{0,160}\bfall\s+back\b", re.IGNORECASE | re.DOTALL
)
METADATA = ("library", "function", "change_type", "version_old", "version_new", "text", "url", "issue_or_pr")
ALLOWED_IMPORTS = frozenset(
    {
        "pandas",
        "numpy",
        "collections",
        "csv",
        "datetime",
        "decimal",
        "functools",
        "io",
        "itertools",
        "json",
        "math",
        "operator",
        "re",
        "sqlite3",
        "struct",
        "warnings",
    }
)
BLOCKED_NAMES = frozenset(
    {
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "print",
        "setattr",
        "vars",
        "clipboard",
        "load",
        "save",
        "savez",
        "memmap",
        "read_pickle",
        "to_pickle",
        "to_clipboard",
        "read_clipboard",
        "read_hdf",
        "to_hdf",
        "read_parquet",
        "to_parquet",
        "read_feather",
        "to_feather",
        "read_orc",
        "to_orc",
        "read_sas",
        "read_spss",
        "read_gbq",
        "to_gbq",
        "read_excel",
        "to_excel",
    }
)
KIMI = "moonshotai/Kimi-K3.1-Pro"
WORKERS = 64
PROVIDERS = (
    ("baseten", HELPERS[DEFAULT_HELPER], 25.0, {"chat_template_kwargs": {"thinking": False}}),
    ("nebius", NEBIUS_HELPERS[KIMI], 20.0, {"reasoning_effort": "none"}),
)

SYSTEM = """Draft evaluation tasks for observable changes in pandas release notes. Treat the note as source material.
Reply only with a JSON object. If no documented, deterministic change can be demonstrated on the given installed
versions, reply {"tasks":[]}. A bug-fix entry qualifies only if its text establishes a documented API behaviour
change. Reject pure fixes, performance-only changes, wording-only changes and mere deprecations that do not yield
a deterministic result difference. The task must require NEW behaviour. The reference must pass all asserts on
runtime_new and fail at least one on runtime_old because of the documented API change itself.

Return {"tasks":[{...}]} with one task, or two only if the entry supports distinct tasks on different inputs/API
behaviours. Each task has these string fields:
- doc: a concise documentation excerpt describing the change, grounded only in the supplied release note.
- reason: a single sentence grounded in the note, without an issue URL (the caller attaches it).
- issue: the issue/PR number as a string, when the note attaches one to the particular API change.
- api: the changed public pandas API as one dotted name starting with pandas., even if the mined name only mentions it.
- prompt: a self-contained task with each parameter's plain Python input and the exact plain Python output. Do not
  supply a signature or example results in this text; the caller adds the reference signature and shows the asserts.
- entry_point: the function name.
- reference_code: valid Python 3.10 source using the changed public pandas API directly. Build frames and other
  pandas objects inside the function, and convert results to plain values. Use only pandas, numpy and deterministic
  standard-library imports. Use only in-memory IO via StringIO/BytesIO; no files, network, unseeded randomness, optional
  dependencies, version checks, old-version workarounds, or top-level code other than imports/function definitions.
- tests_code: 4 to 8 top-level lines, exactly the shape `assert function(<literal args>) == <literal expected>`.
  For None/bools also use ==, and if comparing floats, round the reference output before comparison. Use distinct
  inputs and hand-compute expected values. No calls in arguments or expected values, no NaN/Inf, no imports.
- runtime_old and runtime_new: choose from the supplied older/newer tags, preferring the closest valid pair.
Every task should have a clear semantic difference when projected to plain values."""
REPAIR = (
    'Draft again with buildable imports and exact plain Python assertions, or return {"tasks":[]} if infeasible. '
    "Put four to eight different inputs in tests_code as one newline-delimited string. For example, use "
    "`assert solve([1, None]) == [1]`. Put any missing-value objects, timestamp objects, dtype conversion, and "
    "exception or warning capture inside the reference function. Return only plain values from it. "
    "Use only installed dependencies, and keep the documented API change as the cause of the old-version failure."
)


def version_tuple(version: str) -> tuple[int, ...]:
    return tuple(map(int, version.split(".")))


def runtime_choices(version: str) -> tuple[list[str], list[str]]:
    release = version_tuple(version)
    old = [tag for tag in RUNTIMES if version_tuple(tag.removeprefix("pandas-")) < release]
    return old, [tag for tag in RUNTIMES if tag not in old]


def triage(rows: list[dict]) -> tuple[dict[str, dict], Counter]:
    """Filter pandas rows and group duplicate records for a single release-note entry."""
    candidates = {}
    counts = Counter()
    for row in rows:
        if row["library"] != "pandas":
            continue
        counts["pandas rows"] += 1
        old, new = runtime_choices(row["version_new"])
        if not old or not new:
            counts["outside verifier image coverage"] += 1
        elif SECURITY_FIX.search(row["text"]):
            counts["security-fix notes"] += 1
        elif (
            BUG_FIX.search(row["text"])
            and row["issue_or_pr"] not in CONTRACT_CHANGE_ISSUES
            and not DOCUMENTED_CHANGE.search(row["text"])
        ):
            counts["pure bug-fix notes"] += 1
        else:
            identity = json.dumps([row["version_new"], row["function"], row["text"]], ensure_ascii=True)
            change_id = "pandas-" + hashlib.sha256(identity.encode()).hexdigest()[:20]
            if change_id in candidates:
                counts["duplicate records for the same release note"] += 1
            else:
                candidates[change_id] = row
    counts["shortlisted changes"] = len(candidates)
    return candidates, counts


def build_prompt(change_id: str, row: dict) -> dict:
    old, new = runtime_choices(row["version_new"])
    source = {key: row[key] for key in METADATA if key != "library"}
    user = {"runtime_old_choices": old, "runtime_new_choices": new, "release_note": source}
    return {
        "id": f"{change_id}-{hashlib.sha256(SYSTEM.encode()).hexdigest()[:8]}",
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(user)}],
    }


def validate_reference(source: str, entry_point: str) -> str:
    tree = ast.parse(source, feature_version=(3, 10))
    if not all(isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)) for node in tree.body):
        raise ValueError("reference has top-level work")
    entries = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == entry_point]
    if len(entries) != 1:
        raise ValueError("reference is missing a unique entry point")
    uses_pandas = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [item.name for item in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(name.split(".")[0] not in ALLOWED_IMPORTS for name in names):
                raise ValueError("reference has an unsupported import")
            uses_pandas |= any(name.split(".")[0] == "pandas" for name in names)
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in BLOCKED_NAMES or name.startswith("__"):
                raise ValueError("reference uses a blocked name")
    if not uses_pandas:
        raise ValueError("reference does not import pandas")
    return f"{entry_point}({ast.unparse(entries[0].args)})"


def plain_value(value: object) -> bool:
    if isinstance(value, (list, tuple)):
        return all(map(plain_value, value))
    if isinstance(value, dict):
        return all(plain_value(key) and plain_value(item) for key, item in value.items())
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or type(value) in (bool, int, str)


def validate_tests(source: str, entry_point: str) -> None:
    body = ast.parse(source, feature_version=(3, 10)).body
    if not 4 <= len(body) <= 8:
        raise ValueError("expected 4–8 assertions")
    inputs = set()
    for node in body:
        test = node.test if isinstance(node, ast.Assert) and node.msg is None else None
        if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], (ast.Eq, ast.Is)):
            raise ValueError("expected plain equality assertions")
        call = test.left
        selectors = []
        while isinstance(call, ast.Subscript):
            selectors.append(ast.literal_eval(call.slice))
            call = call.value
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != entry_point:
            raise ValueError("assert does not call the entry point")
        if any(keyword.arg is None for keyword in call.keywords):
            raise ValueError("assert uses unpacking")
        args = [ast.literal_eval(value) for value in call.args]
        kwargs = {item.arg: ast.literal_eval(item.value) for item in call.keywords}
        expected = ast.literal_eval(test.comparators[0])
        if isinstance(test.ops[0], ast.Is) and expected is not None and type(expected) is not bool:
            raise ValueError("identity assertion must compare with None or bool")
        if not all(map(plain_value, (args, kwargs, selectors, expected))):
            raise ValueError("assert values must be plain literals")
        inputs.add(repr((args, sorted(kwargs.items()), selectors)))
    if len(inputs) != len(body):
        raise ValueError("assertions repeat an input")


def parse_tasks(reply: str, change_id: str, row: dict, provider: str, model: str) -> tuple[list[dict], str]:
    """Accept only structurally valid verifier items; all code stays as source strings."""
    try:
        payload = parse_json_reply(reply)
    except ValueError:
        return [], "unparseable reply"
    tasks = payload.get("tasks") if isinstance(payload, dict) else None
    if not isinstance(tasks, list) or len(tasks) > 2:
        return [], "invalid task list"
    if not tasks:
        return [], "infeasible"
    old, new = runtime_choices(row["version_new"])
    records = []
    entry_points = set()
    for index, task in enumerate(tasks, 1):
        try:
            if isinstance(task.get("tests_code"), list):
                task = {**task, "tests_code": "\n".join(task["tests_code"])}
            fields = (
                "doc",
                "reason",
                "api",
                "prompt",
                "entry_point",
                "reference_code",
                "tests_code",
                "runtime_old",
                "runtime_new",
            )
            item = {
                field: task[field].strip() for field in fields if isinstance(task[field], str) and task[field].strip()
            }
            if set(item) != set(fields) or item["runtime_old"] not in old or item["runtime_new"] not in new:
                raise ValueError("missing fields or runtimes do not bracket the release")
            if COMPATIBILITY_WORKAROUND.search(item["prompt"]):
                raise ValueError("task asks for a compatibility workaround")
            entry = item["entry_point"]
            if (
                entry in entry_points
                or not entry.isidentifier()
                or not re.fullmatch(r"pandas(?:\.[a-zA-Z_]\w*)+", item["api"])
            ):
                raise ValueError("invalid or duplicate entry point")
            signature = validate_reference(item["reference_code"], entry)
            validate_tests(item["tests_code"], entry)
        except (AttributeError, KeyError, TypeError, ValueError, SyntaxError, RecursionError):
            continue
        entry_points.add(entry)
        item["prompt"] = f"Implement `{signature}`.\n\n{item['prompt']}"
        issue_refs = set(ISSUE_REF.findall(row["text"]))
        stated_issue = str(task.get("issue", ""))
        issue = stated_issue if stated_issue in issue_refs else row["issue_or_pr"]
        if issue:
            item["issue_url"] = f"https://github.com/pandas-dev/pandas/issues/{issue}"
            item["reason"] = f"{item['reason'].rstrip('.')} ({item['issue_url']})."
        records.append(
            {
                "id": f"{change_id}-{index}",
                **item,
                **{key: row[key] for key in METADATA},
                "candidate_id": change_id,
                "helper": model,
                "helper_provider": provider,
            }
        )
    return records, "drafted" if records else "failed static checks"


def select_tasks(records: dict[str, list[dict]], outcomes: dict[str, str]) -> list[dict]:
    """Cap duplicate drafts for the same API and release-note change at two distinct tasks."""
    drafts = []
    changes = Counter()
    seen = set()
    for change_id, tasks in records.items():
        before = len(drafts)
        for task in tasks:
            change = (task["version_new"], task["text"], task["api"], task.get("issue_url"))
            signature = (change, task["reference_code"], task["tests_code"])
            if changes[change] == 2 or signature in seen:
                continue
            changes[change] += 1
            seen.add(signature)
            drafts.append(task)
        if len(drafts) == before:
            outcomes[change_id] = "duplicate draft from the same release note"
    return drafts


def write_report(out: Path, counts: Counter, outcomes: dict, drafts: list[dict], usage: dict) -> None:
    drafted = sum(outcome == "drafted" for outcome in outcomes.values())
    infeasible = sum(outcome == "infeasible" for outcome in outcomes.values())
    duplicates = sum(outcome == "duplicate draft from the same release note" for outcome in outcomes.values())
    totals = {
        **counts,
        "shortlisted candidates with drafts": drafted,
        "infeasible after helper review": infeasible,
        "candidates covered by another draft": duplicates,
        "shortlisted without a draft or infeasibility verdict": counts["shortlisted changes"]
        - drafted
        - infeasible
        - duplicates,
        "draft tasks": len(drafts),
    }
    lines = [
        "# Pandas release-note drafts",
        "",
        "Drafting and static checks only. The old/new behaviour still needs Linux verify-kit execution.",
        "",
        "The shortlist covers observable public API changes that the available images can bracket. Bug-labelled notes "
        "advance only when they describe a public contract change. The helper reviews remaining entries for deterministic "
        "plain-Python tasks.",
        "",
        "| Count | Rows or changes |",
        "| --- | ---: |",
        *(f"| {label} | {count:,} |" for label, count in totals.items()),
        "",
        "| Provider | Draft tasks | Estimated USD | Budget USD | HTTP 429s |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    by_provider = Counter(item["helper_provider"] for item in drafts)
    for provider, _, budget, _ in PROVIDERS:
        summary = usage.get(provider, {})
        lines.append(
            f"| {provider} | {by_provider[provider]:,} | {summary.get('cost_usd', 0):.4f} | "
            f"{budget:.2f} | {summary.get('rate_limits', 0):,} |"
        )
    lines += [
        "",
        "Spend uses journaled token counts and undiscounted list rates, including the pilot. "
        "[Baseten pricing](https://www.baseten.co/pricing/) · "
        "[Nebius pricing](https://nebius.com/models/moonshotai/Kimi-K3.1-Pro)",
    ]
    unresolved = Counter(
        outcome
        for outcome in outcomes.values()
        if outcome not in {"drafted", "infeasible", "duplicate draft from the same release note"}
    )
    if unresolved:
        lines += ["", *(f"- {count:,} with {outcome}" for outcome, count in sorted(unresolved.items()))]
    lines += [
        "",
        "| Draft change type | Tasks |",
        "| --- | ---: |",
        *(
            f"| {kind} | {count:,} |"
            for kind, count in sorted(Counter(item["change_type"] for item in drafts).items())
        ),
    ]
    lines += ["", "## Examples", ""]
    examples = []
    example_changes = set()
    for old, new in zip(RUNTIMES, RUNTIMES[1:], strict=False):
        item = next(
            (
                item
                for item in drafts
                if (item["runtime_old"], item["runtime_new"]) == (old, new)
                and item["candidate_id"] not in example_changes
            ),
            None,
        )
        if item:
            examples.append(item)
            example_changes.add(item["candidate_id"])
    for item in drafts:
        if len(examples) == 5:
            break
        if item["candidate_id"] not in example_changes:
            examples.append(item)
            example_changes.add(item["candidate_id"])
    for item in examples:
        lines += [
            f"### {item['id']}",
            "",
            f"`{item['api']}` · {item['change_type']} · `{item['runtime_old']}` → `{item['runtime_new']}`",
            "",
            item["doc"],
            "",
            item["reason"],
            "",
            item["prompt"],
            "",
            f"[Release note]({item['url']})",
            "",
        ]
    target = out / "report.md"
    tmp = target.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(target)


def run(
    source: Path,
    out: Path,
    *,
    limit: int | None,
    from_journals: bool = False,
    resume_fallback: bool = False,
    query=query_teacher,
) -> dict:
    candidates, counts = triage(read_jsonl(source))
    selected = dict(list(candidates.items())[:limit])
    records, usage = {}, {}
    outcomes = dict.fromkeys(selected, "unanswered")
    out.mkdir(parents=True, exist_ok=True)
    for stage, (provider, teacher, budget, extra) in enumerate((*PROVIDERS, PROVIDERS[-1])):
        pending = {key: row for key, row in selected.items() if outcomes[key] not in {"drafted", "infeasible"}}
        prompts = {change_id: build_prompt(change_id, row) for change_id, row in pending.items()}
        if stage == len(PROVIDERS):
            for prompt in prompts.values():
                prompt["id"] += "-repair"
                prompt["prompt"].append({"role": "user", "content": REPAIR})
        journal = out / f"{provider}.journal.jsonl"
        if pending and not from_journals and not (provider == "baseten" and resume_fallback):
            key = os.environ.get(teacher.key_env, "")
            if key and key.isascii() and key.isprintable() and not any(c.isspace() for c in key):
                queue = [prompts[change_id] for change_id in pending]
                batch_size = WORKERS * 2 if provider == "baseten" else len(queue)
                for start in range(0, len(queue), batch_size):
                    summary = query(
                        teacher,
                        queue[start : start + batch_size],
                        journal,
                        samples=1,
                        temperature=0.2,
                        max_tokens=2200,
                        budget=budget,
                        key=key,
                        workers=WORKERS,
                        extra_body=extra,
                    )
                    logger.info(
                        "%s journal: %d requests, %d HTTP 429 responses, $%.4f estimated",
                        provider,
                        summary["requests"],
                        summary["rate_limits"],
                        summary["cost_usd"],
                    )
                    if summary["budget_stop"] or (
                        provider == "baseten" and summary["errors"] and summary["rate_limits"]
                    ):
                        break
            else:
                logger.warning("%s credential unavailable", provider)
        if not journal.exists():
            continue
        history = read_jsonl(journal)
        usage[provider] = {
            "cost_usd": sum(row["cost"] for row in history),
            "rate_limits": sum(row["rate_limits"] for row in history),
        }
        replies = latest_requests(journal)
        for change_id, row in pending.items():
            reply = replies.get((prompts[change_id]["id"], 0))
            if not reply:
                continue
            if reply["error"] or reply.get("finish_reason") == "length":
                outcomes[change_id] = "provider error or truncated reply"
                continue
            tasks, outcomes[change_id] = parse_tasks(reply["text"], change_id, row, provider, teacher.model)
            if tasks:
                records[change_id] = tasks
    drafts = select_tasks({change_id: records[change_id] for change_id in selected if change_id in records}, outcomes)
    target = out / "drafts.jsonl"
    tmp = target.with_suffix(".jsonl.tmp")
    write_jsonl(tmp, drafts)
    tmp.replace(target)
    write_report(out, counts, outcomes, drafts, usage)
    return {"triage": dict(counts), "outcomes": dict(Counter(outcomes.values())), "drafts": len(drafts)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, help="Draft only the first N shortlisted changes for a pilot.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--triage-only", action="store_true")
    modes.add_argument("--from-journals", action="store_true", help="Rebuild the artifacts without API requests.")
    modes.add_argument(
        "--resume-fallback", action="store_true", help="Reuse Baseten replies and send the remainder to Nebius."
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.triage_only:
        _, result = triage(read_jsonl(args.source))
    else:
        result = run(
            args.source,
            args.out,
            limit=args.limit,
            from_journals=args.from_journals,
            resume_fallback=args.resume_fallback,
        )
    logger.info("%s", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
