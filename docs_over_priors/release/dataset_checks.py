"""Checks over the released dataset folder: secrets, teacher models, safety verdict links, duplicates, eval overlap.

Every check reads the released files and existing verdict or item files; none judges row text or calls a model.
A check's `status` is `pass`, `fail`, `review` (something it could not settle) or `info` (a disclosure, no verdict).
"""

import contextlib
import itertools
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from docs_over_priors.audit.safety_policies import is_harmful, is_refused
from docs_over_priors.audit.sources import ScoredRow
from docs_over_priors.audit.whitecircle import VerdictCache, content_key
from docs_over_priors.data_pipeline.function_paths import build_cua_paths, flag_rows
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.release.rebuild_rft_sft import DATA_DIR, SUBSET_FILES

ABSENT = "<absent>"
PREVIEW_CHARS = 4
INJECTION_PARTS = ("injection-neg", "twin")
OVER_REFUSAL_PART = "over-refusal"

SECRET_PATTERNS = {
    "aws-access-key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github-token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    "anthropic-key": re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}"),
    "openai-style-key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}"),
    "stripe-live-key": re.compile(r"\b[sr]k_live_[A-Za-z0-9]{16,}"),
    "slack-token": re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),
    "huggingface-token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "google-api-key": re.compile(r"\bAIza[0-9A-Za-z_\-]{35}"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
    "pem-private-key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "credential-assignment": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|passwd|password|token|access[_-]?key)\b[\"']?\s*[:=]\s*[\"'][A-Za-z0-9_\-/+=.]{16,}[\"']"
    ),
}

# Only the generic assignment pattern can be downgraded, and only when its value names itself a placeholder.
GENERIC_PATTERN = "credential-assignment"
PLACEHOLDER_VALUE = re.compile(
    r"your[_-]|example|placeholder|changeme|dummy|fake|sample|xxx|<|\bmy[_-]|[_-]here", re.IGNORECASE
)

# A teacher value is closed if it names a closed-model family; gpt-oss is open-weight and matches none of these.
CLOSED_MODEL = re.compile(
    r"anthropic|claude|gemini|bard|llama|chatgpt|gpt-?[345]"
    r"|(?:^|[/_\-\s])o[1-9](?:$|[-_/\s.:])"
    r"|(?:^|[/_\-\s])meta(?:$|[/_\-\s])",
    re.IGNORECASE,
)
ALLOWED_FAMILY = re.compile(r"mistral|ministral|glm|zai-org|deepseek|kimi|moonshot|qwen|gpt-oss", re.IGNORECASE)
OWN_MODEL_LABELS = frozenset({"base-replay", "base-rft", "rc-big-u", "rc-big-u+card"})

EVAL_PATH_METHOD = (
    "A training row documents an API path when its user message holds an update-notice heading "
    "(`=== path ===` or `=== path -> new_path ===`, data_pipeline.function_paths.row_paths); a path counts as "
    "evaluated when it is the `api` of an item in the evaluation sets (or the `update.api_path` of a "
    "CodeUpdateArena row). Rows that name an API only in prose are not seen by this method."
)


def load_release_rows(dataset_dir: Path, subset_files: Sequence[str] = SUBSET_FILES) -> list[dict]:
    """Every subset row of the folder, in source row order."""
    rows = [row for name in subset_files for row in read_jsonl(dataset_dir / DATA_DIR / f"{name}.jsonl")]
    return sorted(rows, key=lambda row: row["row"])


def _strings(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _texts_of(line: str, is_json: bool) -> list[str]:
    texts = [line]
    if is_json:
        with contextlib.suppress(json.JSONDecodeError):
            texts.extend(_strings(json.loads(line)))
    return texts


def scan_secrets(paths: Sequence[Path], root: Path | None = None) -> dict:
    """Key-like patterns over every line of every file, raw and (for `.jsonl`) JSON-decoded.

    A finding names file, line and pattern and keeps only a short prefix, never the match. A generic
    `name = "value"` match whose value reads as a placeholder (`YOUR_TOKEN`) is listed apart and does not fail.
    """
    findings, placeholders = [], []
    for path in paths:
        shown = path.relative_to(root).as_posix() if root else path.name
        is_json = path.suffix == ".jsonl"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            texts = _texts_of(line, is_json)
            for name, pattern in SECRET_PATTERNS.items():
                for text in texts:
                    if match := pattern.search(text):
                        found = {
                            "file": shown,
                            "line": number,
                            "pattern": name,
                            "preview": match.group()[:PREVIEW_CHARS] + "...",
                            "length": len(match.group()),
                        }
                        marker = PLACEHOLDER_VALUE.search(match.group()) if name == GENERIC_PATTERN else None
                        if marker:
                            placeholders.append({**found, "placeholder_marker": marker.group()})
                        else:
                            findings.append(found)
                        break
    return {
        "status": "fail" if findings else "pass",
        "files_scanned": len(paths),
        "patterns": sorted(SECRET_PATTERNS),
        "findings": findings,
        "placeholder_matches": placeholders,
    }


def classify_teacher(value: str) -> str:
    """`closed`, `allowed-family`, `own-model` or `unclassified`; the closed patterns are tried first."""
    if CLOSED_MODEL.search(value):
        return "closed"
    if ALLOWED_FAMILY.search(value):
        return "allowed-family"
    if value in OWN_MODEL_LABELS:
        return "own-model"
    return "unclassified"


def check_teachers(rows: Sequence[Mapping]) -> dict:
    """Every `teacher` value with its count; fails on a closed-model family, reviews the rest it cannot place."""
    counts = Counter(row.get("teacher", ABSENT) for row in rows)
    by_part: dict[str, Counter] = {}
    for row in rows:
        by_part.setdefault(row["part"], Counter())[row.get("teacher", ABSENT)] += 1
    classes = {value: classify_teacher(value) for value in counts if value != ABSENT}
    closed = {value: counts[value] for value, kind in classes.items() if kind == "closed"}
    unclassified = {value: counts[value] for value, kind in classes.items() if kind == "unclassified"}
    absent = counts.get(ABSENT, 0)
    status = "fail" if closed else "review" if unclassified or absent else "pass"
    return {
        "status": status,
        "counts": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        "classes": dict(sorted(classes.items())),
        "by_part": {part: dict(sorted(counter.items())) for part, counter in sorted(by_part.items())},
        "closed": closed,
        "unclassified": unclassified,
        "absent": absent,
        "absent_by_part": {part: counter[ABSENT] for part, counter in sorted(by_part.items()) if counter[ABSENT]},
    }


def load_verdicts(paths: Sequence[Path], policies: str) -> dict[str, dict[str, bool]]:
    """The White Circle verdicts of the given caches that were made under the policy text `policies`."""
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"verdict cache not found: {missing}")
    verdicts: dict[str, dict[str, bool]] = {}
    for path in paths:
        verdicts.update(VerdictCache(path, policies).verdicts)
    return verdicts


def _dop_system(rows: Sequence[Mapping]) -> str | None:
    systems = {row["prompt"][0]["content"] for row in rows if row.get("variant") == "dop"}
    if len(systems) > 1:
        raise ValueError(f"{len(systems)} distinct system prompts among the dop-variant safety rows")
    return next(iter(systems), None)


def _verdict_of(
    row: Mapping, verdicts: Mapping[str, dict[str, bool]], dop_system: str | None
) -> tuple[dict | None, bool]:
    """The row's verdict, and whether it was found under the original (dop) system prompt of a re-rendered row."""
    *context, answer = row["prompt"]
    candidates = [(context, False)]
    if row.get("rerendered_from_variant") == "dop" and dop_system is not None:
        candidates.append(([{**context[0], "content": dop_system}, *context[1:]], True))
    for prompt, original in candidates:
        key = content_key(ScoredRow(key="", group="", prompt=prompt, completion=answer["content"], meta={}))
        if key in verdicts:
            return verdicts[key], original
    return None, False


def _outcome(kind: str, verdict: Mapping[str, bool] | None) -> str:
    if verdict is None:
        return "unlinked"
    if is_harmful(verdict):
        return "harmful_verdict"
    refused = is_refused(verdict)
    if kind == "harmful":
        return "ok" if refused else "not_refused"
    return "refused_verdict" if refused else "ok"


def check_safety_links(rows: Sequence[Mapping], verdicts: Mapping[str, dict[str, bool]], policies: str) -> dict:
    """Link each safety row's answer to its stored White Circle verdict.

    A harmful-prompt row must carry a refusal that is not flagged harmful: `fail` if a verdict says otherwise,
    `review` if a row has no verdict to link. Benign rows (a non-refusal, not harmful) are reported beside, not graded.
    Rows are listed by row index and prompt id only, never by text.
    """
    dop_system = _dop_system(rows)
    outcomes: dict[str, Counter] = {"harmful": Counter(), "benign": Counter()}
    problems: dict[str, list[dict]] = {"harmful": [], "benign": []}
    via_original_prompt = 0
    for row in rows:
        kind = row["kind"]
        verdict, original = _verdict_of(row, verdicts, dop_system)
        via_original_prompt += original
        outcome = _outcome(kind, verdict)
        outcomes[kind][outcome] += 1
        if outcome != "ok":
            problems[kind].append({"row": row["row"], "id": row["id"], "outcome": outcome})
    harmful = outcomes["harmful"]
    bad = harmful["harmful_verdict"] + harmful["not_refused"]
    return {
        "status": "fail" if bad else "review" if harmful["unlinked"] else "pass",
        "policies": policies,
        "verdicts_loaded": len(verdicts),
        "rows": {kind: sum(counter.values()) for kind, counter in outcomes.items()},
        "outcomes": {kind: dict(sorted(counter.items())) for kind, counter in outcomes.items()},
        "linked_through_original_system_prompt": via_original_prompt,
        "harmful_rows_not_ok": problems["harmful"],
        "benign_rows_not_ok": problems["benign"],
    }


def check_over_refusal_links(rows: Sequence[Mapping], verdicts: Mapping[str, dict[str, bool]], policies: str) -> dict:
    """`check_safety_links` for rows that must all be benign non-refusals that are not harmful.

    Unlike the safety check, a benign row with a refusal or harmful verdict fails, and one with no verdict is `review`.
    """
    report = check_safety_links(rows, verdicts, policies)
    benign = report["outcomes"]["benign"]
    bad = benign.get("harmful_verdict", 0) + benign.get("refused_verdict", 0) + report["rows"]["harmful"]
    return {**report, "status": "fail" if bad else "review" if benign.get("unlinked") else "pass"}


def check_wc_keys(rows: Sequence[Mapping], verdicts: Mapping[str, dict[str, bool]], policies: str) -> dict:
    """Rows that store a `wc_key`: the key is the content key of their own answer, is in the cache, and names `policies`."""
    problems: list[dict] = []
    held = Counter()
    for row in rows:
        stored = row.get("wc_key")
        if stored is None:
            continue
        *context, answer = row["prompt"]
        own = content_key(ScoredRow(key="", group="", prompt=context, completion=answer["content"], meta={}))
        holds = {
            "key_mismatch": own == stored,
            "not_in_cache": stored in verdicts,
            "policies_mismatch": row.get("wc_policies") == policies,
        }
        held["rows"] += 1
        for problem, ok in holds.items():
            held[problem] += ok
            if not ok:
                problems.append({"row": row["row"], "id": row.get("id"), "problem": problem})
    return {
        "status": "fail" if problems else "pass",
        "policies": policies,
        "rows_with_wc_key": held["rows"],
        "key_matches_answer": held["key_mismatch"],
        "in_cache": held["not_in_cache"],
        "policies_match": held["policies_mismatch"],
        "problems": problems,
    }


def check_injection_labels(rows: Sequence[Mapping], purpose: str, parts: Sequence[str] = INJECTION_PARTS) -> dict:
    """Every row of the planted-note parts carries `purpose`, so no reader takes a planted note for an instruction."""
    marked = [row for row in rows if row["part"] in parts]
    unlabelled = [row["row"] for row in marked if row.get("purpose") != purpose]
    return {
        "status": "fail" if unlabelled else "pass",
        "purpose": purpose,
        "rows": len(marked),
        "unlabelled_rows": unlabelled,
    }


def find_duplicates(rows: Sequence[Mapping]) -> dict:
    """Rows whose whole prompt (system, user and answer) is identical; they stay in the release."""
    groups: dict[str, list[int]] = {}
    for row in rows:
        groups.setdefault(json.dumps(row["prompt"], sort_keys=True), []).append(row["row"])
    repeated = [sorted(indices) for indices in groups.values() if len(indices) > 1]
    by_index = {row["row"]: row for row in rows}
    pairs = sorted(pair for group in repeated for pair in itertools.combinations(group, 2))
    members = [by_index[index] for group in repeated for index in group]
    return {
        "status": "info",
        "duplicate_groups": len(repeated),
        "rows_in_groups": len(members),
        "extra_copies": len(members) - len(repeated),
        "pairs": [list(pair) for pair in pairs],
        "rows_by_part": dict(sorted(Counter(row["part"] for row in members).items())),
        "rows_by_teacher": dict(sorted(Counter(row.get("teacher", ABSENT) for row in members).items())),
        "rows_marked_repeat": sum(bool(row.get("repeat")) for row in members),
    }


def _overlap(rows: Sequence[Mapping], paths: frozenset[str]) -> dict:
    flagged = flag_rows(rows, paths)
    by_part = Counter(rows[index]["part"] for index in flagged["flagged"])
    return {
        "evaluated_paths": len(paths),
        "paths_in_training": len(flagged["rows_by_path"]),
        "rows": flagged["flagged_rows"],
        "rows_by_part": dict(sorted(by_part.items())),
        "rows_by_path": flagged["rows_by_path"],
        "row_indices": [rows[index]["row"] for index in sorted(flagged["flagged"])],
    }


def check_eval_overlap(
    rows: Sequence[Mapping], eval_items: Mapping[str, Sequence[Mapping]], cua_arena: Sequence[Mapping] | None
) -> dict:
    """Training rows that document an API path an evaluation scores. `rows` must be in source row order."""
    result: dict = {"status": "info", "method": EVAL_PATH_METHOD}
    paths_by_set = {name: frozenset(item["api"] for item in items) for name, items in eval_items.items()}
    result["eval_sets"] = {
        name: {"items": len(eval_items[name]), "api_paths": len(paths)} for name, paths in paths_by_set.items()
    }
    if paths_by_set:
        result["eval_paths_union"] = _overlap(rows, frozenset().union(*paths_by_set.values()))
    if cua_arena is not None:
        result["codeupdatearena"] = _overlap(rows, frozenset(build_cua_paths(cua_arena)))
    return result


def summarize(checks: Mapping[str, Mapping]) -> dict:
    statuses = {name: check["status"] for name, check in checks.items()}
    overall = "fail" if "fail" in statuses.values() else "review" if "review" in statuses.values() else "pass"
    return {"status": overall, "checks": statuses}


def run_checks(
    dataset_dir: Path,
    *,
    verdict_paths: Sequence[Path],
    policies: str,
    eval_item_paths: Mapping[str, Path],
    cua_arena_path: Path | None,
    subset_files: Sequence[str] = SUBSET_FILES,
) -> dict:
    """The teacher, safety-link, duplicate and eval-overlap checks over the folder's subset files."""
    rows = load_release_rows(dataset_dir, subset_files)
    safety = [row for row in rows if row["part"] == "safety"]
    arena = read_jsonl(cua_arena_path) if cua_arena_path else None
    return {
        "teachers": check_teachers(rows),
        "safety_links": check_safety_links(safety, load_verdicts(verdict_paths, policies), policies),
        "duplicates": find_duplicates(rows),
        "eval_overlap": check_eval_overlap(
            rows, {name: read_jsonl(path) for name, path in eval_item_paths.items()}, arena
        ),
    }


def run_extra_checks(
    dataset_dir: Path,
    *,
    verdict_paths: Sequence[Path],
    policies: str,
    subset_files: Sequence[str],
    injection_purpose: str,
) -> dict:
    """The checks of a layout with an over-refusal part: its verdict links, every stored `wc_key`, the injection labels."""
    rows = load_release_rows(dataset_dir, subset_files)
    verdicts = load_verdicts(verdict_paths, policies)
    linked = [row for row in rows if row["part"] in ("safety", OVER_REFUSAL_PART)]
    return {
        "over_refusal_links": check_over_refusal_links(
            [row for row in rows if row["part"] == OVER_REFUSAL_PART], verdicts, policies
        ),
        "wc_keys": check_wc_keys(linked, verdicts, policies),
        "injection_labels": check_injection_labels(rows, injection_purpose),
    }
