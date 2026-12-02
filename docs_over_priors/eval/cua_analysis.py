"""Describe CodeUpdateArena outcomes and compare matched items, using saved JSONL only.

Pass --runs base=base.jsonl ref=ref.jsonl. For standalone score files, --generations
base=gen_doc.jsonl supplies original answers and condition. Use --arena for signatures and test arity.
The first run is the comparison baseline. Counts are separated by prompt condition. Rows of one item and condition
that carry a `sample` index are one item's samples: categories count every sample, and pass and UPass are compared
as per-item fractions.
"""

import argparse
import ast
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.eval.code_update_arena import MAX_SOURCE_CHARS, extract_solution

CONDITIONS = {"doc": "documented", "nodoc": "undocumented"}
CALL_ARGUMENT = re.compile(
    r"unexpected keyword argument|missing .*required .*argument|multiple values for argument|"
    r"takes .*arguments? .*given|positional.only arguments? passed as keyword|takes no keyword arguments",
    re.I,
)
TYPE_OR_SHAPE = re.compile(
    r"values? to unpack|not enough values to unpack|not (?:iterable|subscriptable|reversible)|"
    r"has no attribute '(?:group|shape|dtype|size|tolist)'|incompatible with tensor size|"
    r"not supported between instances|got <generator object|expected \[.*?but got \(|"
    r"expected \[(?!\[)[^\]]*\],? but got \[\[|expected (?![({\[])[^,]+, but got \(",
    re.I,
)


@dataclass(frozen=True)
class Sample:
    category: str
    passed: bool
    upass: bool | None


@dataclass(frozen=True)
class Outcome:
    """One item under one condition: its samples in sample order (a single one for a run without `sample` rows)."""

    package: str
    update_type: str
    samples: tuple[Sample, ...]

    @property
    def categories(self) -> Counter:
        return Counter(sample.category for sample in self.samples)

    @property
    def category(self) -> str:
        """The most common category, the first sample's on a tie."""
        return self.categories.most_common(1)[0][0]

    @property
    def pass_fraction(self) -> float:
        return sum(sample.passed for sample in self.samples) / len(self.samples)

    @property
    def upass_fraction(self) -> float | None:
        decided = [sample.upass for sample in self.samples if sample.upass is not None]
        return sum(decided) / len(decided) if decided else None


def _calls_old_name(code: str, old: str, signature: str) -> bool:
    """Look for an imported or qualified call to the old API alone on a rename."""
    updated = re.match(r"(?:def\s+)?([\w.]+)\s*\(", signature.strip())
    if not old or not updated or len(code) > MAX_SOURCE_CHARS:
        return False
    new_name = updated[1].rsplit(".", 1)[-1]
    if new_name == old.rsplit(".", 1)[-1]:
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError, ValueError):
        return False
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            aliases.update({a.asname or a.name: f"{node.module}.{a.name}" for a in node.names})
        elif isinstance(node, ast.Import):
            aliases.update({a.asname: a.name for a in node.names if a.asname})
    old_call = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = node.func
        attrs = []
        while isinstance(target, ast.Attribute):
            attrs.append(target.attr)
            target = target.value
        if attrs and attrs[0] == new_name:
            return False
        if isinstance(target, ast.Name):
            path = ".".join([aliases.get(target.id, target.id), *reversed(attrs)])
            if path.rsplit(".", 1)[-1] == new_name:
                return False
            old_call |= path == old
    return old_call


def _tests_violate_signature(item: dict, error: str) -> bool:
    """Require direct positional test calls that all violate the advertised entry point's arity."""
    try:
        signature = item["solution_signature"].strip().removesuffix(":") + ":\n    pass"
        function = ast.parse(signature).body[0]
        tests = ast.parse(item["unit_tests"])
    except (SyntaxError, RecursionError, ValueError, IndexError):
        return False
    if not isinstance(function, ast.FunctionDef) or not re.search(rf"\b{re.escape(function.name)}\(\)", error):
        return False
    args = function.args
    maximum = len(args.posonlyargs) + len(args.args)
    minimum = maximum - len(args.defaults)
    calls = [
        node
        for node in ast.walk(tests)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == function.name
    ]
    return bool(calls) and all(
        not call.keywords
        and not any(isinstance(arg, ast.Starred) for arg in call.args)
        and (len(call.args) < minimum or (args.vararg is None and len(call.args) > maximum))
        for call in calls
    )


def classify(row: dict, arena_item: dict | None = None) -> str:
    """Assign one observable outcome. A failed assertion alone does not identify the faulty API call."""
    if row["new_all"]:
        if row.get("stale_unrun") and row["old_all"] is None:
            return "stale_run_unavailable"
        return "conflict_insensitive" if row["old_all"] else "upass"
    status = row["status"]
    error = row["error"]
    if status in {"generation_error", "unscorable", "timeout", "crashed", "output_overflow"} or error.startswith(
        ("no result within ", "timeout", "output_overflow")
    ):
        return "generation_or_execution_issue"
    if status == "no_code":
        return "no_code_or_truncated"
    if re.search(r"\b(?:SyntaxError|IndentationError|TabError)\b|^syntax:", error):
        return "syntax"
    if status == "rejected":
        return "screen_rejection"
    if row["update_type"] == "modify-function-name" and _calls_old_name(
        row.get("code") or "", row.get("api_path", ""), row.get("signature", "")
    ):
        return "old_api_called"
    if re.search(r"\b(?:ImportError|ModuleNotFoundError|NameError|UnboundLocalError)\b", error):
        return "import_or_name"
    if "TypeError:" in error and CALL_ARGUMENT.search(error):
        if arena_item and _tests_violate_signature(arena_item, error):
            return "test_signature_conflict"
        return "call_arguments"
    if TYPE_OR_SHAPE.search(error):
        return "type_or_shape"
    if "AssertionError" in error:
        return "result_mismatch"
    if re.search(r"\b(?:ValueError|ZeroDivisionError|RuntimeError):", error):
        return "value_or_runtime_error"
    return "unresolved"


def _records(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}: expected an object")
                yield row


def _index(path: Path, field: str) -> dict[str, dict]:
    records = {}
    for row in _records(path):
        key = row[field]
        if key in records:
            raise ValueError(f"{path}: duplicate {field} {key!r}")
        records[key] = row
    return records


def _legacy_row(row: dict, path: Path, gen: dict, update: dict) -> dict:
    match = re.match(r"score_(doc|nodoc)(?:_|$)", path.stem)
    condition = gen.get("cond", match[1] if match else None)
    if condition not in CONDITIONS:
        raise ValueError(f"{path}: standalone scores lack a recognized condition; supply --generations")
    if match and condition != match[1]:
        raise ValueError(f"{path}: generation condition disagrees with score filename")
    if gen and any(
        row[key] != gen.get(source) for key, source in (("usage", "usage"), ("gen_error", "error")) if key in row
    ):
        raise ValueError(f"{path}: generation metadata mismatch for {row['id']}")
    error = row.get("new_err") or ""
    if row.get("gen_error"):
        status = "generation_error"
    elif not row["has_code"]:
        status = "no_code"
    elif row.get("screen"):
        status, error = "rejected", row["screen"]
    else:
        status = row.get("new_status") or "failed"
    return {
        **row,
        "condition": CONDITIONS[condition],
        "status": status,
        "error": error,
        "code": extract_solution(gen["text"]) if gen.get("text") else None,
        "signature": update.get("signature", ""),
    }


def load_run(path: Path, generations: Path | None = None, arena: dict | None = None) -> dict:
    answers = _index(generations, "id") if generations is not None else {}
    collected: dict[tuple[str, str], dict[int, Sample]] = {}
    labels: dict[tuple[str, str], tuple[str, str]] = {}
    for row in _records(path):
        if "family" in row and "outcomes" in row and "benchmark" not in row:
            continue  # Local synthetic scores share this file.
        item = row["id"]
        arena_item = arena[item] if arena is not None else None
        if "has_code" in row and "new_status" in row:
            gen = answers.pop(item) if generations is not None else {}
            update = arena_item["update"] if arena_item else {}
            row = _legacy_row(row, path, gen, update)
        elif row.get("benchmark") != "code_update_arena":
            raise ValueError(f"{path}: unrecognized record for {item}")
        if arena_item and any(
            row[field] != arena_item["update"][field] for field in ("package", "update_type", "api_path")
        ):
            raise ValueError(f"{path}: arena metadata mismatch for {item}")
        key = (row["condition"], item)
        sample = row.get("sample", 0)
        if key[0] not in CONDITIONS.values() or not isinstance(item, str) or not item:
            raise ValueError(f"{path}: invalid condition or id {key!r}")
        if type(sample) is not int or sample < 0:
            raise ValueError(f"{path}: invalid sample index for {key!r}")
        if sample in collected.get(key, {}):
            raise ValueError(f"{path}: duplicate condition, id and sample {(*key, sample)!r}")
        fresh, stale = row["new_all"], row["old_all"]
        stale_unrun = row.get("stale_unrun") is True and fresh and stale is None
        if type(fresh) is not bool or not (type(stale) is bool or (stale is None and (not fresh or stale_unrun))):
            raise ValueError(f"{path}: invalid two-environment outcome for {key!r}")
        lines = (row["error"] or "").splitlines()
        row["error"] = lines[0] if lines else ""
        upass = None if stale_unrun else fresh and stale is False
        collected.setdefault(key, {})[sample] = Sample(classify(row, arena_item), fresh, upass)
        labels[key] = (row["package"], row["update_type"])
    if answers:
        raise ValueError(f"{generations}: {len(answers)} unmatched generations")
    if not collected:
        raise ValueError(f"{path}: no scored CodeUpdateArena items")
    return {
        key: Outcome(*labels[key], tuple(samples[index] for index in sorted(samples)))
        for key, samples in collected.items()
    }


def summarize(run: dict) -> dict:
    summary = {}
    for (condition, _), item in run.items():
        group = summary.setdefault(
            condition,
            {
                "items": 0,
                "total": 0,
                "categories": Counter(),
                "by_package": defaultdict(Counter),
                "by_update_type": defaultdict(Counter),
            },
        )
        group["items"] += 1
        group["total"] += len(item.samples)
        group["categories"] += item.categories
        group["by_package"][item.package] += item.categories
        group["by_update_type"][item.update_type] += item.categories
    return summary


def compare(baseline: dict, candidate: dict) -> dict:
    comparisons = {}
    for condition, item_id in sorted(baseline.keys() | candidate.keys()):
        key = condition, item_id
        group = comparisons.setdefault(
            condition,
            {
                "paired": 0,
                "baseline_only": [],
                "candidate_only": [],
                "pass": {"fixed": [], "broken": []},
                "upass": {"fixed": [], "broken": []},
                "category_delta_by_package": defaultdict(Counter),
                "category_delta_by_update_type": defaultdict(Counter),
            },
        )
        if key not in baseline or key not in candidate:
            group["baseline_only" if key in baseline else "candidate_only"].append(item_id)
            continue
        before, after = baseline[key], candidate[key]
        if (before.package, before.update_type) != (after.package, after.update_type):
            raise ValueError(f"metadata differs for paired item {key!r}")
        group["paired"] += 1
        delta = after.categories
        delta.subtract(before.categories)
        for counts in (
            group["category_delta_by_package"][before.package],
            group["category_delta_by_update_type"][before.update_type],
        ):
            counts.update({name: change for name, change in delta.items() if change})
        sampled = len(before.samples) > 1 or len(after.samples) > 1
        for metric, first, second in (
            ("pass", before.pass_fraction, after.pass_fraction),
            ("upass", before.upass_fraction, after.upass_fraction),
        ):
            if first is not None and second is not None and first != second:
                entry = {"id": item_id, "before": before.category, "after": after.category}
                if sampled:
                    entry |= {"before_fraction": first, "after_fraction": second}
                group[metric]["fixed" if second > first else "broken"].append(entry)
    return comparisons


def _paths(values: list[str]) -> dict[str, Path]:
    paths = {}
    for entry in values:
        name, sep, path = entry.partition("=")
        if not name or not sep or not path or name in paths:
            raise ValueError(f"expected a unique NAME=FILE, got {entry!r}")
        paths[name] = Path(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, metavar="NAME=FILE")
    parser.add_argument("--generations", nargs="+", default=[], metavar="NAME=FILE", help="standalone answer sidecars")
    parser.add_argument(
        "--arena", type=Path, help="arena JSONL for test-contract evidence and standalone update signatures"
    )
    args = parser.parse_args(argv)
    try:
        paths, gens = _paths(args.runs), _paths(args.generations)
        if gens.keys() - paths.keys():
            raise ValueError("--generations contains a name missing from --runs")
        arena = _index(args.arena, "prog_syn_id") if args.arena else None
        runs = {name: load_run(path, gens.get(name), arena) for name, path in paths.items()}
        first = next(iter(runs))
        report = {
            "runs": {name: summarize(run) for name, run in runs.items()},
            "baseline": first,
            "comparisons": {name: compare(runs[first], run) for name, run in runs.items() if name != first},
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
