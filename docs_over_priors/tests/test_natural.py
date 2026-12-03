import ast
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from docs_over_priors.build.conflict_filter import ACCEPTED, NAIVE_PASSED
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.eval import run_eval
from docs_over_priors.harness.expectations import suite_from_data
from docs_over_priors.harness.screening import ALLOWED_IMPORTS, find_violations
from docs_over_priors.natural import __main__ as natural_cli
from docs_over_priors.natural import evaluation, gates, items, provenance
from docs_over_priors.natural.changes import CHANGES, SOURCE_KINDS
from docs_over_priors.natural.tasks import TASKS

PACKAGE = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE.parent
NETWORK_MODULES = {"ftplib", "http", "requests", "smtplib", "socket", "ssl", "urllib"}
# Evaluates the slice the way run_eval does, with every socket call refused, and reports what got imported.
OFFLINE_EVALUATION = """
import json
import socket
import sys


def refuse(*args, **keywords):
    raise OSError("the evaluation must not touch the network")


socket.socket.connect = refuse
socket.getaddrinfo = refuse

from docs_over_priors.eval import run_eval
from docs_over_priors.natural import evaluation

result = evaluation.run(evaluation.Options((0,), 8), lambda prompts, seed, limit: [""] * len(prompts), 2)
loaded = sorted(name for name in sys.modules if name.startswith("docs_over_priors.natural"))
print(json.dumps({"status": result["status"], "loaded": loaded, "external": sorted(run_eval.EXTERNAL_EVALS)}))
"""

# Candidates kept to show the gate at work: a pre-update habit (an explicit length check, a lambda, the negation
# trick) solves them, so they must never enter the slice.
REJECTED = {"natural-pack_crates", "natural-powers_of", "natural-int_max_heap_layout"}


@pytest.fixture(scope="module")
def rows():
    return items.build_rows()


@pytest.fixture(scope="module")
def verdicts(rows):
    return dict(zip((row["id"] for row in rows), gates.check_rows(rows, 4), strict=True))


def test_every_accepted_reference_passes_and_naive_fails_under_the_shim(rows, verdicts):
    accepted = {row_id for row_id, verdict in verdicts.items() if verdict.accepted}
    assert accepted == {row["id"] for row in rows} - REJECTED
    assert len(accepted) >= 80
    for row_id in accepted:
        assert verdicts[row_id].reason == ACCEPTED
        assert verdicts[row_id].naive_status in {"failed", "error", "rejected"}


def test_candidates_a_pre_update_habit_solves_are_rejected(verdicts):
    assert {row_id: verdicts[row_id].reason for row_id in REJECTED} == dict.fromkeys(REJECTED, NAIVE_PASSED)


def test_rows_are_deterministic_unique_and_marked_eval_only(rows):
    assert items.build_rows() == rows
    assert len({row["id"] for row in rows}) == len(rows) == len(TASKS)
    json.dumps(rows)
    for row in rows:
        meta = row["meta"]
        change = CHANGES[meta["change"]]
        assert row["split"] == "eval" and meta["eval_only"] is True
        assert meta["source"] == change.source
        assert re.fullmatch(r"python-(whatsnew|library-docs)-3\.1[234]", meta["source"])
        assert suite_from_data(row["tests"]).entry_point == meta["entry_point"]
        assert row["prompt"][0] == {"role": "system", "content": SYSTEM_MESSAGE}
        user = row["prompt"][1]["content"]
        assert change.quote in user and all(signature in user for signature in change.signatures)
        assert f"def {meta['entry_point']}(" in user


def test_solutions_pass_the_screen_and_define_the_entry_point(rows):
    for row in rows:
        for source in (row["reference_solution"], row["naive_solution"]):
            assert find_violations(source) == []
            assert f"def {row['meta']['entry_point']}(" in source


# Runs a shim's source alone in a fresh interpreter (some shims patch a standard-library class in place) and reports
# the modules it patches: {module: [replaced names, hidden names]}.
LOAD_SHIM = """
import json
import sys

namespace = {}
exec(compile(sys.stdin.read(), "shim.py", "exec"), namespace)
print(json.dumps({m: [sorted(r), list(h)] for m, (r, h) in namespace["_FACADE_PATCHES"].items()}))
"""


def test_every_shim_is_self_contained_and_patches_only_allowed_modules():
    for change in (change for change in CHANGES.values() if change.shim is not None):
        done = subprocess.run(
            [sys.executable, "-I", "-c", LOAD_SHIM],
            input=items.shim_source(change),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert done.returncode == 0, (change.key, done.stderr[-1000:])
        patches = json.loads(done.stdout)
        assert set(patches) == {change.module} <= ALLOWED_IMPORTS, change.key
        replaced, hidden = patches[change.module]
        assert replaced and hidden == [], change.key


def imported_names(path: Path) -> set[str]:
    """Every dotted name a file imports, `from a import b` counting as `a.b` too."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def imported_roots(path: Path) -> set[str]:
    return {name.split(".")[0] for name in imported_names(path)}


def test_every_shim_imports_only_what_the_sandbox_allows():
    shims = sorted((PACKAGE / "natural" / "shims").glob("[a-z]*.py"))
    assert len(shims) == sum(change.shim is not None for change in CHANGES.values())
    for path in shims:
        assert imported_roots(path) <= ALLOWED_IMPORTS, path.name


def test_only_the_fetch_module_may_reach_the_network_and_nothing_imports_it():
    modules = sorted((PACKAGE / "natural").rglob("*.py"))
    assert (PACKAGE / "natural" / "fetch.py") in modules
    for path in modules:
        if path.name != "fetch.py":
            assert not imported_roots(path) & NETWORK_MODULES, path.name
    for path in PACKAGE.rglob("*.py"):
        if path.name != "fetch.py" and "tests" not in path.parts:
            assert "docs_over_priors.natural.fetch" not in imported_names(path), path.name


def test_the_evaluation_path_runs_offline_and_never_imports_the_fetch_module():
    environment = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    done = subprocess.run(
        [sys.executable, "-c", OFFLINE_EVALUATION],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(done.stdout.splitlines()[-1])
    assert report["status"] == "ok" and "natural" in report["external"]
    assert "docs_over_priors.natural.evaluation" in report["loaded"]
    assert "docs_over_priors.natural.fetch" not in report["loaded"]


def test_every_change_is_used_by_a_task_and_every_task_names_a_change():
    assert {task.change for task in TASKS} == set(CHANGES)
    for task in TASKS:
        assert task.cases and task.naive_habit


def test_provenance_covers_every_quoted_page_and_the_credit_total():
    assert len({page.url for page in provenance.PAGES}) == len(provenance.PAGES)
    for page in provenance.PAGES:
        assert re.fullmatch(r"https://docs\.python\.org/3\.14/(whatsnew|library)/[\w.]+\.html", page.url)
        assert re.fullmatch(r"[0-9a-f]{64}", page.sha256)
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", page.fetched_on)
        assert page.rechecked_on == "" or re.fullmatch(r"\d{4}-\d{2}-\d{2}", page.rechecked_on)
        assert page.credits_used == 1 + bool(page.rechecked_on)
        assert page.characters > 0 and page.credits_used >= 1
    assert sum(page.credits_used for page in provenance.PAGES) == provenance.CREDITS_SPENT
    for change in CHANGES.values():
        assert change.source_kind in SOURCE_KINDS
        assert provenance.find_page(change.quote_url) is not None, change.quote_url
        assert provenance.find_page(change.reference_url) is not None, change.reference_url
    assert provenance.find_page("https://docs.python.org/3.14/library/os.html") is None


def test_cli_writes_only_the_accepted_rows(tmp_path, capsys):
    out = tmp_path / "natural.jsonl"
    assert natural_cli.main(["--out", str(out), "--workers", "4"]) == 0
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {row["id"] for row in written} == {task_id(task) for task in TASKS} - REJECTED
    printed = capsys.readouterr().out
    assert f"{len(written)} of {len(TASKS)} candidates accepted" in printed
    assert "naive_passed" in printed


def task_id(task):
    return f"natural-{task.name}"


def scripted(rows, solution):
    """A generator answering every natural prompt with the given solution of its row."""
    by_prompt = {row["prompt"][1]["content"]: row for row in rows}
    calls = []

    def generate(prompts, seed, max_new_tokens):
        calls.append((seed, len(prompts), max_new_tokens))
        return [f"```python\n{solution(by_prompt[prompt[1]['content']])}```" for prompt in prompts]

    return generate, calls


def test_evaluation_scores_gated_rows_per_seed_and_records_every_answer(rows, verdicts):
    accepted = [row for row in rows if verdicts[row["id"]].accepted]
    half = {row["id"] for row in accepted[::2]}
    generate, calls = scripted(
        rows, lambda row: row["reference_solution"] if row["id"] in half else row["naive_solution"]
    )
    recorded = []
    options = evaluation.Options(seeds=(0, 1), max_new_tokens=64)
    result = evaluation.run(options, generate, 4, record=recorded.append)
    assert calls == [(0, len(accepted), 64), (1, len(accepted), 64)]
    assert result["items"] == len(accepted)
    assert set(result["rejected_candidates"]) == REJECTED
    assert result["pass"]["per_seed"] == [len(half) / len(accepted)] * 2
    assert result["pass"]["pooled"]["passed"] == 2 * len(half)
    assert sum(rate["total"] for rate in result["by_change"].values()) == 2 * len(accepted)
    assert set(result["by_source"]) <= {change.source for change in CHANGES.values()}
    assert len(recorded) == 2 * len(accepted) and all(entry["benchmark"] == "natural" for entry in recorded)
    assert "natural (evaluation only" in evaluation.format_summary(result)


def test_evaluation_fails_loudly_when_a_reference_breaks(rows, monkeypatch):
    entry_point = rows[0]["meta"]["entry_point"]
    broken = {**rows[0], "reference_solution": f"def {entry_point}(*args):\n    return None\n"}
    monkeypatch.setattr(evaluation, "build_rows", lambda: [broken, *rows[1:3]])
    generate, _ = scripted(rows, lambda row: row["reference_solution"])
    with pytest.raises(RuntimeError, match=broken["id"]):
        evaluation.run(evaluation.Options(seeds=(0,), max_new_tokens=8), generate, 2)


def test_run_eval_reports_the_natural_slice_as_its_own_external_result(tmp_path, rows, monkeypatch):
    generate, _ = scripted(rows, lambda row: row["reference_solution"])

    class Generator:
        def __call__(self, prompts, seed, max_new_tokens=None):
            return [run_eval.Completion(text, 1, False) for text in generate(prompts, seed, max_new_tokens)]

        def describe(self):
            return {"scripted": True}

    out = tmp_path / "eval.json"
    argv = ["--model", "m", "--seeds", "3", "--n", "1", "--out", str(out), "--external", "natural"]
    code = run_eval.main(argv, load_generator=lambda settings: Generator(), build_rows=lambda *args: ([], {}))
    result = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    natural = result["external"]["natural"]
    assert natural["eval_only"] is True and natural["seeds"] == [3]
    assert natural["pass"]["mean"] == 1.0 and natural["items"] == len(rows) - len(REJECTED)


def test_pinned_expectations_hold_on_the_real_release_without_a_shim(rows):
    shipped = [row for row in rows if gates.ships_change(row)]
    if not shipped:
        pytest.skip("this interpreter ships none of the changes (3.13 or newer needed)")
    for row in shipped:
        verdict = gates.check_on_release(row)
        assert verdict.reason == (NAIVE_PASSED if row["id"] in REJECTED else ACCEPTED), (row["id"], verdict)


def test_release_check_refuses_an_interpreter_older_than_the_change(rows, monkeypatch):
    row = next(row for row in rows if row["meta"]["python_version"] == "3.14")
    monkeypatch.setattr(gates, "sys", types.SimpleNamespace(version_info=(3, 13, 0)))
    assert not gates.ships_change(row)
    with pytest.raises(RuntimeError, match="needs Python 3.14"):
        gates.check_on_release(row)
