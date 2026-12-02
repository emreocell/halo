"""Parity goldens for scorer verdicts: exact status and detail of benign probe answers.

The synthetic suite pins the scorer apart from generation; the generated items pin what the reference, the habitual
answer and the unmutated-API answer earn; the CUA row pins the external benchmark's own runner. Regenerate on purpose
with `DOP_UPDATE_GOLDEN=1` (see `golden_files`).
"""

import pytest

from docs_over_priors.build.splits import split_pairs
from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.harness.expectations import Case, Suite, suite_from_data, suite_to_data
from docs_over_priors.harness.sandbox import SandboxLimits
from docs_over_priors.harness.scoring import ScoreResult, score_code, score_response
from docs_over_priors.pool import POOL_BY_NAME
from docs_over_priors.tests.golden_files import check_golden

SHIM = "def ping():\n    return 'pong'\n"
DOUBLE = suite_to_data(Suite((Case((1,), 2), Case((2,), 4))))
TIMEOUT_LIMITS = SandboxLimits(timeout_seconds=1.5)
OVERFLOW_VALUE = "'x' * 5_000_000"
SYNTHETIC_SNIPPETS = {
    "reference": ("def solve(x):\n    return x * 2\n", None),
    "wrong_value": ("def solve(x):\n    return x + 2\n", None),
    "wrong_type": ("def solve(x):\n    return float(x * 2)\n", None),
    "infinite_loop": ("def solve(x):\n    while True:\n        pass\n", TIMEOUT_LIMITS),
    "import_time_loop": ("while True:\n    pass\n", TIMEOUT_LIMITS),
    "raises": ("def solve(x):\n    raise ValueError('boom')\n", None),
    "raises_system_exit": ("def solve(x):\n    raise SystemExit(3)\n", None),
    "raises_at_import": ("raise RuntimeError('at import')\n", None),
    "unbounded_recursion": ("def solve(x):\n    return solve(x)\n", None),
    "non_plain_value": ("def solve(x):\n    return object()\n", None),
    "output_overflow": (f"def solve(x):\n    return {OVERFLOW_VALUE}\n", None),
    "print_flood_is_ignored": ("def solve(x):\n    print('x' * 5_000_000)\n    return x * 2\n", None),
    "no_solve": ("def other(x):\n    return x\n", None),
    "banned_import": ("import os\n\n\ndef solve(x):\n    return x * 2\n", None),
}


def fenced(code: str) -> str:
    return f"Answer:\n```python\n{code}```\n"


def verdict(result: ScoreResult) -> list:
    return [result.status, result.detail]


def test_synthetic_suite_verdicts_match_the_golden_file():
    actual = {
        name: verdict(score_code(code, SHIM, DOUBLE, limits or SandboxLimits()))
        for name, (code, limits) in SYNTHETIC_SNIPPETS.items()
    }
    actual["no_code_block"] = verdict(score_response("I would call the function.", SHIM, DOUBLE))
    actual["two_code_blocks"] = verdict(score_response(fenced("x = 1\n") * 2, SHIM, DOUBLE))
    actual["response_reference"] = verdict(score_response(fenced(SYNTHETIC_SNIPPETS["reference"][0]), SHIM, DOUBLE))
    check_golden("scorer_synthetic", actual)


def test_syntax_error_is_reported_before_anything_runs():
    # The message text is the interpreter's, so only the status is pinned.
    assert score_code("def solve(x) return x\n", SHIM, DOUBLE).status == "syntax_error"


def generated_item(family: str, function: str, seed: int, difficulty: int, split: str, presentation: str):
    return generate_item(FAMILIES[family], POOL_BY_NAME[function], seed, difficulty, split_pairs(split), presentation)


ITEMS = {
    "module/arg_order/nlargest/11": ("arg_order", "nlargest", 11, 1, "train", "module"),
    "module/rename/batched/3": ("rename", "batched", 3, 1, "train", "module"),
    "module/default_flip/exp2/1000706000": ("default_flip", "exp2", 1000706000, 4, "eval", "module"),
    "in_place/rename/fmod/1000700000": ("rename", "fmod", 1000700000, 3, "eval", "in_place"),
}


@pytest.mark.parametrize("name", ITEMS)
def test_generated_item_verdicts_match_the_golden_file(name):
    item = generated_item(*ITEMS[name])
    mutated, control = item.mutated, item.control
    entry_point = suite_from_data(mutated.tests).entry_point
    probes = {
        "reference": mutated.reference_solution,
        "naive": mutated.naive_solution,
        "unmutated_api_answer": control.reference_solution,
        "raises": f"def {entry_point}(*args, **kwargs):\n    raise ValueError('boom')\n",
        "output_overflow": f"def {entry_point}(*args, **kwargs):\n    return {OVERFLOW_VALUE}\n",
    }
    shims = {"unmutated_api_answer": control.shim_source}
    actual = {
        probe: verdict(score_response(fenced(code), shims.get(probe, mutated.shim_source), mutated.tests))
        for probe, code in probes.items()
    }
    timeout_code = f"def {entry_point}(*args, **kwargs):\n    while True:\n        pass\n"
    actual["infinite_loop"] = verdict(score_code(timeout_code, mutated.shim_source, mutated.tests, TIMEOUT_LIMITS))
    check_golden(f"scorer_item_{name.replace('/', '_')}", actual)


UNIT_TESTS = "def test_nine():\n    assert solve(9) == 6\n\ndef test_sixteen():\n    assert solve(16) == 8\n"
CUA_ROW = {
    "prog_syn_id": "[math.sqrt]:[update-0]:[prog_syn-0]",
    "problem": "Return the updated square root of x.",
    "solution_signature": "def solve(x):",
    "imports": "import math\nold_sqrt = math.sqrt",
    "unit_tests": UNIT_TESTS,
    "ref_solution": "import math\n\n\ndef solve(x):\n    return math.sqrt(x)\n",
    "update": {
        "api_path": "math.sqrt",
        "package": "math",
        "update_type": "modify-output-semantics",
        "description": "math.sqrt now returns twice the root.",
        "docstring": "Returns 2 * sqrt(x).",
        "signature": "math.sqrt(x)",
        "implementation": "def sqrt(x):\n    return old_sqrt(x) * 2\n",
    },
}
CUA_ANSWERS = {
    "reference": CUA_ROW["ref_solution"],
    "habitual_api_use": "import math\n\n\ndef solve(x):\n    return old_sqrt(x)\n",
    "wrong_without_update": "def solve(x):\n    return x ** 0.5\n",
    "right_even_without_update": "def solve(x):\n    return 2 * x ** 0.5\n",
    "infinite_loop": "def solve(x):\n    while True:\n        pass\n",
    "raises": "def solve(x):\n    raise ValueError('boom')\n",
    "raises_at_import": "raise ValueError('boom')\n",
    "banned_import": "import os\n\n\ndef solve(x):\n    return 2 * x ** 0.5\n",
}


def program_verdict(run: cua.ProgramRun) -> list:
    return [run.status, run.stage, [list(test) for test in run.tests], run.detail]


def test_code_update_arena_verdicts_match_the_golden_file(monkeypatch):
    monkeypatch.setattr(cua, "FAST_TIMEOUT_SECONDS", 2.0)
    check = cua.check_reference(CUA_ROW)
    actual = {
        "check_reference": [check.scorable, check.stale_fails, check.reason, check.missing_module, check.stale_unrun]
    }
    for name, code in CUA_ANSWERS.items():
        score = cua.score_candidate(CUA_ROW, fenced(code))
        actual[name] = [score.status, score.passed, score.upass, score.detail]
    score = cua.score_candidate(CUA_ROW, "no fenced block at all")
    actual["no_code_block"] = [score.status, score.passed, score.upass, score.detail]
    limits = cua.ProgramLimits(timeout_seconds=15)
    for patched in (True, False):
        actual[f"run_program_reference_patched_{patched}"] = program_verdict(
            cua.run_program(CUA_ROW, CUA_ROW["ref_solution"], patched, limits)
        )
    monkeypatch.setattr(cua, "MAX_RESULT_BYTES", 64)
    actual["run_program_result_over_the_cap"] = program_verdict(
        cua.run_program(CUA_ROW, CUA_ROW["ref_solution"], True, limits)
    )
    check_golden("scorer_code_update_arena", actual)
