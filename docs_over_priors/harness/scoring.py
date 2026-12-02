"""Score a model answer: extract the code, screen it, run it in the sandbox and judge its outputs here."""

from dataclasses import dataclass

from docs_over_priors.harness.expectations import Suite, matches, suite_from_data
from docs_over_priors.harness.extraction import extract_code_block
from docs_over_priors.harness.sandbox import DEFAULT_LIMITS, RAN, SandboxLimits, run_in_sandbox
from docs_over_priors.harness.screening import ALLOWED_IMPORTS, find_violations

PASSED = "passed"
MAX_SHOWN_CHARS = 120


@dataclass(frozen=True)
class ScoreResult:
    """`status` is `passed` or the reason the answer earned no reward."""

    status: str
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status == PASSED

    @property
    def reward(self) -> float:
        return 1.0 if self.passed else 0.0


def score_response(
    response: str, shim_source: str, tests: dict, limits: SandboxLimits = DEFAULT_LIMITS
) -> ScoreResult:
    """Reward 1.0 only when the response holds one python block whose entry point (`solve` unless the suite names
    another function) passes `tests`."""
    code = extract_code_block(response)
    if code is None:
        return ScoreResult("no_code", "expected exactly one ```python block")
    return score_code(code, shim_source, tests, limits)


def score_code(code: str, shim_source: str, tests: dict, limits: SandboxLimits = DEFAULT_LIMITS) -> ScoreResult:
    """Judge `code` against a stored suite (see `expectations`); the suite never reaches the sandbox."""
    suite = suite_from_data(tests)
    try:
        violations = find_violations(code, ALLOWED_IMPORTS | set(suite.imports))
    except SyntaxError as error:
        return ScoreResult("syntax_error", str(error))
    except ValueError as error:
        return ScoreResult("rejected", str(error))
    if violations:
        return ScoreResult("rejected", "; ".join(violations[:3]))
    result = run_in_sandbox(
        code, shim_source, [list(case.args) for case in suite.cases], limits, suite.entry_point, suite.imports
    )
    if result.status != RAN:
        return ScoreResult(result.status, result.detail)
    return judge(suite, result.outcomes)


def judge(suite: Suite, outcomes) -> ScoreResult:
    """Compare each call's outcome with its expected value; the first difference decides."""
    for index, (case, outcome) in enumerate(zip(suite.cases, outcomes, strict=True)):
        if not outcome.ok:
            return ScoreResult("error", f"case {index}: {outcome.error}")
        try:
            same = matches(outcome.value, case.expected)
        except RecursionError:
            same = False
        if not same:
            return ScoreResult(
                "failed", f"case {index}: expected {_shown(case.expected)}, got {_shown(outcome.value)}"
            )
    return ScoreResult(PASSED)


def _shown(value: object) -> str:
    try:
        text = repr(value)
    except RecursionError:
        text = "<deeply nested value>"
    return text[:MAX_SHOWN_CHARS]
