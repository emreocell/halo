"""Shared screening and subprocess verdicts for Python benchmark suites."""

from collections.abc import Callable
from dataclasses import dataclass

from docs_over_priors.eval import cua_program
from docs_over_priors.eval.cua_program import RAN, STAGE_ERROR, ProgramLimits
from docs_over_priors.harness.screening import find_violations

PASSED = "passed"
FAILED = "failed"
TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class Verdict:
    status: str
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status == PASSED


def run_suite(setup: str, solution: str, tests: str, limits: ProgramLimits | None) -> cua_program.ProgramRun:
    return cua_program.run_program(
        {
            "imports": setup,
            "implementation": "",
            "api_path": "",
            "solution": solution,
            "unit_tests": tests,
            "patched": False,
        },
        limits or ProgramLimits(TIMEOUT_SECONDS),
        None,
        max_result_bytes=1024 * 1024,
    )


def judge_code(code: str, run: Callable[[], cua_program.ProgramRun]) -> Verdict:
    """Screen candidate source before calling the contained subprocess."""
    try:
        violations = find_violations(code)
    except SyntaxError as error:
        return Verdict("syntax_error", str(error))
    except ValueError as error:
        return Verdict("rejected", str(error))
    if violations:
        return Verdict("rejected", "; ".join(violations[:3]))
    result = run()
    if result.status == STAGE_ERROR:
        return Verdict("error", f"{result.stage}: {result.detail}"[: cua_program.MAX_DETAIL_CHARS])
    if result.status != RAN:
        return Verdict(result.status, result.detail)
    return Verdict(PASSED) if result.all_passed else Verdict(FAILED, result.detail)
