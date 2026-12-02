"""Check stored tasks with the same scorer and degeneracy gate as the main items."""

from docs_over_priors.build.conflict_filter import check_degenerate
from docs_over_priors.data_pipeline.reference_sft import reference_answer
from docs_over_priors.general_tasks.catalog import Task
from docs_over_priors.harness.expectations import matches, suite_from_data
from docs_over_priors.harness.scoring import score_response


def audit_tasks(tasks: list[Task]) -> list[str]:
    """Return all reference, suite and degeneracy failures by task ID."""
    failures = []
    for task in tasks:
        try:
            suite = suite_from_data(task.tests)
        except (KeyError, TypeError, ValueError) as error:
            failures.append(f"{task.id}: malformed tests: {error}")
            continue

        if not 6 <= len(suite.cases) <= 10:
            failures.append(f"{task.id}: expected 6 to 10 cases, found {len(suite.cases)}")

        result = score_response(reference_answer(task.reference_solution), "", task.tests)
        if not result.passed:
            failures.append(f"{task.id}: reference {result.status}: {result.detail}")

        verdict = check_degenerate(task.tests)
        if verdict:
            failures.append(f"{task.id}: {verdict.reason}: {verdict.detail}")

        # The shared battery covers the first and last arguments.
        for index in range(1, min(len(case.args) for case in suite.cases) - 1):
            if all(matches(case.args[index], case.expected) for case in suite.cases):
                failures.append(f"{task.id}: echo of argument {index + 1} passes")
    return failures
