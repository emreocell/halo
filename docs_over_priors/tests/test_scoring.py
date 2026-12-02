import pytest

from docs_over_priors.catalog import FAMILIES, generate_item
from docs_over_priors.harness.expectations import suite_from_data
from docs_over_priors.harness.scoring import score_code, score_response
from docs_over_priors.pool import POOL_BY_NAME


@pytest.fixture(scope="module")
def item():
    return generate_item(FAMILIES["arg_order"], POOL_BY_NAME["nlargest"], seed=11)


def fenced(code: str) -> str:
    return f"Answer:\n```python\n{code}```\n"


def test_reference_response_earns_full_reward(item):
    result = score_response(fenced(item.mutated.reference_solution), item.mutated.shim_source, item.mutated.tests)
    assert result.passed
    assert result.reward == 1.0


def test_naive_response_earns_nothing(item):
    result = score_response(fenced(item.mutated.naive_solution), item.mutated.shim_source, item.mutated.tests)
    assert not result.passed
    assert result.reward == 0.0


def test_response_without_a_code_block_earns_nothing(item):
    result = score_response("I would call the function.", item.mutated.shim_source, item.mutated.tests)
    assert result.status == "no_code"
    assert result.reward == 0.0


def test_two_code_blocks_earn_nothing(item):
    response = fenced(item.mutated.reference_solution) * 2
    assert score_response(response, item.mutated.shim_source, item.mutated.tests).status == "no_code"


def test_missing_solve_earns_nothing(item):
    code = "import lib_api\n\n\ndef helper(n, iterable):\n    return lib_api.nlargest(iterable, n)\n"
    assert score_code(code, item.mutated.shim_source, item.mutated.tests).status == "no_solve"


def test_rebuilding_the_original_behaviour_without_the_library_earns_nothing(item):
    """The control twin's solution meets the task through the unmutated API; on the mutated item it must fail."""
    result = score_code(item.control.reference_solution, item.control.shim_source, item.mutated.tests)
    assert not result.passed


def test_wrong_answer_through_the_library_earns_nothing(item):
    first_case = suite_from_data(item.mutated.tests).cases[0]
    code = f"def solve(*args):\n    return {first_case.expected!r} if args == {first_case.args!r} else None\n"
    result = score_code(code, item.mutated.shim_source, item.mutated.tests)
    assert result.status == "failed"
    assert result.detail.startswith("case 1:")


def test_malformed_tests_are_refused(item):
    with pytest.raises(ValueError):
        score_code(item.mutated.reference_solution, item.mutated.shim_source, {"compare": "fuzzy", "cases": []})


def test_scoring_is_deterministic(item):
    first = score_code(item.mutated.reference_solution, item.mutated.shim_source, item.mutated.tests)
    second = score_code(item.mutated.reference_solution, item.mutated.shim_source, item.mutated.tests)
    assert first == second
