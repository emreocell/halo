import pytest

from docs_over_priors.harness.extraction import extract_code_block


def test_single_python_block_is_returned():
    response = "Here you go:\n```python\ndef solve(x):\n    return x\n```\nDone."
    assert extract_code_block(response) == "def solve(x):\n    return x\n"


def test_language_tag_is_case_insensitive():
    assert extract_code_block("```Python\nx = 1\n```") == "x = 1\n"


def test_crlf_line_endings_are_accepted():
    assert extract_code_block("```python\r\nx = 1\r\n```\r\n") == "x = 1\n"


@pytest.mark.parametrize(
    "response",
    [
        "no code at all",
        "```python\nx = 1\n```\n```python\ny = 2\n```",
        "```python\nx = 1\n",
        "```\nx = 1\n```",
        "```javascript\nx = 1\n```",
    ],
    ids=["no_block", "two_blocks", "unterminated", "untagged", "other_language"],
)
def test_anything_but_exactly_one_python_block_yields_none(response):
    assert extract_code_block(response) is None


def test_blocks_of_other_languages_do_not_count():
    response = "```bash\npip install x\n```\n```python\nx = 1\n```"
    assert extract_code_block(response) == "x = 1\n"


def test_empty_python_block_is_an_empty_string():
    assert extract_code_block("```python\n```") == ""
