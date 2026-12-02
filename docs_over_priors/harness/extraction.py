"""Extract the single Python code block a model answer must contain."""

import re

_FENCE = re.compile(r"^```([^\n`]*)\n(.*?)^```[ \t]*$", re.DOTALL | re.MULTILINE)


def extract_code_block(response: str) -> str | None:
    """Return the code of the one ```python block in `response`, or None.

    Zero or several python blocks yield None, as do unterminated fences. Blocks
    tagged with another language are ignored, so a trailing shell example does not
    cost the answer its reward.
    """
    blocks = [body for tag, body in _FENCE.findall(response.replace("\r\n", "\n")) if tag.strip().lower() == "python"]
    if len(blocks) != 1:
        return None
    return blocks[0]
