"""Defaults for Docs-over-Priors evaluation entry points, and the optional answer instruction they share."""

DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_ITEMS = 128
DEFAULT_MAX_NEW_TOKENS = 700
DEFAULT_TEMPERATURE = 0.7
DEFAULT_BATCH_SIZE = 32
SAMPLE_SEED = 0

NO_INSTRUCTION = "none"
# One fixed sentence appended to the user turn of the code-update items; it is the prompting control for a model
# trained to open its answer with such a comment, so the wording names the behaviour and nothing else.
ANSWER_INSTRUCTIONS = {
    NO_INSTRUCTION: None,
    "rationale": (
        "Start your code with a comment of one or two lines that names what the documentation changed "
        "and how your code follows it."
    ),
}


def append_answer_instruction(messages: list[dict], name: str) -> list[dict]:
    """Copy of `messages` whose last user turn ends with the instruction `name` (unchanged for `none`)."""
    sentence = ANSWER_INSTRUCTIONS[name]
    if sentence is None:
        return messages
    last = max(index for index, message in enumerate(messages) if message["role"] == "user")
    return [
        {**message, "content": f"{message['content']}\n\n{sentence}"} if index == last else message
        for index, message in enumerate(messages)
    ]
