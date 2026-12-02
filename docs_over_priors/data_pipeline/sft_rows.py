"""Build SFT chat records."""


def build_sft_row(prompt: list[dict[str, str]], answer: str) -> dict:
    return {"prompt": [*prompt, {"role": "assistant", "content": answer}]}
