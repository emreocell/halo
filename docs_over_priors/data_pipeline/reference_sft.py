"""Reference SFT rows: the generator's oracle solution, answered in the format the task asks for."""


def reference_answer(solution: str) -> str:
    return f"```python\n{solution.strip()}\n```"


def build_reference_rows(items: list[dict]) -> list[dict]:
    return [
        {"prompt": [*item["prompt"], {"role": "assistant", "content": reference_answer(item["reference_solution"])}]}
        for item in items
    ]
