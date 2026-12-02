"""Reference SFT rows: the generator's oracle solution, answered in the format the task asks for."""

from docs_over_priors.data_pipeline.sft_rows import build_sft_row


def reference_answer(solution: str) -> str:
    return f"```python\n{solution.strip()}\n```"


def build_reference_rows(items: list[dict]) -> list[dict]:
    return [build_sft_row(item["prompt"], reference_answer(item["reference_solution"])) for item in items]
