"""Compare training conversations with the natural evaluation slice."""

import argparse
import json
import re
import sys
from pathlib import Path

from docs_over_priors.catalog.update_notice import STANDARD_LIBRARY
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.data_pipeline.leakage import prompt_fingerprint
from docs_over_priors.eval import contamination as c
from docs_over_priors.natural.changes import CHANGES
from docs_over_priors.natural.cua_overlap import function_paths
from docs_over_priors.natural.items import build_rows

PROMPT_TEMPLATE = (
    STANDARD_LIBRARY.title,
    STANDARD_LIBRARY.intro,
    "Reply with one ```python code block that holds the complete function, imports included.",
    "Implement this function:",
    "Scenario:",
    "Problem:",
)


def prompt_body(text: str) -> str:
    for piece in PROMPT_TEMPLATE:
        text = text.replace(piece, " ")
    return text


def build_report(train: list[dict], natural: list[dict], paths: list[str]) -> dict:
    train_docs: dict[str, list[c.Document]] = {name: [] for name in c.CHANNELS}
    natural_docs: dict[str, list[c.Document]] = {name: [] for name in c.CHANNELS}
    seen: dict[str, set[str]] = {name: set() for name in c.CHANNELS}
    for index, row in enumerate(train):
        for position, turn in enumerate(row["prompt"]):
            if turn["role"] == "system":
                continue
            name = c.CODE if turn["role"] == "assistant" else c.PROSE
            content = c.code_body(turn["content"]) if name == c.CODE else prompt_body(turn["content"])
            text = c.normalise(content, c.CHANNELS[name])
            if text and text not in seen[name]:
                seen[name].add(text)
                train_docs[name].append(c.Document(f"train:{index}#{position}", text))
    for row in natural:
        for position, turn in enumerate(row["prompt"]):
            if turn["role"] != "system":
                text = c.normalise(prompt_body(turn["content"]), c.CHANNELS[c.PROSE])
                natural_docs[c.PROSE].append(c.Document(f"{row['id']}#{position}", text))
        for field in ("reference_solution", "naive_solution"):
            text = c.normalise(row[field], c.CHANNELS[c.CODE])
            natural_docs[c.CODE].append(c.Document(f"{row['id']}#{field}", text))
    fingerprints = {prompt_fingerprint(row) for row in natural}
    pattern = re.compile(r"(?<![\w.])(?:" + "|".join(map(re.escape, paths)) + r")(?![\w])") if paths else None
    named = {}
    if pattern is not None:
        for index, row in enumerate(train):
            if hits := pattern.findall("\n".join(turn["content"] for turn in row["prompt"])):
                named[index] = sorted(set(hits))
    return {
        "natural_items": len(natural),
        "train_rows": len(train),
        "identical_prompt_fingerprints": sum(prompt_fingerprint(row) in fingerprints for row in train),
        "rows_naming_natural_paths": named,
        **c.build_report(train_docs, natural_docs),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    paths = sorted(
        {path for change in CHANGES.values() for path in function_paths(change)}
        | {change.api for change in CHANGES.values() if "." in change.api}
    )
    report = build_report(read_jsonl(args.train), build_rows(), paths)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "items": report["natural_items"],
        "identical_prompts": report["identical_prompt_fingerprints"],
        "rows_naming_natural_paths": len(report["rows_naming_natural_paths"]),
        "flagged": {name: report[name]["flagged"] for name in c.CHANNELS},
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    return int(
        bool(summary["identical_prompts"] or summary["rows_naming_natural_paths"] or any(summary["flagged"].values()))
    )


if __name__ == "__main__":
    sys.exit(main())
