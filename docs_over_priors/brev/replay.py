"""Prepare frozen benchmark prompts and adapt saved answers to evaluator callbacks without executing code."""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from docs_over_priors.anywhere.evals import FINAL_CUA_ITEMS, FINAL_CUA_SAMPLES
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import humaneval
from docs_over_priors.eval.paired import CUA_BENCHMARK, CUA_CONDITIONS

CUA_DEV = "cua-dev"
SOURCE_SHA256 = {
    CUA_DEV: "d5380a7fa2e7b95ba28c1066ad4eb4214b771d84f35ab104b12ac9da3e8ebd27",
    humaneval.NAME: humaneval.PINNED_SHA256,
}


def _reference_ids(reference: Path, benchmark: str, conditions: tuple[str | None, ...], samples: int) -> set[str]:
    cells = {(condition, sample): set() for condition in conditions for sample in range(samples)}
    for row in read_jsonl(reference):
        if row.get("benchmark") != benchmark:
            continue
        cell = (row.get("condition"), row["sample"])
        if cell not in cells or row["id"] in cells[cell]:
            raise ValueError(f"Invalid or duplicate {benchmark} reference cell for {row['id']!r}")
        cells[cell].add(row["id"])
    first = next(iter(cells.values()))
    if not first or any(ids != first for ids in cells.values()):
        raise ValueError(f"{benchmark} reference cells do not share a complete cohort")
    return first


def prepare_prompts(gate: str, source: Path, reference: Path) -> list[dict]:
    """Render the pinned source rows in the order and conditions of the existing evaluator."""
    if gate == CUA_DEV:
        ids = _reference_ids(reference, CUA_BENCHMARK, CUA_CONDITIONS, FINAL_CUA_SAMPLES)
    elif gate == humaneval.NAME:
        ids = _reference_ids(reference, humaneval.NAME, (None,), 1)
    else:
        raise ValueError(f"Unsupported replay benchmark {gate!r}")
    return render_prompts(gate, source, ids)


def render_prompts(gate: str, source: Path, ids: set[str]) -> list[dict]:
    """Render the supplied cohort in canonical evaluator order and verify the source hash."""
    if gate == CUA_DEV:
        options = cua.Options(source, source.parent, FINAL_CUA_ITEMS, cua.DEFAULT_MAX_NEW_TOKENS)
        rows, digest = cua.load_rows(options)
        selected = [
            row for row in cua.select_rows(rows, options.count) if row["prog_syn_id"] in ids and cua.is_dev(row["prog_syn_id"])
        ]
        if len(selected) != len(ids) or {row["prog_syn_id"] for row in selected} != ids:
            raise ValueError("CUA reference IDs differ from the sampled canonical DEV cohort")
        prompts = [
            {"id": f"{condition}/{row['prog_syn_id']}", "prompt": cua.build_messages(row, condition == "documented")}
            for condition in CUA_CONDITIONS
            for row in selected
        ]
    elif gate == humaneval.NAME:
        options = humaneval.Options(source, source.parent, humaneval.DEFAULT_MAX_NEW_TOKENS)
        problems, digest = humaneval.load_problems(options)
        prompts = [
            {"id": problem["task_id"], "prompt": humaneval.build_messages(problem)}
            for problem in problems
            if problem["task_id"] in ids
        ]
        if len(prompts) != len(ids):
            raise ValueError("HumanEval reference IDs differ from the canonical dataset")
    else:
        raise ValueError(f"Unsupported replay benchmark {gate!r}")
    if digest != SOURCE_SHA256[gate]:
        raise ValueError(f"{gate} source SHA-256 mismatch: {digest}")
    return prompts


def build_replay(gate: str, prompts: list[dict], samples: list[dict]) -> Callable[[list[list[dict]], int, int], list[str]]:
    """Return a single-use evaluator generator callback that checks cohort, seed, and token-limit agreement."""
    if gate == CUA_DEV:
        conditions = [
            [row for row in prompts if row["id"].startswith(f"{condition}/")] for condition in CUA_CONDITIONS
        ]
        if any(not rows for rows in conditions) or sum(map(len, conditions)) != len(prompts):
            raise ValueError("CUA prompts need both documented and undocumented conditions")
        count, initial_seed, token_limit = FINAL_CUA_SAMPLES, cua.SAMPLE_SEED, cua.DEFAULT_MAX_NEW_TOKENS
    elif gate == humaneval.NAME:
        conditions = [prompts]
        count, initial_seed, token_limit = 1, humaneval.SAMPLE_SEED, humaneval.DEFAULT_MAX_NEW_TOKENS
    else:
        raise ValueError(f"Unsupported replay benchmark {gate!r}")

    by_id = {}
    for record in samples:
        item_id = record["id"]
        if item_id in by_id:
            raise ValueError(f"duplicate sample row {item_id!r}")
        completion, finish = record["completions"], record["finish_reasons"]
        if not all(isinstance(values, list) and len(values) == count for values in (completion, finish)):
            raise ValueError(f"Incorrect sample count for {item_id!r}; expected {count}")
        if not all(isinstance(value, str) for value in completion + finish):
            raise ValueError(f"Invalid sample content for {item_id!r}")
        by_id[item_id] = completion
    expected = {row["id"] for row in prompts}
    if not expected or len(expected) != len(prompts) or expected != by_id.keys():
        raise ValueError(f"{gate} output coverage does not match the prepared prompts")
    batches = iter((rows, sample) for rows in conditions for sample in range(count))

    def generate(messages: list[list[dict]], seed: int, max_tokens: int) -> list[str]:
        batch = next(batches, None)
        if batch is None:
            raise ValueError(f"{gate} requested an extra replay batch")
        rows, sample = batch
        if (seed, max_tokens) != (initial_seed + sample, token_limit):
            raise ValueError(f"{gate} replay seed or token limit differs from the frozen sampler")
        # A reference check can pass in this runtime for an item the frozen cohort lacks (a flaky reference): that item
        # gets an empty answer, which runs no code, and the caller drops its verdicts. Every frozen item stays required.
        answers, position = [], 0
        for message in messages:
            if position < len(rows) and message == rows[position]["prompt"]:
                answers.append(by_id[rows[position]["id"]][sample])
                position += 1
            else:
                answers.append("")
        if position != len(rows):
            raise ValueError(f"{gate} scorer selected a different cohort or prompt order")
        return answers

    return generate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare"])
    parser.add_argument("gate", choices=SOURCE_SHA256)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() in (args.source.resolve(), args.reference.resolve()):
        parser.error("--output must differ from the source and reference")
    prompts = prepare_prompts(args.gate, args.source, args.reference)
    write_jsonl(args.output, prompts)
    sys.stdout.write(f"{args.gate}: prepared {len(prompts)} prompts\n")


if __name__ == "__main__":
    main()
