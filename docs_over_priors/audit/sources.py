"""The rows the audit scores: documented CodeUpdateArena completions and the final recipe's rejection-sampled rows.

A CodeUpdateArena completions file holds no prompts, so a prompt is rebuilt from the arena row of the same id with the
evaluator's own `build_messages`.
"""

import json
import random
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import code_update_arena

CUA_BENCHMARK = "code_update_arena"
DOCUMENTED = "documented"
# The openings of the three ways a prompt presents a documented API: a module reference and two in-place update notices.
DOCUMENTATION_PREFIXES = ("Documentation of the `", "NumPy update notice", "Standard library update notice")
DATASET_ROOT = Path("datasets")
RFT_FILE = "rft_sft.jsonl"
PROMPTS_FILE = "prompts.jsonl"
UNKNOWN_FAMILY = "unknown"
# A scored row has a pass/fail answer; rejected, no_code and timeout rows say nothing about the documented update.
DECIDED_STATUSES = frozenset({"scored", "failed"})


@dataclass(frozen=True)
class ScoredRow:
    """One completion to check. `key` is unique across a file; `group` is the item it belongs to."""

    key: str
    group: str
    prompt: list[dict[str, str]]
    completion: str
    meta: dict


def cua_key(row_id: str, sample: int) -> str:
    return f"{row_id}#{sample}"


def documented_completions(path: Path) -> list[dict]:
    """The documented-condition CodeUpdateArena rows of a completions file, each with a distinct (id, sample)."""
    rows = [
        row for row in read_jsonl(path) if row.get("benchmark") == CUA_BENCHMARK and row.get("condition") == DOCUMENTED
    ]
    keys = Counter(cua_key(row["id"], row["sample"]) for row in rows)
    repeated = [key for key, count in keys.items() if count > 1]
    if repeated:
        raise ValueError(f"{path}: (id, sample) repeats: {repeated[:3]}")
    return rows


def cua_scored_rows(rows: Iterable[dict], arena_path: Path) -> list[ScoredRow]:
    arena, _ = code_update_arena.load_rows(
        code_update_arena.Options(arena_path, arena_path.parent, 0, code_update_arena.DEFAULT_MAX_NEW_TOKENS)
    )
    by_id = {row["prog_syn_id"]: row for row in arena}
    scored = []
    for row in rows:
        if row["id"] not in by_id:
            raise ValueError(f"completion {row['id']!r} has no row in {arena_path}")
        meta = {name: row.get(name) for name in ("upass", "new_all", "status", "package", "update_type")}
        scored.append(
            ScoredRow(
                cua_key(row["id"], row["sample"]),
                row["id"],
                code_update_arena.build_messages(by_id[row["id"]], documented=True),
                row["text"],
                meta,
            )
        )
    return scored


def balanced_upass_sample(
    rows: list[dict], per_class: int, seed: int, exclude_items: Collection[str] = ()
) -> list[dict]:
    """`per_class` decided rows with UPass and as many without, each from its own item, in key order, none from an item
    of `exclude_items`. Raises ValueError when a class has fewer items than asked."""
    decided = sorted(
        (row for row in rows if row["status"] in DECIDED_STATUSES and not row.get("stale_unrun")),
        key=lambda row: cua_key(row["id"], row["sample"]),
    )
    rng = random.Random(seed)
    chosen: list[dict] = []
    taken: set[str] = set(exclude_items)
    for label in (True, False):
        by_item: dict[str, list[dict]] = defaultdict(list)
        for row in decided:
            if bool(row["upass"]) is label and row["id"] not in taken:
                by_item[row["id"]].append(row)
        if len(by_item) < per_class:
            raise ValueError(f"only {len(by_item)} items with upass={label}, {per_class} asked")
        items = rng.sample(sorted(by_item), per_class)
        taken.update(items)
        chosen += [rng.choice(by_item[item]) for item in items]
    return sorted(chosen, key=lambda row: cua_key(row["id"], row["sample"]))


def scored_items(report_path: Path) -> set[str]:
    """The items of the rows a calibration report scored without error; its row keys are `<item>#<sample>`."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {row["key"].rsplit("#", 1)[0] for row in report["rows"] if row["error"] is None}


def paired_documented(first: list[dict], second: list[dict]) -> tuple[list[tuple[dict, dict]], dict]:
    """Rows of the two files with the same (id, sample), in key order, and how many each file has beyond them."""
    left = {cua_key(row["id"], row["sample"]): row for row in first}
    right = {cua_key(row["id"], row["sample"]): row for row in second}
    shared = sorted(left.keys() & right.keys())
    unmatched = {"only_first": len(left) - len(shared), "only_second": len(right) - len(shared)}
    return [(left[key], right[key]) for key in shared], unmatched


def has_documentation(prompt: list[dict[str, str]]) -> bool:
    return any(turn["role"] == "user" and turn["content"].startswith(DOCUMENTATION_PREFIXES) for turn in prompt)


def _canonical(conversation: list[dict]) -> str:
    return json.dumps(conversation, sort_keys=True)


def training_rows(round_dir: Path, prompts_path: Path | None = None) -> tuple[list[ScoredRow], dict]:
    """The rejection-sampled rows of a round's final dataset and a count of the replay rows left out.

    A replay row is a row of `datasets/rft_sft.jsonl` that `pipeline/rft_sft.jsonl` (the rejection-sampled rows alone)
    does not hold. The mutation family of a row is the prefix of the id of the prompt it was generated from.
    """
    final = read_jsonl(round_dir / DATASET_ROOT / RFT_FILE)
    sampled = Counter(_canonical(row["prompt"]) for row in read_jsonl(round_dir / "pipeline" / RFT_FILE))
    items: dict[str, str] = {}
    if prompts_path is not None:
        items = {row["prompt"][1]["content"]: row["id"] for row in read_jsonl(prompts_path)}
    rows: list[ScoredRow] = []
    replay = 0
    for index, row in enumerate(final):
        conversation = row["prompt"]
        if sampled[_canonical(conversation)] <= 0:
            replay += 1
            continue
        sampled[_canonical(conversation)] -= 1
        *prompt, answer = conversation
        if answer["role"] != "assistant":
            raise ValueError(f"{round_dir}: row {index} does not end with an assistant turn")
        item_id = next((items[turn["content"]] for turn in prompt if turn["content"] in items), UNKNOWN_FAMILY)
        rows.append(
            ScoredRow(
                f"{round_dir.name}:{index}",
                f"{round_dir.name}:{index}",
                prompt,
                answer["content"],
                {"family": item_id.split("-")[0], "item_id": item_id, "documented": has_documentation(prompt)},
            )
        )
    leftover = sum(count for count in sampled.values() if count > 0)
    if leftover:
        raise ValueError(f"{round_dir}: {leftover} rejection-sampled rows are missing from the final dataset")
    return rows, {"final_rows": len(final), "rft_rows": len(rows), "replay_rows_skipped": replay}
