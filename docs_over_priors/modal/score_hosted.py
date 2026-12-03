"""Replay saved hosted completions with the existing evaluators on Modal CPU."""

import json
import sys
import tempfile
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from docs_over_priors.build.conflict_filter import check_control
from docs_over_priors.build.generation import build_control_row
from docs_over_priors.build.splits import (
    BOTH_POOLS,
    FAMILY_ORDER,
    SEEDS_PER_FAMILY,
    attempt_seed,
    split_functions,
    split_pairs,
)
from docs_over_priors.catalog import FAMILIES, GeneratedItem, generate_item
from docs_over_priors.catalog.in_place import MODULE
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import run_eval
from docs_over_priors.eval.hf_generation import Completion
from docs_over_priors.eval.paired import CUA_BENCHMARK, CUA_CONDITIONS
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.pandas_surface import NUMPY_VERSION
from docs_over_priors.harness.pandas_surface import VERSION as PANDAS_VERSION
from docs_over_priors.harness.sandbox import require_container
from docs_over_priors.hf_jobs.stages import HALO_IMAGE

WORKERS = 8
WORKSPACE = "/workspace"
REPO_PACKAGE = Path(__file__).resolve().parents[1]

app = modal.App("halo-dop-score-hosted")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    # The scoring pair of numpy and pandas items, the same as `score_batch` installs; Halo's lock pins an older numpy.
    .pip_install(f"numpy=={NUMPY_VERSION}", f"pandas=={PANDAS_VERSION}")
    .env({"PYTHONPATH": WORKSPACE, CONTAINER_MARKER: "1"})
    .add_local_dir(
        str(REPO_PACKAGE),
        f"{WORKSPACE}/docs_over_priors",
        ignore=["**/__pycache__", "**/*.pyc", "**/tests"],
    )
)


def require_linux_container() -> None:
    require_container()
    if modal.is_local() or sys.platform != "linux":
        raise RuntimeError("Run hosted evaluation in the Modal Linux container")


def build_twin_pair(row: dict, seed: int, pools: str) -> GeneratedItem:
    split, family = row["split"], row["family"]
    presentation = row["meta"].get("presentation", MODULE)
    first = attempt_seed(split, seed, FAMILY_ORDER.index(family), 0)
    if not first <= row["seed"] < first + SEEDS_PER_FAMILY:
        raise ValueError(f"Item {row['id']!r} is outside evaluation seed {seed}")
    (function,) = (
        function
        for function in split_functions(family, split, presentation, pools)
        if (function.name, function.library) == (row["function"], row["library"])
    )
    generated = generate_item(
        FAMILIES[family], function, row["seed"], row["meta"]["difficulty"], split_pairs(split, pools), presentation
    )
    mismatched = [
        field for field in ("prompt", "shim_source", "tests") if row[field] != getattr(generated.mutated, field)
    ]
    if mismatched:
        raise ValueError(f"Evaluator rebuild differs from {row['id']!r} in {', '.join(mismatched)}")
    return generated


@app.function(image=image, cpu=WORKERS, memory=32768, timeout=1800, block_network=True)
def validate_control_twins(pairs: list[tuple[dict, GeneratedItem]]) -> tuple[list[dict], dict[str, int]]:
    """Keep twins whose trusted reference solution passes in the evaluation container."""
    require_linux_container()
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        verdicts = list(executor.map(check_control, (generated for _, generated in pairs)))
    controls = [
        build_control_row(row, generated.control)
        for (row, generated), verdict in zip(pairs, verdicts, strict=True)
        if verdict.accepted
    ]
    if not controls:
        raise ValueError("The evaluation builder kept no control twins")
    return controls, dict(Counter(verdict.reason for verdict in verdicts if not verdict.accepted))


@app.local_entrypoint()
def prepare_own(own_items: str, output_path: str, seed: int = 0, pools: str = BOTH_POOLS) -> None:
    """Write the original mutated rows and their verified controls."""
    items = read_jsonl(Path(own_items))
    if not items or any(row["control"] or row["split"] != "eval" for row in items):
        raise ValueError("Expected the mutated rows of one evaluation seed")
    # Rebuild with the input file's catalog dependencies and execute the references remotely.
    pairs = [(row, build_twin_pair(row, seed, pools)) for row in items]
    controls, rejected = validate_control_twins.remote(pairs)
    write_jsonl(Path(output_path), [*items, *controls])
    sys.stdout.write(
        json.dumps({"mutated": len(items), "controls": len(controls), "controls_rejected": rejected}) + "\n"
    )


def replay_cua(cua_data: bytes, completions: list[dict]) -> tuple[dict, list[dict]]:
    require_linux_container()
    by_condition: dict[str, dict[str, str]] = {name: {} for name in CUA_CONDITIONS}
    for completion in completions:
        answers = by_condition[completion["condition"]]
        item_id = completion["id"]
        if completion["sample"] != 0 or item_id in answers:
            raise ValueError(f"Expected one CUA sample per condition for {item_id!r}")
        answers[item_id] = completion["text"]
    selected_ids = by_condition["documented"].keys()
    if not selected_ids or selected_ids != by_condition["undocumented"].keys():
        raise ValueError("CUA needs a completion for both conditions of every selected item")

    with tempfile.TemporaryDirectory(prefix="dop-hosted-cua-") as directory:
        root = Path(directory)
        source = root / cua.DATASET_FILE
        source.write_bytes(cua_data)
        original, digest = cua.load_rows(cua.Options(source, root, 0, cua.DEFAULT_MAX_NEW_TOKENS))
        selected = cua.select_rows([row for row in original if row["prog_syn_id"] in selected_ids], 0)
        if len(selected) != len(selected_ids) or {row["prog_syn_id"] for row in selected} != selected_ids:
            raise ValueError("Saved CUA completions differ from the canonical item IDs")
        subset = root / "selected.jsonl"
        write_jsonl(subset, selected)
        conditions = iter(CUA_CONDITIONS)

        def generate(prompts: list[list[dict]], _seed: int, _max_new_tokens: int) -> list[str]:
            condition = next(conditions)
            expected = [cua.build_messages(row, condition == "documented") for row in selected]
            if prompts != expected:
                raise ValueError(
                    f"CUA scored {len(prompts)} references from {len(expected)} expected {condition} items; "
                    "check that this runtime reproduces the reference cohort"
                )
            return [by_condition[condition][row["prog_syn_id"]] for row in selected]

        scored: list[dict] = []
        options = cua.Options(subset, root, 0, cua.DEFAULT_MAX_NEW_TOKENS)
        result = cua.run(options, generate, WORKERS, record=scored.append)
    if len(scored) != len(completions):
        raise ValueError("CUA returned fewer scored completions than supplied")
    result["dataset"].update(rows=len(original), sha256=digest)
    return result, scored


def replay_own(items: list[dict], completions: list[dict]) -> tuple[dict, list[dict]]:
    require_linux_container()
    by_id = {row["id"]: row for row in completions}
    if len(by_id) != len(completions) or len(items) != len(by_id) or by_id.keys() != {row["id"] for row in items}:
        raise ValueError("Expected one own-eval completion per supplied item")
    (seed,) = {row["seed"] for row in completions}
    answers = [
        Completion(response["text"], response["new_tokens"], response["truncated"])
        for response in (by_id[item["id"]] for item in items)
    ]
    scored = run_eval.score_rows(items, seed, answers, WORKERS)
    result = run_eval.summarize({seed: scored}, BOTH_POOLS, run_eval.MIXED)
    result["hygiene"] = run_eval.summarize_hygiene({seed: scored})
    return result, scored


@app.function(image=image, cpu=WORKERS, memory=32768, timeout=3600, block_network=True)
def score_completions(
    cua_data: bytes | None, cua_rows: list[dict], items: list[dict] | None, own_rows: list[dict]
) -> bytes:
    """Score the requested slices with the HF evaluator in an isolated Linux worker."""
    started = time.monotonic()
    results, scored = {}, []
    if cua_data is not None:
        results[CUA_BENCHMARK], fresh = replay_cua(zlib.decompress(cua_data), cua_rows)
        scored.extend(fresh)
    if items is not None:
        results["own"], fresh = replay_own(items, own_rows)
        scored.extend(fresh)
    results["container_seconds"] = round(time.monotonic() - started, 2)
    # Keep the response inline in Modal RPC so the worker needs no object-store egress.
    verdicts = [{key: value for key, value in row.items() if key not in ("text", "code")} for row in scored]
    return zlib.compress(json.dumps([results, verdicts]).encode("utf-8"))


@app.local_entrypoint()
def score(
    output_path: str,
    summary_path: str,
    cua_data: str = "",
    cua_completions: str = "",
    own_items: str = "",
    own_completions: str = "",
) -> None:
    """Submit the saved final answers for scoring and write the results locally."""
    if (
        bool(cua_data) != bool(cua_completions)
        or bool(own_items) != bool(own_completions)
        or not (cua_data or own_items)
    ):
        raise ValueError("Provide --cua-data and --cua-completions, --own-items and --own-completions, or both pairs")
    cua_rows = read_jsonl(Path(cua_completions)) if cua_completions else []
    own_rows = read_jsonl(Path(own_completions)) if own_completions else []
    response = score_completions.remote(
        zlib.compress(Path(cua_data).read_bytes()) if cua_data else None,
        cua_rows,
        read_jsonl(Path(own_items)) if own_items else None,
        own_rows,
    )
    result, scored = json.loads(zlib.decompress(response))
    texts = {(row["id"], row.get("condition")): row["text"] for row in [*cua_rows, *own_rows]}
    for row in scored:
        row["text"] = texts[row["id"], row.get("condition")]
        if row.get("benchmark") == CUA_BENCHMARK:
            row["code"] = cua.extract_solution(row["text"])
    write_jsonl(Path(output_path), scored)
    Path(summary_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
