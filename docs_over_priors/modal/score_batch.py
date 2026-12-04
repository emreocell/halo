"""Modal CPU scoring stage: judge sampled completions with the isolated evaluator inside a container.

Completions are untrusted code, so they run here and never on the workstation. Each chunk of items goes to
one container, which fans the completions out over its cores; every completion still gets its own contained
subprocess from `docs_over_priors.harness`.

Input rows: {"id", "shim_source", "tests", "completions": [str, ...]}. Output rows, one per completion:
{"id", "index", "passed", "status"}.

    python -m docs_over_priors.data_pipeline score-input --items items.jsonl --samples samples.jsonl --out in.jsonl
    modal run docs_over_priors/modal/score_batch.py --input-path in.jsonl --output-path scores.jsonl
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.data_pipeline.records import validate_scoring_record
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.pandas_surface import NUMPY_VERSION
from docs_over_priors.harness.pandas_surface import VERSION as PANDAS_VERSION

REPO_PACKAGE = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root"
CPU_CORES = 8
CHUNK_TIMEOUT = 1800

app = modal.App("halo-dop-score-batch")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"numpy=={NUMPY_VERSION}", f"pandas=={PANDAS_VERSION}")
    .env({CONTAINER_MARKER: "1"})
    .add_local_dir(
        str(REPO_PACKAGE),
        f"{REMOTE_ROOT}/docs_over_priors",
        ignore=["**/__pycache__", "**/*.pyc", "**/tests"],
    )
)

with image.imports():
    from docs_over_priors.harness.scoring import score_response


def score_completion(item_id: str, index: int, response: str, shim_source: str, tests: dict) -> dict:
    result = score_response(response, shim_source, tests)
    return {"id": item_id, "index": index, "passed": result.passed, "status": result.status}


@app.function(image=image, cpu=CPU_CORES, memory=4096, timeout=CHUNK_TIMEOUT, block_network=True)
def score_chunk(rows: list[dict]) -> dict:
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=CPU_CORES) as pool:
        futures = [
            pool.submit(score_completion, row["id"], index, response, row["shim_source"], row["tests"])
            for row in rows
            for index, response in enumerate(row["completions"])
        ]
        results = [future.result() for future in futures]
    return {"results": results, "seconds": round(time.monotonic() - started, 1)}


@app.local_entrypoint()
def main(input_path: str, output_path: str, chunk_items: int = 25, chunk_timeout: int = CHUNK_TIMEOUT) -> None:
    if chunk_timeout < 1:
        raise SystemExit("--chunk-timeout must be positive")
    source = Path(input_path)
    if not source.is_file():
        raise SystemExit("--input-path must point at the JSONL written by `data_pipeline score-input`")
    rows = read_jsonl(source, splitlines=True)
    for row in rows:
        validate_scoring_record(row, source)
    chunks = [rows[start : start + chunk_items] for start in range(0, len(rows), chunk_items)]
    started = time.monotonic()
    results: list[dict] = []
    container_seconds = 0.0
    scorer = score_chunk if chunk_timeout == CHUNK_TIMEOUT else score_chunk.with_options(timeout=chunk_timeout)
    for chunk_result in scorer.map(chunks):
        results.extend(chunk_result["results"])
        container_seconds += chunk_result["seconds"]
    wall_seconds = time.monotonic() - started
    results.sort(key=lambda entry: (entry["id"], entry["index"]))
    sink = Path(output_path)
    write_jsonl(sink, results)
    report = {
        "items": len(rows),
        "completions": len(results),
        "passed": sum(entry["passed"] for entry in results),
        "containers": len(chunks),
        "cpu_cores_per_container": CPU_CORES,
        "wall_seconds": round(wall_seconds, 1),
        "container_seconds_total": round(container_seconds, 1),
        "output": str(sink),
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
