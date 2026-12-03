"""The frozen benchmark release: its manifest, integrity check and loader."""

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.build.splits import NUMPY, STDLIB
from docs_over_priors.catalog.in_place import MODULE
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.harness.expectations import suite_from_data

NAME = "docs-over-priors-bench"
MANIFEST_FILE = "manifest.json"
OWN_FILE = "own/items.jsonl"
NATURAL_V1 = "natural-v1"
DATA_ENV = "DOP_BENCH_DATA"
DEFAULT_DATA = Path(os.environ.get(DATA_ENV) or Path(__file__).parent / "data")
ACTIVE = "active"
# The prompt carries everything a scorer needs; reference and naive solutions stay out of the public rows.
WITHHELD_FIELDS = ("doc", "reference_solution", "naive_solution")
OWN_FIELDS = (
    "id",
    "eval_seed",
    "seed",
    "split",
    "family",
    "library",
    "function",
    "control",
    "pool",
    "presentation",
    "prompt",
    "shim_source",
    "tests",
    "meta",
)


class BenchmarkError(ValueError):
    """The release on disk is missing, altered or inconsistent with its manifest."""


@dataclass(frozen=True)
class Benchmark:
    root: Path
    manifest: dict
    own: list[dict]
    natural: dict[str, list[dict]]

    @property
    def seeds(self) -> list[int]:
        return self.manifest["protocol"]["seeds"]

    @property
    def sha256(self) -> str:
        return hashlib.sha256((self.root / MANIFEST_FILE).read_bytes()).hexdigest()


def natural_file(name: str) -> str:
    return f"natural/{name}.jsonl"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe_file(root: Path, name: str) -> dict:
    """Row count, size and digest of the JSONL file `name` under `root`."""
    path = root / name
    return {"rows": len(read_jsonl(path)), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def own_pool(row: dict) -> str:
    return NUMPY if NUMPY in row["tests"].get("imports", ()) else STDLIB


def public_own_row(row: dict, eval_seed: int) -> dict:
    """The released form of an own-eval row: the scorer's fields plus its seed, pool and presentation labels."""
    labelled = {
        **row,
        "eval_seed": eval_seed,
        "pool": own_pool(row),
        "presentation": row["meta"].get("presentation", MODULE),
    }
    return {name: labelled[name] for name in OWN_FIELDS}


def public_natural_row(row: dict) -> dict:
    return {name: value for name, value in row.items() if name not in WITHHELD_FIELDS}


def count_own(rows: list[dict]) -> dict:
    """Mutated and control counts overall and per seed, family, pool and presentation."""

    def by(field: str) -> dict:
        counts = Counter((str(row[field]), "control" if row["control"] else "mutated") for row in rows)
        return {
            key: {kind: counts[key, kind] for kind in ("mutated", "control")}
            for key in sorted({key for key, _ in counts})
        }

    return {
        "rows": len(rows),
        "mutated": sum(not row["control"] for row in rows),
        "control": sum(row["control"] for row in rows),
        "by_seed": by("eval_seed"),
        "by_family": by("family"),
        "by_pool": by("pool"),
        "by_presentation": by("presentation"),
    }


def count_natural(rows: list[dict]) -> dict:
    return {
        "rows": len(rows),
        "by_change": dict(sorted(Counter(row["meta"]["change"] for row in rows).items())),
        "by_source": dict(sorted(Counter(row["meta"]["source"] for row in rows).items())),
    }


def _check_own_rows(rows: list[dict]) -> None:
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise BenchmarkError("own-eval item ids repeat")
    mutated = {row["id"] for row in rows if not row["control"]}
    twins = {row["id"].removesuffix("-control") for row in rows if row["control"]}
    if twins != mutated:
        raise BenchmarkError("every mutated own-eval item needs exactly one control twin")
    for row in rows:
        _check_row(row)
        if set(row) != set(OWN_FIELDS):
            raise BenchmarkError(f"{row['id']}: fields differ from the release schema")


def _check_row(row: dict) -> None:
    messages = row["prompt"]
    if not messages or messages[0] != {"role": "system", "content": SYSTEM_MESSAGE}:
        raise BenchmarkError(f"{row['id']}: the prompt does not start with the fixed system message")
    try:
        suite_from_data(row["tests"])
    except (KeyError, TypeError, ValueError) as error:
        raise BenchmarkError(f"{row['id']}: hidden tests are not in the wire format ({error})") from None


def load(root: Path) -> Benchmark:
    """Load the release at `root`, refusing it unless every file matches the manifest."""
    manifest_path = root / MANIFEST_FILE
    if not manifest_path.is_file():
        raise BenchmarkError(
            f"no {MANIFEST_FILE} under {root}: pass the release directory with --data or set {DATA_ENV}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("name") != NAME:
        raise BenchmarkError(f"{manifest_path} is not a {NAME} manifest")
    slices = {entry["name"]: entry for entry in manifest["natural"]["slices"] if entry["status"] == ACTIVE}
    for name in (OWN_FILE, *(entry["file"] for entry in slices.values())):
        record = manifest["files"].get(name)
        if record is None or not (root / name).is_file():
            raise BenchmarkError(f"{name} is not part of the release")
        if sha256_file(root / name) != record["sha256"]:
            raise BenchmarkError(f"{name} does not match the sha256 in the manifest")
    own = read_jsonl(root / OWN_FILE)
    _check_own_rows(own)
    if count_own(own) != manifest["own"]["counts"]:
        raise BenchmarkError("own-eval counts differ from the manifest")
    natural = {}
    for name, entry in slices.items():
        natural[name] = read_jsonl(root / entry["file"])
        for row in natural[name]:
            _check_row(row)
        if count_natural(natural[name]) != entry["counts"]:
            raise BenchmarkError(f"{name}: counts differ from the manifest")
    return Benchmark(root, manifest, own, natural)
