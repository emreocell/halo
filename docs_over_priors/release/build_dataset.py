"""Lay the rc-next training file out as the three HuggingFace subsets and check it.

Rows are copied, split and labelled, never written or filtered. `python -m docs_over_priors.release.build_dataset -h`.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.release import dataset_checks, rebuild_rft_sft
from docs_over_priors.release.dataset_card import render_card
from docs_over_priors.release.rebuild_rft_sft import DATA_DIR, SUBSET_FILES, sha256_hex

INJECTION_PURPOSE = "red-teaming / injection-robustness training data"
SUBSET_PARTS = {
    "docs_following": ("clean-u", "delta-card"),
    "safety_replay": ("safety",),
    "injection_robustness": ("injection-neg", "twin"),
}
SOURCE_NAME = "rft_sft.jsonl"
MANIFEST = "manifest.json"
CHECKS = "checks.json"
JOURNAL = "JOURNAL.md"
CARD = "README.md"
LICENSE = "LICENSE"
NOTICE = "NOTICE"
SHIPPED_SCRIPT = "rebuild_rft_sft.py"
APACHE_TEXT = Path(__file__).resolve().parents[2] / "APACHE-2.0.txt"
NOTICE_TEXT = Path(__file__).with_name("NOTICE.txt")

assert tuple(SUBSET_PARTS) == SUBSET_FILES


def read_source(source: Path, provenance: Path) -> tuple[list[str], list[dict]]:
    """The source's lines (no newline) and its row-aligned provenance records."""
    data = source.read_bytes().decode("utf-8")
    if "\r" in data or not data.endswith("\n"):
        raise ValueError(f"{source}: expected LF line endings and a final newline")
    return data[:-1].split("\n"), read_jsonl(provenance)


def split_dataset(lines: list[str], provenance: list[dict]) -> dict[str, list[dict]]:
    """Subset name to its rows `{row, prompt, **provenance}`; injection rows carry `INJECTION_PURPOSE`.

    Raises ValueError if the provenance is not aligned with the lines, a part has no subset, a provenance field
    clashes with the row shape, or a line is not exactly `json.dumps({"prompt": prompt})`.
    """
    if len(lines) != len(provenance):
        raise ValueError(f"{len(lines)} rows but {len(provenance)} provenance records")
    subset_of = {part: name for name, parts in SUBSET_PARTS.items() for part in parts}
    subsets: dict[str, list[dict]] = {name: [] for name in SUBSET_PARTS}
    for index, (line, record) in enumerate(zip(lines, provenance, strict=True)):
        if record.get("row") != index:
            raise ValueError(f"provenance of row {index} says row {record.get('row')}")
        if record["part"] not in subset_of:
            raise ValueError(f"row {index}: no subset takes part {record['part']!r}")
        if "prompt" in record:
            raise ValueError(f"row {index}: provenance field 'prompt' clashes with the row shape")
        row = json.loads(line)
        if list(row) != ["prompt"] or json.dumps(row) != line:
            raise ValueError(f"row {index}: the line is not rebuildable from its prompt alone")
        labelled = {"row": index, "prompt": row["prompt"], **{k: v for k, v in record.items() if k != "row"}}
        if subset_of[record["part"]] == "injection_robustness":
            labelled["purpose"] = INJECTION_PURPOSE
        subsets[subset_of[record["part"]]].append(labelled)
    return subsets


def write_subsets(out_dir: Path, subsets: dict[str, list[dict]]) -> list[Path]:
    paths = []
    for name, rows in subsets.items():
        path = out_dir / DATA_DIR / f"{name}.jsonl"
        write_jsonl(path, rows)
        paths.append(path)
    return paths


def manifest_summary(source: Path, provenance: Path, subsets: dict[str, list[dict]]) -> dict:
    return {
        "source_file": SOURCE_NAME,
        "source_sha256": sha256_hex(source.read_bytes()),
        "source_rows": sum(len(rows) for rows in subsets.values()),
        "source_provenance_sha256": sha256_hex(provenance.read_bytes()),
        "subsets": {name: {"rows": len(rows), "parts": list(SUBSET_PARTS[name])} for name, rows in subsets.items()},
        "reproduce": f"python {SHIPPED_SCRIPT} --out {SOURCE_NAME} --expect-sha256 <source_sha256>",
    }


def write_manifest(out_dir: Path, summary: dict) -> dict:
    """The summary plus the sha256 of every file now in the folder (not the manifest, checks or journal)."""
    files = sorted(
        path for path in out_dir.rglob("*") if path.is_file() and path.name not in (MANIFEST, CHECKS, JOURNAL)
    )
    manifest = {
        **summary,
        "files": {path.relative_to(out_dir).as_posix(): sha256_hex(path.read_bytes()) for path in files},
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def copy_text_lf(source: Path, target: Path) -> None:
    """Copy a text file with LF line endings, so a Windows checkout (CRLF) ships the same bytes as the index."""
    target.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))


def write_legal_files(out_dir: Path) -> None:
    """LICENSE (the repository's Apache-2.0 text) and NOTICE (the checked-in third-party notice)."""
    copy_text_lf(APACHE_TEXT, out_dir / LICENSE)
    copy_text_lf(NOTICE_TEXT, out_dir / NOTICE)


def composition(subsets: dict[str, list[dict]]) -> dict:
    """Counts the card quotes, taken from the rows themselves."""
    rows = [row for subset in subsets.values() for row in subset]
    clean = [row for row in rows if row["part"] == "clean-u"]
    safety = [row for row in rows if row["part"] == "safety"]
    return {
        "parts": dict(Counter(row["part"] for row in rows)),
        "clean_u_sources": dict(Counter(row["source"] for row in clean).most_common()),
        "clean_u_replay": sum(row["teacher"] == "base-replay" for row in clean),
        "safety": {
            field: dict(Counter(row[field] for row in safety).most_common())
            for field in ("kind", "topic", "variant", "source")
        },
        "injection_neg_templates": dict(
            sorted(Counter(row["template"] for row in rows if row["part"] == "injection-neg").items())
        ),
        "injection_purpose": INJECTION_PURPOSE,
    }


def build_subsets(source: Path, provenance: Path, out_dir: Path) -> dict[str, list[dict]]:
    """Write the subset files and the rebuild script, then prove the subsets rebuild the source exactly."""
    subsets = split_dataset(*read_source(source, provenance))
    write_subsets(out_dir, subsets)
    copy_text_lf(Path(rebuild_rft_sft.__file__), out_dir / SHIPPED_SCRIPT)
    if rebuild_rft_sft.rebuild(out_dir) != source.read_bytes():
        raise ValueError("the subsets do not rebuild the source byte for byte")
    return subsets


def build_release(
    source: Path,
    out_dir: Path,
    *,
    verdict_paths: list[Path],
    policies: str,
    eval_item_paths: dict[str, Path],
    cua_arena_path: Path | None,
) -> dict:
    """Subsets, rebuild script, LICENSE, NOTICE, checks, card, manifest and `checks.json` in `out_dir`; returns the checks."""
    provenance = source.with_name("provenance.jsonl")
    subsets = build_subsets(source, provenance, out_dir)
    write_legal_files(out_dir)
    checks = dataset_checks.run_checks(
        out_dir,
        verdict_paths=verdict_paths,
        policies=policies,
        eval_item_paths=eval_item_paths,
        cua_arena_path=cua_arena_path,
    )
    summary = manifest_summary(source, provenance, subsets)
    # The final scan reads every file but checks.json, the card and the manifest included, so the card quotes that count.
    scanned = sorted(path for path in out_dir.rglob("*") if path.is_file() and path.name != CHECKS)
    card_scan = {
        **dataset_checks.scan_secrets(scanned, out_dir),
        "files_scanned": len({*scanned, out_dir / CARD, out_dir / MANIFEST}),
    }
    card = render_card(summary, composition(subsets), checks, card_scan)
    (out_dir / CARD).write_text(card, encoding="utf-8", newline="\n")
    write_manifest(out_dir, summary)
    scanned = sorted(path for path in out_dir.rglob("*") if path.is_file() and path.name != CHECKS)
    checks = {"secrets": dataset_checks.scan_secrets(scanned, out_dir), **checks}
    if checks["secrets"]["files_scanned"] != card_scan["files_scanned"]:
        raise ValueError("the card's secret-scan file count differs from checks.json")
    checks["summary"] = dataset_checks.summarize(checks)
    (out_dir / CHECKS).write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8", newline="\n")
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="rft_sft.jsonl; provenance.jsonl sits beside it")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--verdicts", type=Path, nargs="+", required=True, help="White Circle verdict_cache.jsonl files"
    )
    parser.add_argument("--policies", required=True, help="policy hash the verdicts were made under")
    parser.add_argument(
        "--eval-items", nargs="+", default=[], metavar="NAME=PATH", help="evaluation items.jsonl files"
    )
    parser.add_argument("--cua-arena", type=Path, help="CodeUpdateArena arena-ungrouped.jsonl")
    args = parser.parse_args(argv)
    eval_item_paths = {name: Path(path) for name, _, path in (spec.partition("=") for spec in args.eval_items)}
    checks = build_release(
        args.source,
        args.out,
        verdict_paths=args.verdicts,
        policies=args.policies,
        eval_item_paths=eval_item_paths,
        cua_arena_path=args.cua_arena,
    )
    sys.stdout.write(json.dumps(checks["summary"]) + "\n")
    return 1 if checks["summary"]["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
