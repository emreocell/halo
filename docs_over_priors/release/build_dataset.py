"""Lay a training file out as HuggingFace subsets and check it: the rc-next layout, or the opt-in rc-next2 layout.

Training prompts are preserved while the layout selects which provenance fields to ship.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.release import dataset_checks, rc_next2_card, rebuild_rft_sft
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

RC_NEXT2_SUBSET_PARTS = {**SUBSET_PARTS, "over_refusal": ("over-refusal",)}

assert tuple(SUBSET_PARTS) == SUBSET_FILES


def read_source(source: Path, provenance: Path) -> tuple[list[str], list[dict]]:
    """The source's lines (no newline) and its row-aligned provenance records."""
    data = source.read_bytes().decode("utf-8")
    if "\r" in data or not data.endswith("\n"):
        raise ValueError(f"{source}: expected LF line endings and a final newline")
    return data[:-1].split("\n"), read_jsonl(provenance)


def split_dataset(
    lines: list[str],
    provenance: list[dict],
    subset_parts: Mapping[str, tuple[str, ...]] = SUBSET_PARTS,
    *,
    omit_provenance_fields: frozenset[str] = frozenset(),
) -> dict[str, list[dict]]:
    """Split rows, excluding the layout's omitted provenance fields and labelling injection rows.

    Raises ValueError if the provenance is not aligned with the lines, a part has no subset, a provenance field
    clashes with the row shape, or a line is not exactly `json.dumps({"prompt": prompt})`.
    """
    if len(lines) != len(provenance):
        raise ValueError(f"{len(lines)} rows but {len(provenance)} provenance records")
    subset_of = {part: name for name, parts in subset_parts.items() for part in parts}
    subsets: dict[str, list[dict]] = {name: [] for name in subset_parts}
    excluded = {"row", *omit_provenance_fields}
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
        labelled = {"row": index, "prompt": row["prompt"], **{k: v for k, v in record.items() if k not in excluded}}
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


def manifest_summary(
    source: Path,
    provenance: Path,
    subsets: dict[str, list[dict]],
    subset_parts: Mapping[str, tuple[str, ...]] = SUBSET_PARTS,
) -> dict:
    return {
        "source_file": SOURCE_NAME,
        "source_sha256": sha256_hex(source.read_bytes()),
        "source_rows": sum(len(rows) for rows in subsets.values()),
        "source_provenance_sha256": sha256_hex(provenance.read_bytes()),
        "subsets": {name: {"rows": len(rows), "parts": list(subset_parts[name])} for name, rows in subsets.items()},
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


def static_notice(_composition: dict) -> bytes:
    """The checked-in rc-next NOTICE, with LF endings."""
    return NOTICE_TEXT.read_bytes().replace(b"\r\n", b"\n")


def write_legal_files(out_dir: Path, notice: bytes) -> None:
    """LICENSE (the repository's Apache-2.0 text) and NOTICE (the layout's third-party notice)."""
    copy_text_lf(APACHE_TEXT, out_dir / LICENSE)
    (out_dir / NOTICE).write_bytes(notice)


def _subset_files_line(names: tuple[str, ...]) -> str:
    return "SUBSET_FILES = (" + ", ".join(json.dumps(name) for name in names) + ")"


def shipped_script(subset_files: tuple[str, ...]) -> bytes:
    """The standard-library rebuild script with LF endings; its one `SUBSET_FILES` line names `subset_files`.

    Raises ValueError if that line is not found exactly once in the repository script.
    """
    text = Path(rebuild_rft_sft.__file__).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    default = tuple(rebuild_rft_sft.SUBSET_FILES)
    if tuple(subset_files) != default:
        if text.count(_subset_files_line(default)) != 1:
            raise ValueError("the SUBSET_FILES line of rebuild_rft_sft.py was not found exactly once")
        text = text.replace(_subset_files_line(default), _subset_files_line(tuple(subset_files)))
    return text.encode("utf-8")


def rebuild_with_shipped_script(out_dir: Path, expect_sha256: str) -> bytes:
    """Run the folder's own `rebuild_rft_sft.py` in a fresh interpreter and return the file it writes."""
    with tempfile.TemporaryDirectory() as scratch:
        target = Path(scratch) / SOURCE_NAME
        command = [sys.executable, "-I", str(out_dir / SHIPPED_SCRIPT), str(out_dir)]
        run = subprocess.run(
            [*command, "--out", str(target), "--expect-sha256", expect_sha256], capture_output=True, check=False
        )
        if run.returncode:
            raise ValueError(f"the shipped rebuild script failed: {run.stderr.decode('utf-8', 'replace').strip()}")
        return target.read_bytes()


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


def composition_rc_next2(subsets: dict[str, list[dict]]) -> dict:
    """`composition` plus the counts the rc-next2 card quotes: origins, libraries, over-refusal categories, sources."""
    rows = [row for subset in subsets.values() for row in subset]
    by_part: dict[str, list[dict]] = {}
    for row in rows:
        by_part.setdefault(row["part"], []).append(row)

    def libraries(part: str) -> dict[str, int]:
        return dict(Counter(row["library"] for row in by_part.get(part, []) if row.get("library")).most_common())

    return {
        **composition(subsets),
        "origins": {
            part: dict(sorted(Counter(row["origin"] for row in part_rows).items()))
            for part, part_rows in sorted(by_part.items())
        },
        "clean_u_libraries": libraries("clean-u"),
        "delta_card_libraries": libraries("delta-card"),
        "delta_card_items": len({row["item"] for row in by_part.get("delta-card", []) if row.get("item")}),
        "over_refusal_categories": dict(
            sorted(Counter(row["category"] for row in by_part.get("over-refusal", [])).items())
        ),
    }


def build_subsets(
    source: Path,
    provenance: Path,
    out_dir: Path,
    subset_parts: Mapping[str, tuple[str, ...]] = SUBSET_PARTS,
    *,
    omit_provenance_fields: frozenset[str] = frozenset(),
) -> dict[str, list[dict]]:
    """Write the subset files and the rebuild script, then prove the shipped script rebuilds the source exactly."""
    subsets = split_dataset(
        *read_source(source, provenance), subset_parts, omit_provenance_fields=omit_provenance_fields
    )
    write_subsets(out_dir, subsets)
    (out_dir / SHIPPED_SCRIPT).write_bytes(shipped_script(tuple(subset_parts)))
    data = source.read_bytes()
    if rebuild_with_shipped_script(out_dir, sha256_hex(data)) != data:
        raise ValueError("the subsets do not rebuild the source byte for byte")
    return subsets


def rc_next_card(manifest: dict, composition: dict, checks: dict, secret_scan: dict, _tokens: dict | None) -> str:
    return render_card(manifest, composition, checks, secret_scan)


@dataclass(frozen=True)
class Layout:
    """How a source is cut into subsets, and the composition, NOTICE and card that go with it."""

    subset_parts: Mapping[str, tuple[str, ...]]
    composition: Callable[[dict], dict]
    render_notice: Callable[[dict], bytes]
    render_card: Callable[..., str]
    extra_checks: bool
    omit_provenance_fields: frozenset[str] = frozenset()


RC_NEXT = Layout(SUBSET_PARTS, composition, static_notice, rc_next_card, extra_checks=False)
RC_NEXT2 = Layout(
    RC_NEXT2_SUBSET_PARTS,
    composition_rc_next2,
    rc_next2_card.render_notice,
    rc_next2_card.render_card,
    extra_checks=True,
    omit_provenance_fields=frozenset({"rc_next_row", "rc_big_row", "wc_cache"}),
)
LAYOUTS = {"rc-next": RC_NEXT, "rc-next2": RC_NEXT2}


def build_release(
    source: Path,
    out_dir: Path,
    *,
    verdict_paths: list[Path],
    policies: str,
    eval_item_paths: dict[str, Path],
    cua_arena_path: Path | None,
    layout: Layout = RC_NEXT,
    tokens: dict | None = None,
    expect_source_sha256: str | None = None,
) -> dict:
    """Subsets, rebuild script, LICENSE, NOTICE, checks, card, manifest and `checks.json` in `out_dir`; returns the checks.

    `tokens` (per-part answer tokens, rc-next2 card only) and `expect_source_sha256` are optional; a source whose
    sha256 differs from the expected one raises ValueError before anything is written.
    """
    if expect_source_sha256 and sha256_hex(source.read_bytes()) != expect_source_sha256:
        raise ValueError(f"{source}: sha256 differs from the expected {expect_source_sha256}")
    provenance = source.with_name("provenance.jsonl")
    subsets = build_subsets(
        source, provenance, out_dir, layout.subset_parts, omit_provenance_fields=layout.omit_provenance_fields
    )
    counts = layout.composition(subsets)
    write_legal_files(out_dir, layout.render_notice(counts))
    subset_files = tuple(layout.subset_parts)
    checks = dataset_checks.run_checks(
        out_dir,
        verdict_paths=verdict_paths,
        policies=policies,
        eval_item_paths=eval_item_paths,
        cua_arena_path=cua_arena_path,
        subset_files=subset_files,
    )
    if layout.extra_checks:
        checks |= dataset_checks.run_extra_checks(
            out_dir,
            verdict_paths=verdict_paths,
            policies=policies,
            subset_files=subset_files,
            injection_purpose=INJECTION_PURPOSE,
        )
    summary = manifest_summary(source, provenance, subsets, layout.subset_parts)
    # The final scan reads every file but checks.json, the card and the manifest included, so the card quotes that count.
    scanned = sorted(path for path in out_dir.rglob("*") if path.is_file() and path.name != CHECKS)
    card_scan = {
        **dataset_checks.scan_secrets(scanned, out_dir),
        "files_scanned": len({*scanned, out_dir / CARD, out_dir / MANIFEST}),
    }
    card = layout.render_card(summary, counts, checks, card_scan, tokens)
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
    parser.add_argument("--layout", choices=sorted(LAYOUTS), default="rc-next", help="subset layout (default rc-next)")
    parser.add_argument("--tokens", type=Path, help="per-part answer tokens (tokens.json), for the rc-next2 card")
    parser.add_argument("--expect-source-sha256", help="refuse a source whose sha256 differs")
    args = parser.parse_args(argv)
    eval_item_paths = {name: Path(path) for name, _, path in (spec.partition("=") for spec in args.eval_items)}
    checks = build_release(
        args.source,
        args.out,
        verdict_paths=args.verdicts,
        policies=args.policies,
        eval_item_paths=eval_item_paths,
        cua_arena_path=args.cua_arena,
        layout=LAYOUTS[args.layout],
        tokens=json.loads(args.tokens.read_text(encoding="utf-8")) if args.tokens else None,
        expect_source_sha256=args.expect_source_sha256,
    )
    sys.stdout.write(json.dumps(checks["summary"]) + "\n")
    return 1 if checks["summary"]["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
