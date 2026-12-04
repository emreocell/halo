"""rc-big-clean: rc-big minus the data-hygiene drop lists, optionally minus the hedged rows, optionally plus the safety replay.

Rows travel as their raw JSONL lines, so a kept row is byte-identical to its source. The safety mix is rc-safe's:
every replay row once, shuffled in with the base rows by `mix_replay` at rc-safe's seed.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path, PureWindowsPath

from docs_over_priors.modal.replay_datasets import mix_replay
from docs_over_priors.safetyreplay.dataset import file_sha256, row_key
from docs_over_priors.safetyreplay.prompts import SELECTION_SEED

ROWS_FILE = "rft_sft.jsonl"
PROVENANCE_FILE = "provenance.jsonl"
INFO_FILE = "candidate.json"
NOTE_FILE = "PROVENANCE_NOTE.md"
SNIPPET_FILE = "manifest_snippet.json"
CUA_FUNCTION = "cua_function"
DEGENERATE_ITEM = "degenerate_item"
VERSION_SNIFF_ITEM = "version_sniff_item"
HEDGED = "hedged"
REASONS = (CUA_FUNCTION, DEGENERATE_ITEM, VERSION_SNIFF_ITEM, HEDGED)
REAL_SOURCES = ("rc-pilot", "scale-stdlib", "mass")
SAFETY_SOURCE = "safety-replay"
VARIANTS = {
    "clean": (False, False),
    "clean-u": (True, False),
    "clean-safe": (False, True),
    "clean-u-safe": (True, True),
}
CANDIDATE_SEED, CONTROL_SEED = 42, 43


def read_lines(path: Path) -> list[str]:
    """The file's JSONL lines without their newline; refuses a blank line, CRLF or a missing final newline."""
    text = path.read_bytes().decode("utf-8")  # read_text would turn CRLF into LF and hide it
    if not text.endswith("\n") or "\r" in text:
        raise ValueError(f"{path}: expected LF-terminated JSON Lines")
    lines = text[:-1].split("\n")
    if any(not line.strip() for line in lines):
        raise ValueError(f"{path}: blank line")
    return lines


def drop_reasons(
    provenance: Sequence[dict],
    *,
    cua_rows: Iterable[int],
    degenerate_items: Iterable[str],
    sniff_items: Iterable[str],
    hedged_rows: Iterable[int] = (),
) -> dict[int, list[str]]:
    """Every row index to drop and its reasons, in `REASONS` order; item reasons match the provenance `item`."""
    by_row = {CUA_FUNCTION: set(cua_rows), HEDGED: set(hedged_rows)}
    by_item = {DEGENERATE_ITEM: set(degenerate_items), VERSION_SNIFF_ITEM: set(sniff_items)}
    for name, rows in by_row.items():
        if outside := sorted(n for n in rows if not 0 <= n < len(provenance)):
            raise ValueError(f"{name} names rows outside the file: {outside[:5]}")
    reasons: dict[int, list[str]] = {}
    for number, entry in enumerate(provenance):
        item = entry.get("item")
        found = [
            reason
            for reason in REASONS
            if number in by_row.get(reason, ()) or (item is not None and item in by_item.get(reason, ()))
        ]
        if found:
            reasons[number] = found
    return reasons


def keep_rows(
    lines: Sequence[str], provenance: Sequence[dict], dropped: Iterable[int]
) -> tuple[list[str], list[dict]]:
    """The rows not in `dropped`, in order; provenance keeps the source index as `rc_big_row`, `row` the new one."""
    if len(lines) != len(provenance):
        raise ValueError(f"{len(lines)} rows but {len(provenance)} provenance entries")
    gone = set(dropped)
    kept = [n for n in range(len(lines)) if n not in gone]
    return [lines[n] for n in kept], [{**provenance[n], "row": new, "rc_big_row": n} for new, n in enumerate(kept)]


def safety_provenance(entries: Sequence[dict]) -> list[dict]:
    """rc-big-shaped provenance for the safety replay rows; `safety_row` is the index in the replay file."""
    return [
        {
            "source": SAFETY_SOURCE,
            "library": None,
            "teacher": "base-model",
            "item": entry["id"],
            "comment": None,
            "safety": {key: entry[key] for key in ("source", "kind", "topic", "variant")},
            "safety_row": number,
        }
        for number, entry in enumerate(entries)
    ]


def mix_safety(
    lines: Sequence[str],
    provenance: Sequence[dict],
    safety_lines: Sequence[str],
    safety_entries: Sequence[dict],
    seed: int = SELECTION_SEED,
) -> tuple[list[str], list[dict]]:
    """rc-safe's mix: base and every replay row once, one seeded shuffle; refuses a replay row the base already holds."""
    if len(safety_lines) != len(safety_entries):
        raise ValueError(f"{len(safety_lines)} replay rows but {len(safety_entries)} provenance entries")
    held = {row_key(json.loads(line)) for line in lines}
    if any(row_key(json.loads(line)) in held for line in safety_lines):
        raise ValueError("a replay row is already one of the base rows")
    mixed = mix_replay(list(lines), list(safety_lines), None, seed)
    stamped = mix_replay(list(provenance), safety_provenance(safety_entries), None, seed)
    return mixed, [{**entry, "row": number} for number, entry in enumerate(stamped)]


def summarize(provenance: Sequence[dict]) -> dict:
    """Row counts by source and the shares the candidates are compared on."""
    total = len(provenance)
    by_source = Counter(entry["source"] for entry in provenance)
    real = [entry for entry in provenance if entry["source"] in REAL_SOURCES]
    teacher = by_source["b-teacher"]
    return {
        "rows": total,
        "by_source": dict(sorted(by_source.items())),
        "real_rows": len(real),
        "real_by_library": dict(sorted(Counter(entry["library"] for entry in real).items())),
        "real_items": len({entry["item"] for entry in real}),
        "teacher_rows_b": teacher,
        "replay_share": by_source["replay"] / total,
        "real_share": len(real) / total,
        "teacher_plus_real_share": (teacher + len(real)) / total,
        "safety_share": by_source[SAFETY_SOURCE] / total,
    }


def drop_summary(reasons: dict[int, list[str]], provenance: Sequence[dict]) -> dict:
    """Rows flagged per reason, rows flagged by that reason alone, and rows each pair of reasons shares."""
    flagged = {reason: {n for n, found in reasons.items() if reason in found} for reason in REASONS}
    return {
        "dropped_rows": len(reasons),
        "flagged": {reason: len(rows) for reason, rows in flagged.items()},
        "only_this_reason": {reason: sum(found == [reason] for found in reasons.values()) for reason in REASONS},
        "overlaps": {
            f"{a}+{b}": len(flagged[a] & flagged[b])
            for i, a in enumerate(REASONS)
            for b in REASONS[i + 1 :]
            if flagged[a] & flagged[b]
        },
        "by_source": {
            reason: dict(sorted(Counter(provenance[n]["source"] for n in rows).items()))
            for reason, rows in flagged.items()
        },
        "items_losing_rows": {
            reason: len({provenance[n]["item"] for n in rows if provenance[n]["item"] is not None})
            for reason, rows in flagged.items()
        },
    }


def render_note(name: str, info: dict) -> str:
    """The PROVENANCE_NOTE.md text for one candidate."""
    drops, stats = info["drops"], info["stats"]
    lines = [
        f"# {name}",
        "",
        f"rc-big's `rft_sft.jsonl` (sha256 {info['rc_big_sha256']}, {info['rc_big_rows']} rows) minus the rows below.",
    ]
    if info["safety"]:
        lines.append(
            f"Then the {info['safety']['rows']} safety replay rows (sha256 {info['safety']['sha256']}) were added the"
            f" way rc-safe added them to RC-strict: every row once, no share rule, shuffled with the base rows by"
            f" `mix_replay(seed {info['seed']})`. Every row is byte-identical to its line in rc-big or in the replay"
            " file; only the order changed."
        )
    else:
        lines.append("Kept rows are byte-identical to rc-big and keep rc-big's order (as rc-big-u did).")
    lines += [
        "",
        "## Dropped",
        "",
        "| reason | rows flagged | only this reason | items | by source |",
        "|---|---|---|---|---|",
    ]
    for reason in REASONS:
        if reason == HEDGED and not info["unhedged"]:
            continue
        by_source = ", ".join(f"{source} {count}" for source, count in drops["by_source"][reason].items())
        lines.append(
            f"| {reason} | {drops['flagged'][reason]} | {drops['only_this_reason'][reason]} |"
            f" {drops['items_losing_rows'][reason]} | {by_source} |"
        )
    overlaps = ", ".join(f"{pair} {count}" for pair, count in drops["overlaps"].items()) or "none"
    lines += [
        "",
        f"Rows dropped: {drops['dropped_rows']} (overlaps: {overlaps}).",
        "",
        "Sources of the lists: "
        + "; ".join(
            f"{reason}: {where}" for reason, where in info["lists"].items() if reason != HEDGED or info["unhedged"]
        )
        + ".",
        "",
        "## Result",
        "",
        f"- Rows: {stats['rows']}. By source: " + ", ".join(f"{s} {c}" for s, c in stats["by_source"].items()) + ".",
        f"- Real rows {stats['real_rows']} on {stats['real_items']} items; by library: "
        + ", ".join(f"{lib} {count}" for lib, count in stats["real_by_library"].items())
        + ".",
        f"- Shares: replay {stats['replay_share']:.2%}, real {stats['real_share']:.2%},"
        f" teacher + real {stats['teacher_plus_real_share']:.2%}, safety {stats['safety_share']:.2%}.",
        f"- sha256 {info['sha256']}.",
        f"- `{PROVENANCE_FILE}`: one entry per row; `row` is the index here, `rc_big_row` the index in rc-big"
        + (", `safety_row` the index in the replay file." if info["safety"] else "."),
        "",
    ]
    return "\n".join(lines)


def write_candidate(out_dir: Path, lines: Sequence[str], provenance: Sequence[dict], info: dict) -> dict:
    """Write the rows, their provenance, `candidate.json` and the note; returns `info` with stats and sha256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / ROWS_FILE
    with rows_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(line + "\n" for line in lines)
    with (out_dir / PROVENANCE_FILE).open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(entry, ensure_ascii=True) + "\n" for entry in provenance)
    info = {**info, "path": str(rows_path), "sha256": file_sha256(rows_path), "stats": summarize(provenance)}
    (out_dir / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (out_dir / NOTE_FILE).write_text(render_note(out_dir.name, info), encoding="utf-8")
    return info


def _description(info: dict) -> str:
    stats, drops = info["stats"], info["drops"]["flagged"]
    parts = [
        f"rc-big minus {drops[CUA_FUNCTION]} rows on CUA-evaluated functions, the {drops[DEGENERATE_ITEM]} rows of items a"
        f" trivial answer passes and the {drops[VERSION_SNIFF_ITEM]} rows of the np.asscalar item"
    ]
    if info["unhedged"]:
        parts.append(f"minus the {drops[HEDGED]} hedged real rows (as rc-big-u)")
    if info["safety"]:
        parts.append(f"plus the {info['safety']['rows']} safety replay rows of rc-safe, mixed as rc-safe (seed 9400)")
    return (
        ", ".join(parts)
        + f": {stats['rows']} rows, replay {stats['replay_share']:.1%}, real {stats['real_share']:.1%},"
        + f" safety {stats['safety_share']:.1%}; provenance in {PROVENANCE_FILE}."
    )


def manifest_entries(results: dict[str, dict], root: PureWindowsPath, prefix: str) -> list[dict]:
    """Queue-manifest entries: each file as a seed-42 candidate, then each as a seed-43 control."""
    entries = []
    for role, seed in (("candidate", CANDIDATE_SEED), ("control", CONTROL_SEED)):
        for variant, info in results.items():
            name = f"{prefix}-{variant}" + ("-s43" if role == "control" else "")
            entries.append(
                {
                    "name": name,
                    "label": name if role == "candidate" else f"{prefix}-{variant} seed 43",
                    "role": role,
                    "path": str(root / variant / ROWS_FILE),
                    "sha256": info["sha256"],
                    "rows": info["stats"]["rows"],
                    "teacher_share": info["stats"]["teacher_plus_real_share"],
                    "description": _description(info)
                    + (" Training-seed replication (seed 43)." if role == "control" else ""),
                    "seed": seed,
                }
            )
    return entries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rc-big", type=Path, required=True, help=f"folder with rc-big's {ROWS_FILE} and {PROVENANCE_FILE}"
    )
    parser.add_argument("--cua-rows", type=Path, required=True, help="cua_function_rows.json of the hygiene pass")
    parser.add_argument("--degenerate", type=Path, required=True, help="degenerate_items.json of the hygiene pass")
    parser.add_argument(
        "--version-sniff", type=Path, required=True, help="version_sniff_rows.json of the hygiene pass"
    )
    parser.add_argument(
        "--hedge", type=Path, required=True, help="hedge row_lists.json (rc_big -> rc-big -> drop_rows)"
    )
    parser.add_argument("--safety-rows", type=Path, required=True, help="safety_rows.jsonl of the safety replay")
    parser.add_argument("--safety-provenance", type=Path, required=True, help="safety_provenance.jsonl, aligned")
    parser.add_argument(
        "--out", type=Path, required=True, help="writes one folder per variant and the manifest snippet"
    )
    parser.add_argument(
        "--manifest-root", type=PureWindowsPath, required=True, help="where the queue host keeps --out"
    )
    parser.add_argument("--name-prefix", default="rc-big", help="manifest names are <prefix>-<variant>[-s43]")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rc_big_rows = args.rc_big / ROWS_FILE
    lines = read_lines(rc_big_rows)
    provenance = [json.loads(line) for line in read_lines(args.rc_big / PROVENANCE_FILE)]
    if [entry["row"] for entry in provenance] != list(range(len(lines))):
        raise ValueError("rc-big provenance is not aligned with its rows")
    cua_files = json.loads(args.cua_rows.read_text(encoding="utf-8"))["files"]
    if (cua := cua_files.get(str(rc_big_rows.resolve()))) is None:
        raise ValueError(f"{args.cua_rows} lists no rows for {rc_big_rows.resolve()}")
    if cua["rows"] != len(lines):
        raise ValueError(f"{args.cua_rows} counts {cua['rows']} rows for a file of {len(lines)}")
    degenerate = [entry["id"] for entry in json.loads(args.degenerate.read_text(encoding="utf-8"))["flagged"]]
    sniff = json.loads(args.version_sniff.read_text(encoding="utf-8"))["known_rows"]["item"]
    hedged = json.loads(args.hedge.read_text(encoding="utf-8"))["rc_big"]["rc-big"]["drop_rows"]
    safety_lines = read_lines(args.safety_rows)
    safety_entries = [json.loads(line) for line in read_lines(args.safety_provenance)]

    common = {
        "rc_big_sha256": file_sha256(rc_big_rows),
        "rc_big_rows": len(lines),
        "lists": {
            CUA_FUNCTION: f"{args.cua_rows.name} (row indices of rc-big)",
            DEGENERATE_ITEM: f"{args.degenerate.name} ({len(degenerate)} item ids, every row of each)",
            VERSION_SNIFF_ITEM: f"{args.version_sniff.name} (item {sniff}, every row)",
            HEDGED: f"{args.hedge.name} (rc_big/rc-big/drop_rows)",
        },
    }
    results = {}
    for name, (unhedged, with_safety) in VARIANTS.items():
        reasons = drop_reasons(
            provenance,
            cua_rows=cua["row_indices"],
            degenerate_items=degenerate,
            sniff_items=[sniff],
            hedged_rows=hedged if unhedged else (),
        )
        kept, kept_provenance = keep_rows(lines, provenance, reasons)
        info = {**common, "unhedged": unhedged, "drops": drop_summary(reasons, provenance), "safety": None}
        if with_safety:
            kept, kept_provenance = mix_safety(kept, kept_provenance, safety_lines, safety_entries)
            info["safety"] = {"rows": len(safety_lines), "sha256": file_sha256(args.safety_rows)}
            info["seed"] = SELECTION_SEED
        results[name] = write_candidate(args.out / name, kept, kept_provenance, info)
    snippet = {"candidates": manifest_entries(results, args.manifest_root, args.name_prefix)}
    (args.out / SNIPPET_FILE).write_text(json.dumps(snippet, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        json.dumps({name: [info["stats"]["rows"], info["sha256"]] for name, info in results.items()}) + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
