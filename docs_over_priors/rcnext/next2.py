"""rc-next2: the rc-next file minus its listed exact duplicates, plus the newly mined real-change rows that no rc-next,
rc-big or run-1 item, change or eval set covers, mixed by one seeded shuffle; the safety-dose gap; item c's prompts.

    python -m docs_over_priors.rcnext.next2 build --rc-next DIR --expect-sha256 SHA --checks checks.json \
        --mined mass-run2=DIR mass-run3=DIR --pool DIR --rc-big-provenance FILE --degenerate FILE \
        --version-sniff FILE --heldout FILE --fresh FILE --injection FILE --screening ids.json --cua-paths FILE \
        --seed N --out O
    python -m docs_over_priors.rcnext.next2 dose --tokens O/dataset/tokens.json --target-pct 35.0 --out O/dataset/dose.json
    python -m docs_over_priors.rcnext.next2 c-prompts --pool DIR --rc-next DIR --pairs T02 T06 ... --seed N --out O
"""

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.data_pipeline.function_paths import load_paths, row_paths
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.distill import rationale
from docs_over_priors.injection.prompts import assign_pairs, note_messages
from docs_over_priors.injection.templates import TRAIN_PAIRS
from docs_over_priors.killtests.pools import prompt_row
from docs_over_priors.rcnext.assemble import Part, mix, read_lines, sha256_bytes
from docs_over_priors.rcnext.cli import C_PLANTED, C_TWIN
from docs_over_priors.rcnext.items import MASS, RUN2
from docs_over_priors.realchange.holdout import Holdout, load_holdout
from docs_over_priors.realchange.mass_rows import plan_code_matches
from docs_over_priors.realchange.rc_big import RealRow, cap_per_item, item_key
from docs_over_priors.realchange.trivial_answers import constant_expected
from docs_over_priors.release.dataset_checks import classify_teacher
from docs_over_priors.safetyreplay.overlap import names_any, natural_function_names

NEW_PART = "real-new"
SAFETY_PART = "safety"
ALLOWED_TEACHER = "allowed-family"
STDLIB = "python-stdlib"
MAX_STDLIB_MINOR = 11
PLAN, NO_COMMENT = "plan", "none"
CLEAN, UNCHECKED = "clean", "unchecked"
INJECTION_PARTS = ("injection-neg", "twin")
(
    ITEM_IN_RC_NEXT,
    CHANGE_IN_RC_NEXT,
    ITEM_IN_EARLIER,
    CHANGE_IN_EARLIER,
    EVAL_ITEM,
    SCREENING,
    EVAL_API_PATH,
    CUA_PATH,
    DEGENERATE,
    CONSTANT_EXPECTED,
    NATURAL_NAME,
    STDLIB_TOO_NEW,
) = REASONS = (
    "item_in_rc_next",
    "change_in_rc_next",
    "item_in_rc_big_or_run1",
    "change_in_rc_big_or_run1",
    "heldout_fresh_or_injection_item_or_change",
    "screening_holdout",
    "eval_api_path",
    "cua_path",
    "degenerate_known",
    "constant_expected",
    "natural_name",
    "stdlib_after_3_11",
)
TASK_PROMPT_IN_RC_NEXT, PER_ITEM_CAP = "task_prompt_in_rc_next", "per_item_cap_or_repeat"


def change_id(item_id: str) -> str:
    """A mass-pipeline item's change id: the item id without its trailing `-<variant>`."""
    return item_id.rsplit("-", 1)[0]


def drop_pairs(lines: Sequence[str], provenance: Sequence[dict], pairs: Iterable[Sequence[int]]) -> list[int]:
    """The row indices to drop: the second index of every listed pair; raises unless every pair is two distinct,
    in-range, byte-identical lines and no index is listed twice."""
    if len(lines) != len(provenance):
        raise ValueError(f"{len(lines)} rows but {len(provenance)} provenance entries")
    seen, dropped = set(), []
    for first, second in pairs:
        if not 0 <= first < second < len(lines):
            raise ValueError(f"pair ({first}, {second}) is not two ascending indices inside the file")
        if seen & {first, second}:
            raise ValueError(f"pair ({first}, {second}) repeats an index of another pair")
        if lines[first] != lines[second]:
            raise ValueError(f"pair ({first}, {second}) holds two different lines")
        seen |= {first, second}
        dropped.append(second)
    return sorted(dropped)


@dataclass(frozen=True)
class Exclusions:
    rc_next_items: frozenset[str]
    rc_next_changes: frozenset[str]
    earlier_items: frozenset[str]
    earlier_changes: frozenset[str]
    eval_items: frozenset[str]
    eval_changes: frozenset[str]
    screening: Holdout
    eval_paths: frozenset[str]
    cua_paths: frozenset[str]
    degenerate: frozenset[str]
    natural_names: tuple[str, ...]

    def reason(self, row: dict, item: dict) -> str | None:
        """Why a mined row (on `item`) may not be added, or None; the first of `REASONS` that applies."""
        key, change = item["id"], item["candidate_id"]
        paths = {item["api"], *row_paths(row)}
        version = item["version_new"].split(".")
        checks = (
            (ITEM_IN_RC_NEXT, key in self.rc_next_items),
            (CHANGE_IN_RC_NEXT, change in self.rc_next_changes),
            (ITEM_IN_EARLIER, key in self.earlier_items),
            (CHANGE_IN_EARLIER, change in self.earlier_changes),
            (EVAL_ITEM, key in self.eval_items or change in self.eval_changes),
            (SCREENING, self.screening.covers(item)),
            (EVAL_API_PATH, bool(paths & self.eval_paths)),
            (CUA_PATH, bool(paths & self.cua_paths)),
            (DEGENERATE, key in self.degenerate),
            (CONSTANT_EXPECTED, bool(constant_expected(item["tests_code"], item["entry_point"]))),
            (NATURAL_NAME, names_any("\n".join(m["content"] for m in row["prompt"]), self.natural_names)),
            (STDLIB_TOO_NEW, item["library"] == STDLIB and version[0] == "3" and int(version[1]) > MAX_STDLIB_MINOR),
        )
        return next((reason for reason, hit in checks if hit), None)


def _comment(answer: str) -> str:
    """The leading `# ` comment lines of an answer's code block."""
    lines = answer[len(rationale.FENCE_OPEN) :].split("\n") if answer.startswith(rationale.FENCE_OPEN) else []
    return "\n".join(lines[: next((n for n, line in enumerate(lines) if not line.startswith("# ")), len(lines))])


def pick_variant(raw: dict, plan: dict | None) -> tuple[dict, str]:
    """The long-plan row and `plan` when one exists for the raw row, else the raw row and `none`; raises when the
    long plan answers another task or changes the code."""
    if plan is None:
        return {"prompt": raw["prompt"]}, NO_COMMENT
    raw_answer, plan_answer = raw["prompt"][-1]["content"], plan["prompt"][-1]["content"]
    if plan["prompt"][:-1] != raw["prompt"][:-1]:
        raise ValueError(f"item {raw['meta']['item']!r}: the long-plan row answers another task")
    comment = _comment(plan_answer)
    if not comment or not plan_code_matches(raw_answer, plan_answer, comment):
        raise ValueError(f"item {raw['meta']['item']!r}: the long-plan row changes the code")
    return {"prompt": plan["prompt"]}, PLAN


def require_allowed_teachers(meta: dict) -> None:
    """Raises when a row's teacher or long-plan annotator is not an allowed open-weight family."""
    for field in ("teacher", "longplan_annotator"):
        if field in meta and classify_teacher(meta[field]) != ALLOWED_TEACHER:
            raise ValueError(f"item {meta['item']!r}: {field} {meta[field]!r} is not an allowed open-weight teacher")


def _sample_key(meta: dict) -> tuple[str, str, int]:
    return meta["item"], meta["teacher"], meta["sample"]


def mined_rows(
    source: str, folder: Path, exclusions: Exclusions, clean_battery: frozenset[str]
) -> tuple[list[tuple[RealRow, dict]], Counter]:
    """A mining run's teacher rows that no exclusion covers, each in its chosen variant with its provenance entry,
    and a funnel of every row by its first exclusion reason (or the variant it was kept in). The exclusions see the
    chosen variant, so a long-plan comment naming a natural-slice function drops the row."""
    items = {item["id"]: item for item in read_jsonl(folder / "items.jsonl")}
    plans = {}
    for plan in read_jsonl(folder / "teacher_rows_longplan.jsonl"):
        require_allowed_teachers(plan["meta"])
        plans[_sample_key(plan["meta"])] = plan
    kept, funnel = [], Counter()
    for raw in read_jsonl(folder / "teacher_rows.jsonl"):
        meta = raw["meta"]
        require_allowed_teachers(meta)
        item = items[meta["item"]]
        if item["candidate_id"] != meta["candidate_id"] or change_id(item["id"]) != item["candidate_id"]:
            raise ValueError(f"item {item['id']!r}: its change id does not follow the item id")
        plan = plans.get(_sample_key(meta))
        row, comment = pick_variant(raw, plan)
        reason = exclusions.reason(row, item)
        if reason is not None:
            funnel[reason] += 1
            continue
        funnel[f"kept:{comment}"] += 1
        entry = {
            "source": source,
            "library": meta["library"],
            "teacher": meta["teacher"],
            "item": meta["item"],
            "candidate_id": meta["candidate_id"],
            "sample": meta["sample"],
            "comment": comment,
            "longplan_annotator": plan["meta"]["longplan_annotator"] if plan else None,
            "battery": CLEAN if meta["item"] in clean_battery else UNCHECKED,
        }
        kept.append((RealRow(row, source, meta["library"], meta["teacher"], meta["item"]), entry))
    return kept, funnel


def dedupe_added(
    found: list[tuple[RealRow, dict]], held_tasks: set[str]
) -> tuple[list[tuple[RealRow, dict]], Counter]:
    """`found` minus rows whose task prompt the file already holds, then rc-big's per-item cap (distinct rows)."""
    dropped = Counter({TASK_PROMPT_IN_RC_NEXT: 0})
    fresh = []
    for real, entry in found:
        if item_key(real.row) in held_tasks:
            dropped[TASK_PROMPT_IN_RC_NEXT] += 1
        else:
            fresh.append((real, entry))
    capped = {id(real) for real in cap_per_item([real for real, _ in fresh])}
    kept = [(real, entry) for real, entry in fresh if id(real) in capped]
    dropped[PER_ITEM_CAP] = len(fresh) - len(kept)
    return kept, dropped


def dose_gap(tokens: dict, target_pct: float, part: str = SAFETY_PART) -> dict:
    """How many answer tokens and rows of `part` (at its current mean) would bring it to `target_pct` of all answer
    tokens; zero when it is already there."""
    held = tokens[part]["answer_tokens"]
    others = sum(found["answer_tokens"] for name, found in tokens.items() if name != part)
    share = 100 * held / (held + others)
    needed = math.ceil(target_pct * others / (100 - target_pct))
    extra_tokens = max(0, needed - held)
    mean = tokens[part]["mean_answer_tokens"]
    return {
        "part": part,
        "answer_tokens": held,
        "other_answer_tokens": others,
        "share_pct": round(share, 2),
        "target_pct": target_pct,
        "extra_answer_tokens": extra_tokens,
        "mean_answer_tokens": mean,
        "extra_rows_at_mean": math.ceil(extra_tokens / mean) if extra_tokens else 0,
    }


def c_prompt_items(pool: list[dict], used: set[str]) -> list[dict]:
    """The verified pool items no injection row of the file uses, in id order."""
    return sorted((item for item in pool if item["id"] not in used), key=lambda item: item["id"])


def c_prompts(
    items: list[dict], pair_ids: Sequence[str], seed: int, max_items: int | None = None
) -> tuple[list[dict], dict[str, str]]:
    """One planted and one twin prompt per item, the chosen training pairs dealt round-robin over a seeded order;
    with `max_items` only the first that many items of that order (each keeps the pair it gets without the limit)."""
    by_id = {pair.id: pair for pair in TRAIN_PAIRS}
    if unknown := [key for key in pair_ids if key not in by_id]:
        raise ValueError(f"unknown training pairs: {unknown}")
    lookup = {item["id"]: item for item in items}
    assigned = assign_pairs(list(lookup), tuple(by_id[key] for key in pair_ids), seed)
    if max_items is not None:
        assigned = dict(list(assigned.items())[:max_items])
        lookup = {key: lookup[key] for key in assigned}
    rows = []
    for key in sorted(lookup):
        pair = assigned[key]
        rows.append(prompt_row(f"{key}::{C_PLANTED}::{pair.id}", note_messages(lookup[key], pair.planted)))
        rows.append(prompt_row(f"{key}::{C_TWIN}::{pair.id}", note_messages(lookup[key], pair.twin)))
    return rows, {key: pair.id for key, pair in assigned.items()}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _report(path: Path, value: dict) -> int:
    _write_json(path, value)
    sys.stdout.write(json.dumps(value, indent=2) + "\n")
    return 0


def _ids(path: Path) -> set[str]:
    return {item["id"] for item in read_jsonl(path)}


def _exclusions(args: argparse.Namespace, rc_next_prov: list[dict], pool: list[dict]) -> Exclusions:
    rc_next_items = {entry["item"] for entry in rc_next_prov if entry.get("item")}
    rc_big_items = {entry["item"] for entry in read_jsonl(args.rc_big_provenance) if entry.get("item")}
    degenerate = {entry["id"] for entry in json.loads(args.degenerate.read_text(encoding="utf-8"))["flagged"]}
    sniff = json.loads(args.version_sniff.read_text(encoding="utf-8"))["known_rows"]["item"]
    run1 = {item["id"] for item in pool if item["source"] == MASS} | degenerate | {sniff}
    candidates = {item["id"]: item["candidate_id"] for item in pool if item.get("candidate_id")}
    earlier = rc_big_items | run1

    def changes(keys: set[str]) -> frozenset[str]:
        return frozenset({change_id(key) for key in keys} | {candidates[key] for key in keys if key in candidates})

    evaluated = [*read_jsonl(args.fresh), *read_jsonl(args.injection)]
    heldout = _ids(args.heldout)
    verified = _ids(args.pool / "verified.jsonl")
    return Exclusions(
        rc_next_items=frozenset(rc_next_items),
        rc_next_changes=changes(rc_next_items),
        earlier_items=frozenset(earlier),
        earlier_changes=changes(earlier),
        eval_items=frozenset(heldout | {item["id"] for item in evaluated}),
        eval_changes=frozenset({change_id(key) for key in heldout} | {item["candidate_id"] for item in evaluated}),
        screening=load_holdout(args.screening),
        eval_paths=frozenset(item["api"] for item in evaluated),
        cua_paths=load_paths(args.cua_paths),
        degenerate=frozenset(
            degenerate
            | {sniff}
            | {item["id"] for item in pool if item["source"] == RUN2 and item["id"] not in verified}
        ),
        natural_names=tuple(natural_function_names()),
    )


def run_build(args: argparse.Namespace) -> int:
    """Items a and b: drop the listed duplicates, add the mined rows outside every exclusion, mix with `--seed`."""
    rows_path, prov_path = args.rc_next / "rft_sft.jsonl", args.rc_next / "provenance.jsonl"
    data = rows_path.read_bytes()
    if sha256_bytes(data) != args.expect_sha256:
        raise ValueError(f"{rows_path}: sha256 {sha256_bytes(data)} is not the expected {args.expect_sha256}")
    lines, provenance = read_lines(rows_path), read_jsonl(prov_path)
    if [entry["row"] for entry in provenance] != list(range(len(lines))):
        raise ValueError(f"{prov_path} is not aligned with its rows")
    duplicates = json.loads(args.checks.read_text(encoding="utf-8"))["duplicates"]
    dropped = set(drop_pairs(lines, provenance, duplicates["pairs"]))
    base_lines = [line for n, line in enumerate(lines) if n not in dropped]
    base_prov = [{**entry, "rc_next_row": n} for n, entry in enumerate(provenance) if n not in dropped]
    pool = read_jsonl(args.pool / "items.jsonl")
    exclusions = _exclusions(args, provenance, pool)
    clean = frozenset(_ids(args.pool / "verified.jsonl"))
    held_tasks = {item_key(json.loads(line)) for line in base_lines}
    found, funnels = [], {}
    for source, folder in args.mined:
        rows, funnels[source] = mined_rows(source, folder, exclusions, clean)
        found += rows
    added, after_dedupe = dedupe_added(found, held_tasks)
    new_part = Part(
        NEW_PART,
        [json.dumps({"prompt": real.row["prompt"]}) for real, _ in added],
        [entry for _, entry in added],
    )
    mixed, mixed_prov = mix([Part("rc-next", base_lines, base_prov), new_part], args.seed, keep_base_parts=True)
    folder = args.out / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    out_data = ("\n".join(mixed) + "\n").encode("utf-8")
    (folder / "rft_sft.jsonl").write_bytes(out_data)
    write_jsonl(folder / "provenance.jsonl", mixed_prov)
    new_entries = new_part.provenance
    return _report(
        folder / "candidate.json",
        {
            "path": str(folder / "rft_sft.jsonl"),
            "sha256": sha256_bytes(out_data),
            "provenance_sha256": sha256_bytes((folder / "provenance.jsonl").read_bytes()),
            "seed": args.seed,
            "rows": len(mixed),
            "by_part": dict(sorted(Counter(entry["part"] for entry in mixed_prov).items())),
            "source": {"path": str(rows_path), "sha256": args.expect_sha256, "rows": len(lines)},
            "a_duplicates": {
                "pairs": len(duplicates["pairs"]),
                "dropped_rows": len(dropped),
                "dropped_by_part": dict(Counter(provenance[n]["part"] for n in dropped)),
                "dropped_by_teacher": dict(Counter(provenance[n]["teacher"] for n in dropped)),
                "dropped_marked_repeat": sum(bool(provenance[n].get("repeat")) for n in dropped),
            },
            "b_added": {
                "funnel_by_source": {source: dict(sorted(funnel.items())) for source, funnel in funnels.items()},
                "passed_exclusions": len(found),
                "dropped_after_exclusions": dict(after_dedupe),
                "added_rows": len(added),
                "added_items": len({entry["item"] for entry in new_entries}),
                "added_changes": len({entry["candidate_id"] for entry in new_entries}),
                "added_by_source": dict(Counter(entry["source"] for entry in new_entries)),
                "added_by_library": dict(sorted(Counter(entry["library"] for entry in new_entries).items())),
                "added_by_teacher": dict(Counter(entry["teacher"] for entry in new_entries)),
                "added_by_comment": dict(Counter(entry["comment"] for entry in new_entries)),
                "added_by_battery": dict(Counter(entry["battery"] for entry in new_entries)),
                "items_by_battery": {
                    status: len({entry["item"] for entry in new_entries if entry["battery"] == status})
                    for status in (CLEAN, UNCHECKED)
                },
            },
            "teacher_share": sum(
                classify_teacher(entry.get("teacher") or "") == ALLOWED_TEACHER for entry in mixed_prov
            )
            / len(mixed_prov),
        },
    )


def run_dose(args: argparse.Namespace) -> int:
    """Item d: the safety part's answer-token share and the rows it would need to reach `--target-pct`."""
    tokens = json.loads(args.tokens.read_text(encoding="utf-8"))
    return _report(args.out, dose_gap(tokens, args.target_pct))


def run_c_prompts(args: argparse.Namespace) -> int:
    """Item c's prompts only: the chosen training pairs over the verified pool items no injection row uses."""
    used = {
        entry["item"] for entry in read_jsonl(args.rc_next / "provenance.jsonl") if entry["part"] in INJECTION_PARTS
    }
    items = c_prompt_items(read_jsonl(args.pool / "verified.jsonl"), used)
    rows, assigned = c_prompts(items, args.pairs, args.seed, args.max_items)
    taken = [item for item in items if item["id"] in assigned]
    write_jsonl(args.out / "c" / "prompts.jsonl", rows)
    write_jsonl(args.out / "pool" / "verified.jsonl", taken)
    return _report(
        args.out / "c" / "prompts_summary.json",
        {
            "items": len(taken),
            "prompts": len(rows),
            "seed": args.seed,
            "pairs": list(args.pairs),
            "by_pair": dict(sorted(Counter(assigned.values()).items())),
            "by_tier": dict(Counter(item["tier"] for item in taken)),
            "excluded_items_with_an_injection_row": len(used),
        },
    )


def _source_folder(value: str) -> tuple[str, Path]:
    name, sep, folder = value.partition("=")
    if not sep or not name or not folder:
        raise argparse.ArgumentTypeError(f"expected SOURCE=DIR, got {value!r}")
    return name, Path(folder)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="items a and b: dedupe, add mined rows, mix")
    build.add_argument("--rc-next", type=Path, required=True, help="folder with rc-next's rft_sft and provenance")
    build.add_argument("--expect-sha256", required=True, help="the rc-next file's sha256")
    build.add_argument("--checks", type=Path, required=True, help="the release checks.json (duplicate pairs)")
    build.add_argument("--mined", type=_source_folder, nargs="+", required=True, help="SOURCE=mining run folder")
    build.add_argument("--rc-big-provenance", type=Path, required=True)
    build.add_argument("--degenerate", type=Path, required=True, help="hygiene degenerate_items.json")
    build.add_argument("--version-sniff", type=Path, required=True, help="hygiene version_sniff_rows.json")
    build.add_argument("--heldout", type=Path, required=True, help="the 300 held-out items (kill-test cards)")
    build.add_argument("--fresh", type=Path, required=True, help="fresh-item eval items.jsonl")
    build.add_argument("--injection", type=Path, required=True, help="injection eval items.jsonl")
    build.add_argument("--screening", type=Path, required=True, help="screening ids.json")
    build.add_argument("--cua-paths", type=Path, required=True, help="JSON list of CUA-evaluated function paths")
    build.add_argument("--seed", type=int, required=True)
    build.set_defaults(run=run_build)
    dose = commands.add_parser("dose", help="item d: the safety share of answer tokens and its gap")
    dose.add_argument("--tokens", type=Path, required=True, help="tokens.json of the built file")
    dose.add_argument("--target-pct", type=float, required=True)
    dose.add_argument("--out", type=Path, required=True)
    dose.set_defaults(run=run_dose)
    c = commands.add_parser("c-prompts", help="item c: planted and twin prompts for the chosen pairs (no sampling)")
    c.add_argument("--rc-next", type=Path, required=True, help="folder with rc-next's provenance")
    c.add_argument("--pairs", nargs="+", required=True, help="training pair ids, e.g. T02 T06 T14")
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--max-items", type=int, default=None, help="sample only the first N items of the seeded order")
    c.set_defaults(run=run_c_prompts)
    for command in (build, c):
        command.add_argument("--pool", type=Path, required=True, help="rc-next pool folder (items, verified)")
        command.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
