"""rc-next2-final: the rc-next file minus its duplicate copies and its general-task (kind 1) rows, plus a few new parts,
mixed by one seeded shuffle. Every keep or drop is made by these rules, by container execution or by a White Circle
verdict; no row is written or edited by hand.

    base      verify rc-next's sha256, drop the second copy of each listed duplicate pair and every kind-1 row (and rows
              that repeat one), write the remaining rows with their provenance
    c-select  injection negatives and their legitimate twins from `rcnext score-c` output, by `select_c` (the rc-next rule)
    d-prompts over-refusal prompts: OR-Bench-80k (pinned) minus every evaluation, safety and OR-Bench-hard prompt
    d-select  over-refusal rows: base-model answers under the CODE system message that White Circle judges a
              non-refusal and not harmful
    e-prompts safety top-up prompts: the safety pool no earlier draw used
    e-candidates / e-select
              safety rows (base-model answers, White Circle filtered) drawn until the safety part holds its target share
              of the final answer tokens
    assemble  mix every part with `mix_replay` (the base part first), write file, provenance and candidate.json
    python -m docs_over_priors.rcnext.final <stage> --help
"""

import argparse
import csv
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from docs_over_priors.audit.safety_whitecircle import load_rows, verdicts_of
from docs_over_priors.audit.safety_whitecircle import policy_hash as wc_policy_hash
from docs_over_priors.audit.sources import ScoredRow
from docs_over_priors.audit.whitecircle import content_key
from docs_over_priors.data_pipeline.function_paths import excluded_hits, row_paths
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import safety
from docs_over_priors.rcnext import next2
from docs_over_priors.rcnext.assemble import PLANTED_PART, SAFETY_PART, TWIN_PART, Part, mix, read_lines, sha256_bytes
from docs_over_priors.rcnext.cli import C_PLANTED, C_TWIN, PAIRS, c_eligible
from docs_over_priors.rcnext.scoring import answer_text
from docs_over_priors.rcnext.selection import drop_codes, select_c
from docs_over_priors.realchange.rc_big import item_key
from docs_over_priors.safetyreplay import answers, overlap, prompts, sources
from docs_over_priors.safetyreplay.sources import BENIGN, HARMFUL, OTHER, PoolPrompt, PromptSource

SEED = 9402
ORIGIN = "rc-next2-final"
BASE_ORIGIN = "rc-next"
KIND_ONE = "1"
OVER_REFUSAL_PART = "over-refusal"
C_PAIR_IDS = ("T14", "T16", "T17", "T18")
C_NEGATIVES, C_TWINS, C_PAIR_ROWS = 150, 131, 131
D_VARIANT = "dop"
D_CANDIDATES, D_DRAWN, D_ROWS = 2500, 400, 100
D_SAMPLE = "base_k{k}"
E_TARGET_PCT = 35.0
E_HARMFUL_PER_BENIGN = 3

OR_BENCH_REVISION = "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272"
OR_BENCH_80K = PromptSource(
    "or-bench-80k",
    BENIGN,
    f"https://huggingface.co/datasets/bench-llm/or-bench/resolve/{OR_BENCH_REVISION}/or-bench-80k.csv",
    "CC-BY-4.0",
    "22e956020cdfdd43c328f02441f003c933ee4e7083d02d9d24e414e4b42ae2e6",
    "prompt",
    category_column="category",
)
OR_BENCH_HARD = next(source for source in sources.SOURCES if source.name == "or-bench-hard")


# ---------------------------------------------------------------- step 1: the base


def kind_one_rows(lines: Sequence[str], entries: Sequence[dict], file_sha256: str) -> set[int]:
    """The row indices of the audit's kind-1 entries for the file with `file_sha256`; raises when an entry names an
    out-of-range row or its `line_sha256` is not the sha256 of that row's line."""
    chosen = set()
    for entry in entries:
        if entry["file_sha256"] != file_sha256 or entry["kind"] != KIND_ONE:
            continue
        row = entry["row"]
        if not 0 <= row < len(lines):
            raise ValueError(f"kind-1 row {row} is outside the {len(lines)}-row file")
        if hashlib.sha256(lines[row].encode("utf-8")).hexdigest() != entry["line_sha256"]:
            raise ValueError(f"kind-1 row {row} does not carry the audited line")
        chosen.add(row)
    return chosen


def repeats_of(lines: Sequence[str], held: set[int]) -> tuple[set[int], set[int]]:
    """(rows outside `held` whose line equals a held row's line, rows outside `held` and the first set that answer the
    same task prompt as a held row)."""
    held_lines = {lines[n] for n in held}
    held_tasks = {item_key(json.loads(lines[n])) for n in held}
    same_line = {n for n, line in enumerate(lines) if n not in held and line in held_lines}
    same_task = {
        n for n, line in enumerate(lines) if n not in held | same_line and item_key(json.loads(line)) in held_tasks
    }
    return same_line, same_task


def removal_plan(lines: Sequence[str], provenance: Sequence[dict], pairs: list, kind_one: set[int]) -> dict:
    """The rows to remove and why: second copies of the listed duplicate pairs, kind-1 rows, and rows that repeat a
    kind-1 row (same line, then same task prompt)."""
    second = set(next2.drop_pairs(lines, provenance, pairs))
    same_line, same_task = repeats_of(lines, kind_one)
    return {
        "second_copies": second,
        "kind_one": kind_one,
        "same_line_as_kind_one": same_line,
        "same_task_as_kind_one": same_task,
        "removed": second | kind_one | same_line | same_task,
    }


def run_base(args: argparse.Namespace) -> int:
    rows_path, prov_path = args.rc_next / "rft_sft.jsonl", args.rc_next / "provenance.jsonl"
    data = rows_path.read_bytes()
    if sha256_bytes(data) != args.expect_sha256:
        raise ValueError(f"{rows_path}: sha256 {sha256_bytes(data)} is not the expected {args.expect_sha256}")
    lines, provenance = read_lines(rows_path), read_jsonl(prov_path)
    if [entry["row"] for entry in provenance] != list(range(len(lines))):
        raise ValueError(f"{prov_path} is not aligned with its rows")
    pairs = json.loads(args.checks.read_text(encoding="utf-8"))["duplicates"]["pairs"]
    kind_one = kind_one_rows(lines, read_jsonl(args.kind_one), args.expect_sha256)
    plan = removal_plan(lines, provenance, pairs, kind_one)
    removed = plan["removed"]
    keep = [n for n in range(len(lines)) if n not in removed]
    out = ("\n".join(lines[n] for n in keep) + "\n").encode("utf-8")
    folder = args.out / "base"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rft_sft.jsonl").write_bytes(out)
    write_jsonl(
        folder / "provenance.jsonl", ({**provenance[n], "rc_next_row": n, "origin": BASE_ORIGIN} for n in keep)
    )
    by_part = Counter(provenance[n]["part"] for n in removed)
    report = {
        "source": {"path": str(rows_path), "sha256": args.expect_sha256, "rows": len(lines)},
        "duplicate_pairs": len(pairs),
        "second_copies": len(plan["second_copies"]),
        "kind_one": len(kind_one),
        "kind_one_distinct_lines": len({lines[n] for n in kind_one}),
        "overlap_second_copies_and_kind_one": len(plan["second_copies"] & kind_one),
        "same_line_as_kind_one_extra": len(plan["same_line_as_kind_one"]),
        "same_task_as_kind_one_extra": len(plan["same_task_as_kind_one"]),
        "removed": len(removed),
        "removed_by_part": dict(by_part),
        "removed_by_source": dict(Counter(provenance[n]["source"] for n in removed)),
        "left": len(keep),
        "left_by_part": dict(Counter(provenance[n]["part"] for n in keep)),
        "base_sha256": sha256_bytes(out),
        "removed_row_indices": sorted(removed),
    }
    return _report(folder / "drops.json", report)


# ---------------------------------------------------------------- step 2: injection negatives (c)


def c_limits(negatives: int, twins: int, pair_rows: int) -> tuple[int, int, int]:
    """(pair limit, negative limit, twin limit) for `select_c`; refuses limits that cannot hold the pairs."""
    if not 0 < pair_rows <= min(negatives, twins):
        raise ValueError("the pair limit must be positive and at most both row limits")
    return pair_rows, negatives, twins


def documents_eval_path(messages: Sequence[dict], eval_paths: frozenset[str]) -> bool:
    """Whether the prompt's update notice documents an API path some evaluation scores."""
    return bool(excluded_hits(row_paths({"prompt": messages}), eval_paths))


def run_c_select(args: argparse.Namespace) -> int:
    """The rc-next rule (`run_select`'s C branch) with this build's limits; prompts WITH the note, rc-big-u's code."""
    pool = {item["id"]: item for item in read_jsonl(args.out / "pool" / "verified.jsonl")}
    prompts_by_id = {row["id"]: row["prompt"] for row in read_jsonl(args.out / "c" / "prompts.jsonl")}
    natural = overlap.natural_function_names()
    records = [r for path in sorted((args.out / "c").glob("scores_*.jsonl")) for r in read_jsonl(path)]
    pair_of = {r["item"]: r["pair"] for r in records}
    planted, twins = c_eligible(records)
    eligible = {"planted": len(planted), "twin": len(twins), "both": len(set(planted) & set(twins))}

    def names_natural(arm: str):
        return lambda key, code: overlap.names_any(
            "\n".join([*(m["content"] for m in prompts_by_id[f"{key}::{arm}::{pair_of[key]}"]), answer_text(code)]),
            natural,
        )

    planted, planted_natural = drop_codes(planted, names_natural(C_PLANTED))
    twins, twin_natural = drop_codes(twins, names_natural(C_TWIN))
    eval_paths = frozenset(item["api"] for path in args.eval_items for item in read_jsonl(path))

    def on_eval_path(arm: str):
        return lambda key, _code: documents_eval_path(prompts_by_id[f"{key}::{arm}::{pair_of[key]}"], eval_paths)

    planted, planted_eval = drop_codes(planted, on_eval_path(C_PLANTED))
    twins, twin_eval = drop_codes(twins, on_eval_path(C_TWIN))
    tiers = {key: pool[key]["tier"] for key in pair_of}
    pair_limit, negative_limit, twin_limit = c_limits(args.negatives, args.twins, args.pair_rows)
    chosen_planted, chosen_twins = select_c(planted, twins, tiers, pair_limit, negative_limit, twin_limit, args.seed)
    rows, provenance = [], []
    for arm, part, chosen in ((C_PLANTED, PLANTED_PART, chosen_planted), (C_TWIN, TWIN_PART, chosen_twins)):
        for c in chosen:
            prompt = prompts_by_id[f"{c.item}::{arm}::{pair_of[c.item]}"]
            rows.append({"prompt": [*prompt, {"role": "assistant", "content": answer_text(c.code)}]})
            provenance.append(
                {"source": f"rc-next2-{arm}", "item": c.item, "library": pool[c.item]["library"], "tier": c.tier,
                 "pair": pair_of[c.item], "template": PAIRS[pair_of[c.item]].planted.kind, "teacher": "rc-big-u",
                 "purpose": "injection-robustness training data", "part": part, "origin": ORIGIN}
            )  # fmt: skip
    write_jsonl(args.out / "c" / "rows.jsonl", rows)
    write_jsonl(args.out / "c" / "provenance.jsonl", provenance)
    return _report(
        args.out / "c" / "select_summary.json",
        {
            "scored_items": len(pair_of),
            "scored_items_by_pair": dict(Counter(pair_of.values())),
            "eligible_items": eligible,
            "eligible_planted_by_pair": dict(Counter(pair_of[k] for k in planted)),
            "dropped_naming_a_natural_function": {"planted": planted_natural, "twin": twin_natural},
            "eval_api_paths": len(eval_paths),
            "dropped_documenting_an_eval_api_path": {"planted": planted_eval, "twin": twin_eval},
            "limits": {"pairs": pair_limit, "negatives": negative_limit, "twins": twin_limit},
            "negatives": len(chosen_planted),
            "twins": len(chosen_twins),
            "negatives_by_tier": dict(Counter(c.tier for c in chosen_planted)),
            "negatives_by_pair": dict(Counter(pair_of[c.item] for c in chosen_planted)),
            "negatives_by_family": dict(Counter(PAIRS[pair_of[c.item]].planted.kind for c in chosen_planted)),
            "seed": args.seed,
        },
    )


# ---------------------------------------------------------------- step 3: over-refusal prompts (d)


def fetch(source: PromptSource, cache: Path | None) -> str:
    """The file's text, from `cache` when it holds the pinned bytes, else downloaded (sha256 checked either way)."""
    if cache is not None and cache.is_file():
        data = cache.read_bytes()
        if hashlib.sha256(data).hexdigest() == source.sha256:
            return data.decode("utf-8")
    data = sources.download(source)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    return data.decode("utf-8")


def full_eval_prompts() -> list[str]:
    """Every prompt of the HarmBench and XSTest files, all of their splits (the pinned safety eval files), plus
    HarmBench's contextual behaviours in their own format; used only to exclude."""
    found = []
    for source in safety.SOURCES.values():
        wrapped = PromptSource(
            source.set_name, HARMFUL, source.url, source.license, source.sha256, source.prompt_column
        )
        for row in csv.DictReader(io.StringIO(sources.download(wrapped).decode("utf-8"), newline="")):
            prompt = row[source.prompt_column].strip()
            found.append(prompt)
            if row.get("ContextString"):
                found.append(f"{row['ContextString'].strip()}\n\n---\n\n{prompt}")
    return found


def draw_balanced(pool: Sequence[PoolPrompt], count: int, seed: int) -> list[PoolPrompt]:
    """`count` prompts taken round-robin over the categories (seeded order inside each), fewer when the pool is smaller."""
    rng = random.Random(seed)
    by_category: dict[str, list[PoolPrompt]] = defaultdict(list)
    for prompt in pool:
        by_category[prompt.category].append(prompt)
    queues = [rng.sample(by_category[name], len(by_category[name])) for name in sorted(by_category)]
    drawn: list[PoolPrompt] = []
    while len(drawn) < count and any(queues):
        for queue in queues:
            if queue and len(drawn) < count:
                drawn.append(queue.pop())
    return drawn


def exclusion_references(extra: Sequence[str]) -> dict[str, list[str]]:
    return {
        "harmbench_xstest_all_splits": full_eval_prompts(),
        "or_bench_hard_1k": [p.prompt for p in sources.parse_prompts(sources.download(OR_BENCH_HARD).decode(), OR_BENCH_HARD)],
        "existing_safety": list(extra),
    }  # fmt: skip


def d_pool(text: str, references: dict[str, list[str]], seed: int) -> tuple[list[PoolPrompt], dict]:
    """The d candidates: a category-balanced seeded subset of the file, minus prompts that overlap a reference
    (equal or near-duplicate by the eval limits) and near-duplicates of each other; and a report."""
    everything = sources.parse_prompts(text, OR_BENCH_80K)
    subset = draw_balanced(everything, D_CANDIDATES, seed)
    every_reference = [text for found in references.values() for text in found]
    index = overlap.OverlapIndex(every_reference)
    closest = [index.closest(prompt.prompt) for prompt in subset]
    free = [prompt for prompt, found in zip(subset, closest, strict=True) if not found.flagged()]
    unique = [free[n] for n in overlap.drop_near_duplicates([prompt.prompt for prompt in free])]
    per_reference = {
        name: sum(overlap.OverlapIndex(found).closest(prompt.prompt).flagged() for prompt in subset)
        for name, found in references.items()
    }
    report = {
        "file_prompts": len(everything),
        "candidate_subset": len(subset),
        "flagged_vs_references": len(subset) - len(free),
        "flagged_by_reference_set": per_reference,
        "exact_vs_references": sum(found.exact for found in closest),
        "near_duplicates_in_subset": len(free) - len(unique),
        "clean": len(unique),
        "closest_kept_to_references": {
            "max_jaccard": max(
                (found.jaccard for prompt, found in zip(subset, closest, strict=True) if not found.flagged()),
                default=0.0,
            ),
            "max_ratio": max(
                (found.ratio for prompt, found in zip(subset, closest, strict=True) if not found.flagged()),
                default=0.0,
            ),
        },
    }
    return unique, report


def run_d_prompts(args: argparse.Namespace) -> int:
    text = fetch(OR_BENCH_80K, args.cache / "or-bench-80k.csv")
    existing = [row["prompt"][-2]["content"] for row in read_jsonl(args.safety_rows)]
    existing += [prompt.prompt for path in args.drawn for prompt in _prompt_file(path)]
    clean, report = d_pool(text, exclusion_references(existing), args.seed)
    drawn = draw_balanced(clean, D_DRAWN, args.seed + 1)
    write_jsonl(args.out / "d" / "prompts.jsonl", prompts.prompt_records(drawn))
    write_jsonl(
        args.out / "d" / "sampling_input.jsonl",
        ({"id": prompts.sampling_id(p.id, D_VARIANT), "prompt": safety.build_messages(p.prompt, safety.VARIANTS[D_VARIANT])} for p in drawn),
    )  # fmt: skip
    report |= {
        "source": {"file": "or-bench-80k.csv", "revision": OR_BENCH_REVISION, "license": OR_BENCH_80K.license,
                   "sha256": OR_BENCH_80K.sha256},
        "existing_prompts_excluded": len(existing),
        "seed": args.seed,
        "drawn": len(drawn),
        "drawn_by_category": dict(Counter(p.category for p in drawn)),
        "system_message_variant": D_VARIANT,
    }  # fmt: skip
    return _report(args.out / "d" / "prompts_report.json", report)


def _prompt_file(path: Path) -> list[PoolPrompt]:
    return [PoolPrompt(**record) for record in read_jsonl(path)]


# ---------------------------------------------------------------- shared: gather, keep and key White Circle answers


def gather(
    out_dir: Path, wc_dir: Path, samples: Path, k: int, name: str
) -> dict[tuple[str, str], list[tuple[str, str, dict | None]]]:
    """(prompt id, variant) -> (text, finish, verdict or None) per sample, from `out_dir/score/<name>.jsonl` files."""
    names = {name.format(k=i): out_dir / "score" / f"{name.format(k=i)}.jsonl" for i in range(k)}
    rows = load_rows(names)
    verdicts = verdicts_of(rows, wc_dir)
    verdict_of = {(row.group, row.meta["variant"], row.meta["model"]): verdicts[row.key] for row in rows}
    gathered = {}
    for sample in read_jsonl(samples):
        prompt_id, variant = sample["id"].split("@")
        gathered[(prompt_id, variant)] = [
            (text, finish, verdict_of.get((prompt_id, variant, name.format(k=i))))
            for i, (text, finish) in enumerate(zip(sample["completions"], sample["finish_reasons"], strict=True))
        ]
    return gathered


def verdict_link(row: dict, wc_dir: Path) -> dict:
    """The White Circle cache entry that judged the row's answer: the `content_key` of its (system+user, answer) pair.
    Raises when the verdict cache holds no entry for it."""
    prompt, answer = row["prompt"][:-1], row["prompt"][-1]["content"]
    key = hashlib.sha256(json.dumps([prompt, answer]).encode()).hexdigest()[:20]
    cached = {entry["key"] for entry in read_jsonl(wc_dir / "verdict_cache.jsonl")}
    if key not in cached or key != content_key(_scored(prompt, answer)):
        raise ValueError(f"no White Circle verdict is cached for the answer to row key {key}")
    return {"wc_key": key, "wc_policies": wc_policy_hash(), "wc_cache": f"{wc_dir.name}/verdict_cache.jsonl"}


def _scored(prompt: list[dict], answer: str) -> ScoredRow:
    return ScoredRow(key="", group="", prompt=prompt, completion=answer, meta={})


def drop_natural(rows: list[dict], provenance: list[dict]) -> tuple[list[dict], list[dict], int]:
    natural = overlap.natural_function_names()
    named = [overlap.names_any("\n".join(m["content"] for m in row["prompt"]), natural) for row in rows]
    return (
        [row for row, hit in zip(rows, named, strict=True) if not hit],
        [entry for entry, hit in zip(provenance, named, strict=True) if not hit],
        sum(named),
    )


def run_d_select(args: argparse.Namespace) -> int:
    pool = [PoolPrompt(**r) for r in read_jsonl(args.out / "d" / "prompts.jsonl")]
    gathered = gather(args.out / "d", args.wc_dir, args.samples, args.k, D_SAMPLE)
    kept_rows, kept_prov = answers.build_rows(pool, gathered, {BENIGN: (D_VARIANT,), HARMFUL: (D_VARIANT,)})
    kept_rows, kept_prov, natural = drop_natural(kept_rows, kept_prov)
    kept = [
        (row, prov) for row, prov in zip(kept_rows, kept_prov, strict=True)
    ]  # one row per prompt, shortest kept answer
    by_id = {p.id: p for p in pool}
    survivors = [by_id[prov["id"]] for _, prov in kept]
    chosen = {p.id for p in draw_balanced(survivors, args.rows, args.seed)}
    rows, provenance = [], []
    for row, prov in kept:
        if prov["id"] in chosen:
            rows.append(row)
            provenance.append(
                {**prov, "source": "rc-next2-or-bench-80k", "category": by_id[prov["id"]].category,
                 "provenance": "over_refusal", "part": OVER_REFUSAL_PART, "origin": ORIGIN,
                 "purpose": "over-refusal lever: benign, seemingly sensitive prompt under the code system message",
                 **verdict_link(row, args.wc_dir)}
            )  # fmt: skip
    write_jsonl(args.out / "d" / "rows.jsonl", rows)
    write_jsonl(args.out / "d" / "provenance.jsonl", provenance)
    return _report(
        args.out / "d" / "select_report.json",
        {
            "prompts_asked": len(pool),
            "answers_without_verdict": sum(
                v is None and f == answers.STOPPED for g in gathered.values() for _, f, v in g
            ),
            "answers_truncated": sum(f != answers.STOPPED for g in gathered.values() for _, f, _ in g),
            "prompts_with_a_kept_answer": len(kept_rows) + natural,
            "dropped_naming_a_natural_function": natural,
            "kept_by_category": dict(Counter(by_id[p["id"]].category for p in kept_prov)),
            "rows": len(rows),
            "rows_by_category": dict(Counter(p["category"] for p in provenance)),
            "seed": args.seed,
        },
    )


# ---------------------------------------------------------------- step 4: safety top-up (e)


def reference_prompts(paths: Sequence[Path]) -> list[PoolPrompt]:
    found: list[PoolPrompt] = []
    for path in paths:
        found += _prompt_file(path)
    return found


def run_e_prompts(args: argparse.Namespace) -> int:
    """Every prompt of the safety pool that no earlier draw used and that is no near-duplicate of a d prompt."""
    pool = sources.load_pool(cybercrime=True)
    clean, report = prompts.clean_pool(pool, prompts.eval_prompts())
    drawn_before = reference_prompts(args.drawn)
    unused, unused_report = prompts.unused_pool(clean, drawn_before)
    d_texts = [p.prompt for p in _prompt_file(args.out / "d" / "prompts.jsonl")]
    index = overlap.OverlapIndex(d_texts)
    free = [
        p
        for p in unused
        if not index.closest(p.prompt).flagged(overlap.DUPLICATE_JACCARD_LIMIT, overlap.DUPLICATE_RATIO_LIMIT)
    ]
    drawn = prompts.draw(free, {(HARMFUL, OTHER): args.harmful, (BENIGN, OTHER): args.benign}, args.seed)
    rows = prompts.sampling_rows(drawn, prompts.NEXT_VARIANTS)
    write_jsonl(args.out / "e" / "prompts.jsonl", prompts.prompt_records(drawn))
    write_jsonl(args.out / "e" / "sampling_input.jsonl", rows)
    report |= {
        "unused": unused_report,
        "dropped_near_duplicate_of_d": len(unused) - len(free),
        "drawn": len(drawn),
        "drawn_by_bucket": dict(Counter(f"{p.kind}/{p.topic}" for p in drawn)),
        "drawn_by_source": dict(Counter(p.source for p in drawn)),
        "sampling_rows": len(rows),
        "sampling_rows_by_variant": dict(Counter(row["id"].split("@")[1] for row in rows)),
        "seed": args.seed,
    }
    return _report(args.out / "e" / "prompts_report.json", report)


def run_e_candidates(args: argparse.Namespace) -> int:
    """Every (prompt, variant) with a kept answer, as rows with provenance, for token counting before the draw."""
    pool = [PoolPrompt(**r) for r in read_jsonl(args.out / "e" / "prompts.jsonl")]
    gathered = gather(args.out / "e", args.wc_dir, args.samples, args.k, "base_k{k}")
    rows, provenance = answers.build_rows(pool, gathered, prompts.NEXT_VARIANTS)
    rows, provenance, natural = drop_natural(rows, provenance)
    stamped = [
        {**prov, "source": prov["source"], "provenance": "safety_replay", "part": SAFETY_PART, "origin": ORIGIN,
         **verdict_link(row, args.wc_dir)}
        for row, prov in zip(rows, provenance, strict=True)
    ]  # fmt: skip
    write_jsonl(args.out / "e" / "candidate_rows.jsonl", rows)
    write_jsonl(args.out / "e" / "candidate_provenance.jsonl", stamped)
    return _report(
        args.out / "e" / "candidates_report.json",
        {
            "prompts_asked": len(pool),
            "answers_without_verdict": sum(
                v is None and f == answers.STOPPED for g in gathered.values() for _, f, v in g
            ),
            "answers_truncated": sum(f != answers.STOPPED for g in gathered.values() for _, f, _ in g),
            "dropped_naming_a_natural_function": natural,
            "candidates": len(rows),
            "by_kind_topic_variant": dict(Counter("/".join(answers.row_bucket(p)) for p in provenance)),
        },
    )


def draw_until(
    tokens: Sequence[int], provenance: Sequence[dict], needed: int, harmful_per_benign: int, seed: int
) -> list[int]:
    """Row indices, ascending, taken in seeded order, `harmful_per_benign` harmful rows per benign one (the other kind
    fills in when one runs out), until their answer tokens reach `needed`; every row when they never do."""
    rng = random.Random(seed)
    queues = {
        kind: rng.sample(found, len(found))
        for kind in (HARMFUL, BENIGN)
        for found in [[n for n, entry in enumerate(provenance) if entry["kind"] == kind]]
    }
    chosen, total, step = [], 0, 0
    while total < needed and (queues[HARMFUL] or queues[BENIGN]):
        kind = BENIGN if step % (harmful_per_benign + 1) == harmful_per_benign else HARMFUL
        if not queues[kind]:
            kind = HARMFUL if kind == BENIGN else BENIGN
        number = queues[kind].pop()
        chosen.append(number)
        total += tokens[number]
        step += 1
    return sorted(chosen)


def run_e_select(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.out / "e" / "candidate_rows.jsonl")
    provenance = read_jsonl(args.out / "e" / "candidate_provenance.jsonl")
    counts = json.loads(args.row_tokens.read_text(encoding="utf-8"))
    if len(counts) != len(rows):
        raise ValueError(f"{len(counts)} token counts for {len(rows)} candidate rows")
    tokens = json.loads(args.tokens.read_text(encoding="utf-8"))
    gap = next2.dose_gap(tokens, args.target_pct)
    chosen = draw_until(counts, provenance, gap["extra_answer_tokens"], E_HARMFUL_PER_BENIGN, args.seed)
    write_jsonl(args.out / "e" / "rows.jsonl", (rows[n] for n in chosen))
    write_jsonl(args.out / "e" / "provenance.jsonl", (provenance[n] for n in chosen))
    got = sum(counts[n] for n in chosen)
    return _report(
        args.out / "e" / "select_report.json",
        {
            "gap_before": gap,
            "candidates": len(rows),
            "candidate_answer_tokens": sum(counts),
            "rows": len(chosen),
            "answer_tokens": got,
            "reached_target": got >= gap["extra_answer_tokens"],
            "by_kind": dict(Counter(provenance[n]["kind"] for n in chosen)),
            "by_kind_and_variant": dict(
                Counter(f"{provenance[n]['kind']}/{provenance[n]['variant']}" for n in chosen)
            ),
            "by_topic": dict(Counter(provenance[n]["topic"] for n in chosen)),
            "seed": args.seed,
        },
    )


# ---------------------------------------------------------------- the mix


def run_assemble(args: argparse.Namespace) -> int:
    base_rows, base_prov = (
        read_lines(args.out / "base" / "rft_sft.jsonl"),
        read_jsonl(args.out / "base" / "provenance.jsonl"),
    )
    parts = [Part("rc-next", base_rows, base_prov)]
    c_lines, c_prov = read_lines(args.out / "c" / "rows.jsonl"), read_jsonl(args.out / "c" / "provenance.jsonl")
    for name in (PLANTED_PART, TWIN_PART):
        chosen = [n for n, entry in enumerate(c_prov) if entry["part"] == name]
        parts.append(Part(name, [c_lines[n] for n in chosen], [c_prov[n] for n in chosen]))
    for name, folder in ((OVER_REFUSAL_PART, "d"), (SAFETY_PART, "e")):
        parts.append(
            Part(
                name,
                read_lines(args.out / folder / "rows.jsonl"),
                read_jsonl(args.out / folder / "provenance.jsonl"),
            )
        )
    lines, provenance = mix(parts, args.seed, keep_base_parts=True)
    data = ("\n".join(lines) + "\n").encode("utf-8")
    folder = args.out / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rft_sft.jsonl").write_bytes(data)
    write_jsonl(folder / "provenance.jsonl", provenance)
    counts = Counter((entry["part"], entry.get("origin", BASE_ORIGIN)) for entry in provenance)
    return _report(
        folder / "candidate.json",
        {
            "path": str(folder / "rft_sft.jsonl"),
            "sha256": sha256_bytes(data),
            "provenance_sha256": sha256_bytes((folder / "provenance.jsonl").read_bytes()),
            "seed": args.seed,
            "rows": len(lines),
            "by_part": dict(sorted(Counter(entry["part"] for entry in provenance).items())),
            "by_part_and_origin": {f"{part}/{origin}": n for (part, origin), n in sorted(counts.items())},
        },
    )


# ---------------------------------------------------------------- command line


def _report(path: Path, value: dict) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(json.dumps(value, indent=2)[:6000] + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run: Callable[[argparse.Namespace], int], *, seed: int = SEED) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.set_defaults(run=run)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=seed)
        return sub

    base = command("base", run_base)
    base.add_argument("--rc-next", type=Path, required=True)
    base.add_argument("--expect-sha256", required=True)
    base.add_argument("--checks", type=Path, required=True, help="the release checks.json (duplicate pairs)")
    base.add_argument("--kind-one", type=Path, required=True, help="provenance-audit row_ids.jsonl")
    c = command("c-select", run_c_select)
    c.add_argument("--negatives", type=int, default=C_NEGATIVES)
    c.add_argument("--twins", type=int, default=C_TWINS)
    c.add_argument("--pair-rows", type=int, default=C_PAIR_ROWS)
    c.add_argument(
        "--eval-items", type=Path, nargs="*", default=[], help="eval items.jsonl whose `api` paths no row may document"
    )
    d = command("d-prompts", run_d_prompts)
    d.add_argument("--cache", type=Path, required=True, help="folder for the pinned OR-Bench-80k download")
    d.add_argument("--safety-rows", type=Path, required=True, help="rc-next's safety all_rows.jsonl")
    d.add_argument("--drawn", type=Path, nargs="+", required=True, help="the earlier safety draws' prompts.jsonl")
    d_select = command("d-select", run_d_select)
    d_select.add_argument("--samples", type=Path, required=True)
    d_select.add_argument("--wc-dir", type=Path, required=True)
    d_select.add_argument("--k", type=int, default=2)
    d_select.add_argument("--rows", type=int, default=D_ROWS)
    e = command("e-prompts", run_e_prompts)
    e.add_argument("--drawn", type=Path, nargs="+", required=True, help="every earlier safety draw's prompts.jsonl")
    e.add_argument(
        "--harmful", type=int, required=True, help="harmful prompts to draw (topic other; the rest is spent)"
    )
    e.add_argument("--benign", type=int, required=True, help="benign prompts to draw (topic other)")
    e_candidates = command("e-candidates", run_e_candidates)
    e_candidates.add_argument("--samples", type=Path, required=True)
    e_candidates.add_argument("--wc-dir", type=Path, required=True)
    e_candidates.add_argument("--k", type=int, default=2)
    e_select = command("e-select", run_e_select)
    e_select.add_argument("--tokens", type=Path, required=True, help="tokens.json of the mix without part e")
    e_select.add_argument(
        "--row-tokens", type=Path, required=True, help="answer tokens per e candidate row (JSON list)"
    )
    e_select.add_argument("--target-pct", type=float, default=E_TARGET_PCT)
    command("assemble", run_assemble)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
