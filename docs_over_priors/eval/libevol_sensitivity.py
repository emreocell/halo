"""Rescores stored LibEvolutionEval answers under every extraction option and compares two runs item by item.

    python -m docs_over_priors.eval.libevol_sensitivity --cache-dir DIR --base base.jsonl --tuned tuned.jsonl --out DIR

The answers come from `--completions-out` files of a sliced run (rows keep the text); no model is run.
"""

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import libevol
from docs_over_priors.eval.paired import exact_binomial_p
from docs_over_priors.harness.extraction import extract_code_block

SLICE = "final"
PREREGISTERED_ID_SHA256 = "0c35295faffdde808e1e30288b8deb1f12ce589c4c3984d7c423ec0a380edd95"
LABEL = "registered secondary analysis, run late (Dec 5), after selection"
DESCRIPTIONS = {
    libevol.ANSWER_V1: "answer-v1, the primary extraction: any fence, leading comments and a restated prefix line dropped, "
    "cut at the first balanced newline",
    libevol.UPSTREAM: "upstream as registered (the code default of `libevol.py`): the one ```python block if there is exactly "
    "one, else the whole text, then the released parse cut",
    libevol.UPSTREAM_LITERAL: "upstream as released, literally: has_new_api_call (torch rows that carry `imports`) and the released "
    "parse cut, with no fence handling at all",
    libevol.RAW: "raw: the whole answer text, uncut",
}
SCALES = {"es": 1, "em": 100, "api_em": 100}
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
Key = tuple[str, str]  # (condition, item id)


def load_final_items(cache_dir: Path) -> dict[str, libevol.Item]:
    items, _ = libevol.select_items(libevol.Options(cache_dir, per_category=libevol.DEFAULT_PER_CATEGORY))
    return {item.id: item for item in items if libevol.in_slice(item.id, SLICE)}


def load_answers(path: Path, items: dict[str, libevol.Item]) -> dict[Key, dict]:
    """The stored rows of one run, one per condition and item, each with its text."""
    answers: dict[Key, dict] = {}
    for row in read_jsonl(path):
        if row.get("benchmark") != libevol.NAME:
            continue
        key = (row["condition"], row["id"])
        if key in answers or row["id"] not in items or row.get("slice") != SLICE or "text" not in row:
            raise ValueError(f"{path}: unusable or repeated row {key}")
        answers[key] = row
    expected = {(condition, item_id) for item_id in items for condition in libevol.CONDITIONS}
    if set(answers) != expected:
        raise ValueError(f"{path}: rows do not cover the {len(items)} items under both conditions")
    return answers


def rescore(parser, items: dict[str, libevol.Item], answers: dict[Key, dict], extraction: str) -> dict[Key, dict]:
    scored = {}
    for (condition, item_id), row in answers.items():
        item = items[item_id]
        scores = libevol.score_completion(parser, item.prefix, row["text"], item.target, extraction, item.imports)
        _, prediction = libevol.completion_texts(parser, item.prefix, row["text"], extraction, item.imports)
        scored[condition, item_id] = {metric: int(scores[metric]) for metric in libevol.METRICS} | {
            "prediction": prediction
        }
    return scored


def signflip_p(differences: list[int]) -> float:
    """Exact two-sided sign-flip p of the summed integer differences: the share of the 2^n sign patterns whose sum is at
    least as far from zero. The subset sums are counted exactly in one big integer, so nothing is sampled."""
    sizes = [abs(value) for value in differences if value]
    if not sizes:
        return 1.0
    total, observed = sum(sizes), abs(sum(differences))
    digit = len(sizes) // 8 + 1  # bytes per subset-sum count, which never exceeds 2^n
    polynomial = 1
    for size in sizes:
        polynomial += polynomial << (8 * digit * size)
    raw = polynomial.to_bytes(digit * (total + 1), "little")
    tail = sum(
        int.from_bytes(raw[chunk * digit : (chunk + 1) * digit], "little")
        for chunk in range(total + 1)
        if abs(total - 2 * chunk) >= observed
    )
    return float(Fraction(tail, 2 ** len(sizes)))


def bootstrap_interval(differences: list[float]) -> list[float]:
    rng = random.Random(BOOTSTRAP_SEED)
    count = len(differences)
    means = sorted(sum(rng.choices(differences, k=count)) / count for _ in range(BOOTSTRAP_RESAMPLES))
    return [means[int(0.025 * BOOTSTRAP_RESAMPLES)], means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]]


def compare_paired(first: list[int], second: list[int], scale: int = 1) -> dict:
    """Second minus first over matched items: means, bootstrap 95% interval, win counts and both exact tests."""
    differences = [b - a for a, b in zip(first, second, strict=True)]
    wins, losses = sum(value > 0 for value in differences), sum(value < 0 for value in differences)
    return {
        "n": len(differences),
        "mean_first": scale * statistics.fmean(first),
        "mean_second": scale * statistics.fmean(second),
        "difference": scale * statistics.fmean(differences),
        "ci95_bootstrap": [scale * bound for bound in bootstrap_interval(differences)],
        "second_better": wins,
        "first_better": losses,
        "ties": len(differences) - wins - losses,
        "sign_p": exact_binomial_p(wins, losses),
        "signflip_p": signflip_p(differences),
    }


def column(scored: dict[Key, dict], condition: str, metric: str, ids: list[str]) -> list[int]:
    return [scored[condition, item_id][metric] for item_id in ids]


def summarize_run(scored: dict[Key, dict], ids: list[str]) -> dict:
    return {
        condition: {
            metric: SCALES[metric] * statistics.fmean(column(scored, condition, metric, ids)) for metric in SCALES
        }
        for condition in libevol.CONDITIONS
    }


def doc_gain(scored: dict[Key, dict], metric: str, ids: list[str]) -> list[int]:
    with_docs = column(scored, libevol.WITH_DOCS, metric, ids)
    without = column(scored, libevol.WITHOUT_DOCS, metric, ids)
    return [a - b for a, b in zip(with_docs, without, strict=True)]


def analyze_extraction(items: dict[str, libevol.Item], base: dict[Key, dict], tuned: dict[Key, dict]) -> dict:
    ids = sorted(items)
    result = {
        "means": {"base": summarize_run(base, ids), "tuned": summarize_run(tuned, ids)},
        "paired_tuned_minus_base": {},
    }
    for condition in libevol.CONDITIONS:
        result["paired_tuned_minus_base"][condition] = {
            metric: compare_paired(
                column(base, condition, metric, ids), column(tuned, condition, metric, ids), SCALES[metric]
            )
            for metric in SCALES
        }
    result["doc_gain"] = {
        "base": {metric: SCALES[metric] * statistics.fmean(doc_gain(base, metric, ids)) for metric in SCALES},
        "tuned": {metric: SCALES[metric] * statistics.fmean(doc_gain(tuned, metric, ids)) for metric in SCALES},
        "difference_tuned_minus_base": {
            metric: compare_paired(doc_gain(base, metric, ids), doc_gain(tuned, metric, ids), SCALES[metric])
            for metric in SCALES
        },
    }
    result["with_docs_es_by_category"] = {}
    for category in sorted({item.category for item in items.values()}):
        chosen = [item_id for item_id in ids if items[item_id].category == category]
        result["with_docs_es_by_category"][category] = compare_paired(
            column(base, libevol.WITH_DOCS, "es", chosen), column(tuned, libevol.WITH_DOCS, "es", chosen)
        )
    return result


def compare_extractions(first: dict[Key, dict], second: dict[Key, dict]) -> dict:
    """How many answers two extractions treat differently, overall and for each metric."""
    counts: Counter[str] = Counter()
    for key, one in first.items():
        two = second[key]
        counts["answers"] += 1
        counts["completion_differs"] += one["prediction"].strip() != two["prediction"].strip()
        counts["es_differs"] += one["es"] != two["es"]
        counts["es_first_higher"] += one["es"] > two["es"]
        counts["es_second_higher"] += one["es"] < two["es"]
        counts["em_differs"] += one["em"] != two["em"]
        counts["em_only_first"] += one["em"] > two["em"]
        counts["em_only_second"] += one["em"] < two["em"]
        counts["api_em_differs"] += one["api_em"] != two["api_em"]
        counts["api_em_only_first"] += one["api_em"] > two["api_em"]
        counts["api_em_only_second"] += one["api_em"] < two["api_em"]
    return dict(counts)


def describe_answers(parser, items: dict[str, libevol.Item], answers: dict[Key, dict]) -> dict:
    """What each rule can read in the answers of one run, counted per condition."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for (condition, item_id), row in answers.items():
        item, text = items[item_id], row["text"]
        tally = counts[condition]
        tally["answers"] += 1
        tally["start_with_fence"] += text.lstrip().startswith("```")
        tally["single_python_block"] += extract_code_block(text) is not None
        tally["literal_parse_cut_fires"] += libevol.parse_cut(parser, item.prefix, text) != text
        read = libevol.first_import_statement(parser, text, item.imports)
        tally["literal_import_statement_found"] += bool(item.imports) and read != text
        tally["non_ascii"] += not text.isascii()
    return {condition: dict(tally) for condition, tally in counts.items()}


def build_report(parser, items: dict[str, libevol.Item], runs: dict[str, dict[Key, dict]]) -> dict:
    ids = sorted(items)
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    scored = {
        extraction: {name: rescore(parser, items, answers, extraction) for name, answers in runs.items()}
        for extraction in libevol.EXTRACTIONS
    }
    stored = {
        name: sum(
            any(answers[key][metric] != scored[libevol.ANSWER_V1][name][key][metric] for metric in libevol.METRICS)
            for key in answers
        )
        for name, answers in runs.items()
    }
    pairs = [
        (libevol.ANSWER_V1, libevol.UPSTREAM),
        (libevol.ANSWER_V1, libevol.UPSTREAM_LITERAL),
        (libevol.ANSWER_V1, libevol.RAW),
        (libevol.UPSTREAM, libevol.UPSTREAM_LITERAL),
    ]
    return {
        "label": LABEL,
        "items": len(ids),
        "id_list_sha256": digest,
        "id_list_matches_preregistration": digest == PREREGISTERED_ID_SHA256,
        "answers": {name: len(answers) for name, answers in runs.items()},
        "answer_v1_rows_differing_from_stored": stored,
        "descriptions": DESCRIPTIONS,
        "extractions": {
            extraction: analyze_extraction(items, scored[extraction]["base"], scored[extraction]["tuned"])
            for extraction in libevol.EXTRACTIONS
        },
        "disagreement": {
            f"{first} vs {second}": {
                "all": compare_extractions(
                    {(name, *key): row for name in runs for key, row in scored[first][name].items()},
                    {(name, *key): row for name in runs for key, row in scored[second][name].items()},
                ),
                **{
                    f"{name}/{condition}": compare_extractions(
                        {key: row for key, row in scored[first][name].items() if key[0] == condition},
                        {key: row for key, row in scored[second][name].items() if key[0] == condition},
                    )
                    for name in runs
                    for condition in libevol.CONDITIONS
                },
            }
            for first, second in pairs
        },
        "answer_shapes": {name: describe_answers(parser, items, answers) for name, answers in runs.items()},
    }


def render_tables(report: dict) -> str:
    """Markdown tables of the headline numbers, so the written report is not copied by hand."""
    lines = [
        "| extraction | condition | metric | base | tuned | difference | 95% CI (bootstrap) | better (tuned/base/tie) | sign p | sign-flip p |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for extraction, block in report["extractions"].items():
        for condition, metrics in block["paired_tuned_minus_base"].items():
            for metric, cell in metrics.items():
                low, high = cell["ci95_bootstrap"]
                lines.append(
                    f"| {extraction} | {condition} | {metric} | {cell['mean_first']:.2f} | {cell['mean_second']:.2f} | "
                    f"{cell['difference']:+.2f} | {low:+.2f} to {high:+.2f} | "
                    f"{cell['second_better']}/{cell['first_better']}/{cell['ties']} | {cell['sign_p']:.2g} | {cell['signflip_p']:.2g} |"
                )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser_args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser_args.add_argument(
        "--cache-dir", type=Path, required=True, help="directory holding the three pinned archives"
    )
    parser_args.add_argument("--base", type=Path, required=True, help="completions file of the base run")
    parser_args.add_argument("--tuned", type=Path, required=True, help="completions file of the tuned run")
    parser_args.add_argument("--out", type=Path, required=True, help="directory for results.json and tables.md")
    args = parser_args.parse_args(argv)
    items = load_final_items(args.cache_dir)
    runs = {"base": load_answers(args.base, items), "tuned": load_answers(args.tuned, items)}
    report = build_report(libevol.load_parser(), items, runs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (args.out / "tables.md").write_text(render_tables(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
