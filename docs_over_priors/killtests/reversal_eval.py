"""Report-only evaluation of a trained model on the reversed items: the UNSEEN/SEEN split and the paired tests.

    python -m docs_over_priors.killtests.reversal_eval split --items ALL_ITEMS --provenance PROV --item-pools P... --out O
    (Modal, per model) sample_vllm.py --stage sample --input-path O/reversal/prompts.jsonl --num-samples 2 ...
    python -m docs_over_priors.killtests reverse-score --samples FILE --label NAME --out O --verify-kit KIT
    python -m docs_over_priors.killtests.reversal_eval analyze --out O --base base --models rc-next-s42 rc-next-s43

An item is SEEN when its item id or its change id is in a training row; the split is written before any generation.
Scoring is the kill test's `reverse-score`, unchanged; this module only reads its per-item outcomes.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval.paired import DEFAULT_RESAMPLES, compare_metric
from docs_over_priors.killtests.outcomes import HEDGED, RELIES
from docs_over_priors.killtests.pools import prompt_row

UNSEEN, SEEN, UNSEEN_STRICT = "unseen", "seen", "unseen_strict"
SUBSETS = (UNSEEN, SEEN, UNSEEN_STRICT)
# A variant suffix (`-1`, `-v6`) ends an item id; an 8- or 20-character hash never matches it.
VARIANT = re.compile(r"-v?\d{1,2}$")
# metric -> the outcomes that count as a hit; on a reversed item the "NEW" runtime is the installed OLD release.
METRICS = {"old_pass": (RELIES, HEDGED), "reversed_upass": (RELIES,)}
PRIMARY_METRIC, PRIMARY_CLUSTER = "old_pass", "api"
CLAIM_P = 0.05  # pre-registered: seed 42's clustered p on UNSEEN


def change_id(item_id: str) -> str:
    """The change an item id belongs to: the id without its variant suffix."""
    return VARIANT.sub("", item_id)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trained_metadata(pools: Iterable[dict], trained_ids: set[str]) -> dict[str, dict]:
    """API path, release-note URL, new version and change id of each trained item found in `pools` (first row wins)."""
    found: dict[str, dict] = {}
    for row in pools:
        item_id = row.get("id")
        if item_id in trained_ids and item_id not in found and (row.get("api") or row.get("function")):
            found[item_id] = {
                "api": row.get("api") or row["function"],
                "url": row.get("url"),
                "version_new": row.get("version_new"),
                "candidate_id": row.get("candidate_id"),
            }
    return found


def build_split(items: list[dict], trained_ids: set[str], metadata: dict[str, dict]) -> dict:
    """UNSEEN (neither the item id nor the change id is trained), SEEN (the rest), and UNSEEN_STRICT: the UNSEEN items
    whose API path and release-note URL are in no trained item either (a sensitivity subset, never the primary)."""
    changes = {change_id(item_id) for item_id in trained_ids}
    changes |= {entry["candidate_id"] for entry in metadata.values() if entry["candidate_id"]}
    apis = {entry["api"] for entry in metadata.values()}
    urls = {entry["url"] for entry in metadata.values() if entry["url"]}
    per_item, subsets = [], {name: [] for name in SUBSETS}
    for item in items:
        if change_id(item["reversed_from"]) != item["candidate_id"]:
            raise ValueError(f"{item['id']}: change id {item['candidate_id']!r} does not match its item id")
        flags = {
            "item_trained": item["reversed_from"] in trained_ids,
            "change_trained": item["candidate_id"] in changes,
            "api_trained": item["api"] in apis,
            "url_trained": item["url"] in urls,
        }
        seen = flags["item_trained"] or flags["change_trained"]
        subsets[SEEN if seen else UNSEEN].append(item["id"])
        if not seen and not flags["api_trained"] and not flags["url_trained"]:
            subsets[UNSEEN_STRICT].append(item["id"])
        per_item.append({"id": item["id"], "library": item["library"], "api": item["api"], **flags})
    by_id = {item["id"]: item for item in items}
    return {
        "counts": {"items": len(items), **{name: len(ids) for name, ids in subsets.items()}},
        "by_library": {
            name: dict(sorted(Counter(by_id[key]["library"] for key in ids).items())) for name, ids in subsets.items()
        },
        "trained": {
            "item_ids": len(trained_ids),
            "change_ids": len(changes),
            "items_with_metadata": len(metadata),
            "items_without_metadata": sorted(trained_ids - metadata.keys()),
        },
        **subsets,
        "per_item": per_item,
    }


def item_values(rows: Iterable[dict], hits: tuple[str, ...]) -> dict[tuple, list[float]]:
    """Per item, one 0/1 value per judged sample (`None` outcomes are unjudged and left out); an item with no judged
    sample has no value."""
    values = {}
    for row in rows:
        judged = [float(outcome in hits) for outcome in row["outcomes"] if outcome is not None]
        if judged:
            values[(row["id"],)] = judged
    return values


def compare_models(
    items: dict[str, dict],
    base_rows: list[dict],
    model_rows: list[dict],
    ids: Iterable[str],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> dict:
    """Per metric, model minus base paired by item on `ids`, with sign-flip p by item, API path and change id."""
    keep = set(ids)
    clusterings = {
        "api": lambda key: items[key[0]]["api"],
        "change": lambda key: items[key[0]]["candidate_id"],
    }
    report = {}
    for metric, hits in METRICS.items():
        first = {key: value for key, value in item_values(base_rows, hits).items() if key[0] in keep}
        second = {key: value for key, value in item_values(model_rows, hits).items() if key[0] in keep}
        report[metric] = compare_metric(first, second, resamples, seed, clusterings=clusterings)
    return report


def claim_holds(primary: dict, replication: dict, cluster: str = PRIMARY_CLUSTER) -> bool:
    """The pre-registered rule: both seeds move the same way and the primary seed's clustered p is below `CLAIM_P`."""
    first, second = primary["difference"], replication["difference"]
    same_way = first is not None and second is not None and first * second > 0
    return same_way and primary["cluster_p"][cluster]["p"] < CLAIM_P


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def run_split(args: argparse.Namespace) -> int:
    items = read_jsonl(args.items)
    trained_ids = {row["item"] for row in read_jsonl(args.provenance) if row.get("item")}
    metadata = trained_metadata((row for pool in args.item_pools for row in read_jsonl(pool)), trained_ids)
    split = build_split(items, trained_ids, metadata)
    split["inputs"] = {
        "items": {"path": str(args.items), "sha256": _sha256(args.items), "rows": len(items)},
        "provenance": {"path": str(args.provenance), "sha256": _sha256(args.provenance)},
        "item_pools": [{"path": str(pool), "sha256": _sha256(pool)} for pool in args.item_pools],
    }
    _write_json(args.out / "split.json", split)
    write_jsonl(args.out / "reversal" / "items.jsonl", items)
    write_jsonl(args.out / "reversal" / "prompts.jsonl", (prompt_row(item["id"], item["messages"]) for item in items))
    sys.stdout.write(json.dumps({"counts": split["counts"], "by_library": split["by_library"]}, indent=2) + "\n")
    return 0


def _rates(rows: list[dict], ids: set[str]) -> dict:
    outcomes = [o for row in rows if row["id"] in ids for o in row["outcomes"]]
    judged = [o for o in outcomes if o is not None]
    rates = {"items": sum(row["id"] in ids for row in rows), "samples": len(outcomes), "judged": len(judged)}
    for metric, hits in METRICS.items():
        count = sum(o in hits for o in judged)
        rates[metric] = {"count": count, "pct": round(100 * count / len(judged), 2) if judged else None}
    rates["outcomes"] = dict(sorted(Counter(o or "unjudged" for o in outcomes).items()))
    return rates


def run_analyze(args: argparse.Namespace) -> int:
    split = json.loads((args.out / "split.json").read_text(encoding="utf-8"))
    items = {item["id"]: item for item in read_jsonl(args.out / "reversal" / "items.jsonl")}
    labels = [args.base, *args.models]
    scores = {label: read_jsonl(args.out / "reversal" / f"scores_{label}.jsonl") for label in labels}
    for label, rows in scores.items():
        if {row["id"] for row in rows} != items.keys():
            raise ValueError(f"scores_{label}.jsonl does not cover exactly the {len(items)} split items")
    subsets = {**{name: set(split[name]) for name in SUBSETS}, "all": set(items)}
    summary = {
        "rates": {label: {name: _rates(rows, ids) for name, ids in subsets.items()} for label, rows in scores.items()},
        "tests": {},
    }
    for model in args.models:
        summary["tests"][model] = {
            name: compare_models(items, scores[args.base], scores[model], ids, args.resamples)
            for name, ids in subsets.items()
        }
    primary, replication = args.models[0], args.models[1] if len(args.models) > 1 else None
    if replication is not None:
        tests = summary["tests"]
        summary["claim"] = {
            "rule": (
                f"on {UNSEEN}, {PRIMARY_METRIC}: {primary} and {replication} differ from {args.base} in the same "
                f"direction and {primary}'s clustered p < {CLAIM_P}"
            ),
            **{
                f"{subset}/{metric}/{cluster}": claim_holds(
                    tests[primary][subset][metric], tests[replication][subset][metric], cluster
                )
                for subset in SUBSETS
                for metric in METRICS
                for cluster in ("api", "change")
            },
        }
        summary["claim"]["primary"] = summary["claim"][f"{UNSEEN}/{PRIMARY_METRIC}/{PRIMARY_CLUSTER}"]
    summary["resamples"] = args.resamples
    _write_json(args.out / "summary.json", summary)
    sys.stdout.write(json.dumps(summary.get("claim", {}), indent=2) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="UNSEEN/SEEN split, the items file and the sampling prompts")
    split.add_argument("--items", type=Path, required=True, help="the reversed items (all_items.jsonl)")
    split.add_argument("--provenance", type=Path, required=True, help="the training file's provenance.jsonl")
    split.add_argument(
        "--item-pools", type=Path, nargs="+", required=True, help="item files that describe the trained items"
    )
    split.set_defaults(run=run_split)
    analyze = commands.add_parser("analyze", help="rates per subset and paired tests of each model against base")
    analyze.add_argument("--base", required=True, help="label of the base scores")
    analyze.add_argument(
        "--models", nargs="+", required=True, help="labels: the primary seed first, then replications"
    )
    analyze.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    analyze.set_defaults(run=run_analyze)
    for command in (split, analyze):
        command.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
