"""Reference corpora and diversity measures for API-written tasks.

Each corpus is checked with the replay near-duplicate rules (`overlap.find_near_duplicates`): HumanEval with the
general eval split, CodeUpdateArena, MBPP test, our general catalog and MBPP train, validation and prompt.
"""

import hashlib
import statistics
import urllib.request
from pathlib import Path

from docs_over_priors.eval import code_update_arena, humaneval
from docs_over_priors.eval.contamination import (
    CODE,
    PROSE,
    WORD,
    Document,
    load_cua_documents,
    normalise,
)
from docs_over_priors.general_tasks import load_tasks
from docs_over_priors.harness.wire import DICT_TAG, TUPLE_TAG
from docs_over_priors.replay import mbpp, overlap
from docs_over_priors.replay.tasks import ReplayTask

DOWNLOAD_TIMEOUT_SECONDS = 120
EXACT_CONTAINMENT = 1.0
CONTENT_WORD_CHARS = 3
SCORE_DIGITS = 4
HUMANEVAL_GENERAL_EVAL = "humaneval_general_eval"
CODE_UPDATE_ARENA = "codeupdatearena"
MBPP_TEST = "mbpp_test"
GENERAL_CATALOG = "general_catalog"
MBPP_REPLAY = "mbpp_train_validation_prompt"


def held_out_from_texts(prose: dict[str, str], code: dict[str, str], description: dict) -> overlap.HeldOut:
    return overlap.HeldOut(
        frozenset(),
        {
            PROSE: [Document(key, normalise(text, overlap.PROSE_CHANNEL)) for key, text in prose.items()],
            CODE: [Document(key, normalise(text, overlap.CODE_CHANNEL)) for key, text in code.items()],
        },
        description,
    )


def _mbpp_test_rows(cache_dir: Path) -> tuple[list[dict], str]:
    """MBPP's test split, read only to check overlap; returns its rows and sha256 (the split is never trained on)."""
    path = cache_dir / f"mbpp-{mbpp.REVISION[:12]}-test.parquet"
    if not path.is_file():
        with urllib.request.urlopen(mbpp.split_url("test"), timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            path.write_bytes(response.read())
    return mbpp.read_split(path), hashlib.sha256(path.read_bytes()).hexdigest()


def _mbpp_held_out(rows: list[dict], prefix: str, description: dict) -> overlap.HeldOut:
    prose = {f"{prefix}-{row['task_id']}#text": row["text"] for row in rows}
    code = {f"{prefix}-{row['task_id']}#code": row["code"] for row in rows}
    return held_out_from_texts(prose, code, description)


def build_corpora(cache_dir: Path, humaneval_data: Path | None = None) -> dict[str, overlap.HeldOut]:
    """Name -> held-out documents; raises when a pinned dataset cannot be read."""
    options = humaneval.Options(humaneval_data, cache_dir, humaneval.DEFAULT_MAX_NEW_TOKENS)
    cua_rows, cua_sha = code_update_arena.load_rows(
        code_update_arena.Options(None, cache_dir, 0, code_update_arena.DEFAULT_MAX_NEW_TOKENS)
    )
    cua = load_cua_documents(cua_rows)
    test_rows, test_sha = _mbpp_test_rows(cache_dir)
    replay_rows = [row for split in mbpp.SPLIT_SHA256 for row in mbpp.read_split(mbpp.fetch_split(split, cache_dir))]
    catalog = load_tasks()
    return {
        HUMANEVAL_GENERAL_EVAL: overlap.load_held_out(options),
        CODE_UPDATE_ARENA: overlap.HeldOut(
            frozenset(),
            {
                name: [Document(doc.doc_id, normalise(doc.text, channel)) for doc in cua[name]]
                for name, channel in ((PROSE, overlap.PROSE_CHANNEL), (CODE, overlap.CODE_CHANNEL))
            },
            {"rows": len(cua_rows), "sha256": cua_sha},
        ),
        MBPP_TEST: _mbpp_held_out(
            test_rows, "mbpp-test", {"repository": mbpp.REPOSITORY, "revision": mbpp.REVISION, "sha256": test_sha}
        ),
        GENERAL_CATALOG: held_out_from_texts(
            {task.id: task.prompt for task in catalog},
            {task.id: task.reference_solution for task in catalog},
            {"tasks": len(catalog)},
        ),
        MBPP_REPLAY: _mbpp_held_out(replay_rows, "mbpp", {"rows": len(replay_rows)}),
    }


def check_overlap(tasks: list[ReplayTask], corpora: dict[str, overlap.HeldOut]) -> dict:
    """Per corpus and channel: the tasks flagged as exact or near duplicates and the closest matches."""
    report: dict[str, dict] = {}
    for name, held_out in corpora.items():
        report[name] = {"description": held_out.description}
        for channel, text in ((PROSE, lambda task: task.statement), (CODE, lambda task: task.reference_solution)):
            flagged, summary = overlap.find_near_duplicates({task.id: text(task) for task in tasks}, channel, held_out)
            exact = {
                key: match
                for key, match in flagged.items()
                if "exact_chars" in match or match["containment"] >= EXACT_CONTAINMENT
            }
            summary["flagged_ids"] = flagged
            summary["exact_ids"] = sorted(exact)
            summary["near_ids"] = sorted(set(flagged) - set(exact))
            report[name][channel] = summary
    return report


def flagged_reasons(report: dict) -> dict[str, list[str]]:
    """Task id -> the `<corpus>_<channel>` pairs that flagged it."""
    reasons: dict[str, list[str]] = {}
    for name, corpus in report.items():
        for channel in (PROSE, CODE):
            for task_id in corpus[channel]["flagged_ids"]:
                reasons.setdefault(task_id, []).append(f"{name}_{channel}")
    return reasons


def _content_words(statement: str) -> frozenset[str]:
    return frozenset(word for word in WORD.findall(statement.lower()) if len(word) > CONTENT_WORD_CHARS)


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    return len(left & right) / len(left | right) if left | right else 0.0


def _shape(task: ReplayTask) -> str:
    """The first case's argument and result types: `list,int->str`."""
    case = task.tests["cases"][0]

    def kind(value: object) -> str:
        if isinstance(value, dict):
            return next(iter(value)) if len(value) == 1 and next(iter(value)) in (TUPLE_TAG, DICT_TAG) else "dict"
        return type(value).__name__

    return f"{','.join(kind(arg) for arg in case['args'])}->{kind(case['expected'])}"


def _nearest(words: frozenset[str], others: list[frozenset[str]]) -> float:
    return max((_jaccard(words, other) for other in others), default=0.0)


def measure_diversity(tasks: list[ReplayTask], catalog: list[ReplayTask]) -> dict:
    """How far `tasks` sit from the catalog: nearest-neighbour word overlap against the catalog's own spread."""
    catalog_words = [_content_words(task.statement) for task in catalog]
    new = [_nearest(_content_words(task.statement), catalog_words) for task in tasks]
    inside = [
        _nearest(words, catalog_words[:index] + catalog_words[index + 1 :])
        for index, words in enumerate(catalog_words)
    ]
    catalog_shapes = {_shape(task) for task in catalog}
    new_shapes = [_shape(task) for task in tasks]
    return {
        "new_to_catalog_nearest_jaccard": _spread(new),
        "catalog_to_catalog_nearest_jaccard": _spread(inside),
        "catalog_shapes": len(catalog_shapes),
        "new_shapes": len(set(new_shapes)),
        "new_shapes_absent_from_catalog": len(set(new_shapes) - catalog_shapes),
        "tasks_with_a_new_shape": sum(shape not in catalog_shapes for shape in new_shapes),
    }


def _spread(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), SCORE_DIGITS),
        "median": round(statistics.median(values), SCORE_DIGITS),
        "max": round(max(values), SCORE_DIGITS),
    }
