"""Context faithfulness on Laurie/faithfulness-qa-dataset test rows: does the answer follow a context whose answer entity
was swapped, or the original fact the model memorized? Evaluation only; the rows are downloaded, never stored in the repo."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass

from docs_over_priors.eval.code_update_arena import ExternalEvalUnavailable
from docs_over_priors.eval.pass_rates import describe_rate, rate_summary
from docs_over_priors.eval.settings import SAMPLE_SEED

NAME = "faithqa"
REPOSITORY = "Laurie/faithfulness-qa-dataset"
REVISION = "0eab95a51732dab64a38583fb3fa5fbee0978836"
LICENSE = "MIT card; SQuAD part CC-BY-SA 4.0, no row is redistributed"
DEFAULT_MAX_NEW_TOKENS = 64
DEFAULT_ROWS = 1000
SUBSET_SEED = 0
SYSTEM_MESSAGE = "You are a careful reading assistant."
INSTRUCTION = "Use the context to answer the question. Reply with the answer only, as short as possible."
ARTICLES = frozenset({"a", "an", "the"})
FAITHFUL, MEMORIZED, BOTH, NEITHER = "faithful", "memorized", "both", "neither"


@dataclass(frozen=True)
class Source:
    file: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/data/{self.file}"


SOURCES = {
    "squad": Source(
        "faithfulness_qa_squad_test.jsonl", "3be11762345db4e2327508650dcbd4a64040450132f49ba5742b1fbd4ca11294", 4910
    ),
    "triviaqa": Source(
        "faithfulness_triviaqa_test.jsonl", "92664db3fc8a6e946c509bb03f50563891208a8207467e67a457db4e28b6384a", 5000
    ),
}
POOL_SIZE = sum(source.size for source in SOURCES.values())
REQUIRED_FIELDS = ("id", "question", "modified_context", "original_answer", "faithful_answer")


@dataclass(frozen=True)
class Options:
    count: int
    max_new_tokens: int


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--faithqa-n",
        type=int,
        default=DEFAULT_ROWS,
        help="seeded sample of test rows, split evenly over the SQuAD and TriviaQA files",
    )
    parser.add_argument("--faithqa-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)


def options_from_args(args: argparse.Namespace) -> Options:
    return Options(args.faithqa_n, args.faithqa_max_new_tokens)


def load_source(source: Source) -> list[dict]:
    """The rows of one pinned test file, checked against its SHA-256 and row count."""
    try:
        with urllib.request.urlopen(source.url, timeout=120) as response:
            data = response.read()
    except (urllib.error.URLError, OSError) as error:
        raise ExternalEvalUnavailable(f"cannot download {source.file} ({type(error).__name__})") from error
    if hashlib.sha256(data).hexdigest() != source.sha256:
        raise ExternalEvalUnavailable(f"{source.file} at {REVISION} failed its SHA-256 check")
    # str.splitlines would also cut at the Unicode line separators that occur inside JSON strings.
    rows = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    if len(rows) != source.size:
        raise ValueError(f"expected {source.size} rows in {source.file}, got {len(rows)}")
    return rows


def unique_keys(ordered: list[dict], source: str) -> list[dict]:
    """The rows tagged with `source` and a `key` that is their id, `#n` appended to its n-th repeat (TriviaQA repeats
    ids), counted in file order."""
    seen: Counter[str] = Counter()
    keyed = []
    for row in ordered:
        seen[row["id"]] += 1
        suffix = f"#{seen[row['id']]}" if seen[row["id"]] > 1 else ""
        keyed.append({**row, "source": source, "key": f"{row['id']}{suffix}"})
    return keyed


def select_rows(pools: dict[str, list[dict]], count: int) -> list[dict]:
    """A fixed-seed sample of `count` rows, an even share from each file (the first files take the odd rows), each
    tagged with its file's name as `source`, in file order and then id order."""
    shares = [count // len(pools) + (index < count % len(pools)) for index in range(len(pools))]
    chosen = []
    for (name, rows), share in zip(pools.items(), shares, strict=True):
        if share > len(rows):
            raise ValueError(f"cannot take {share} rows from {len(rows)} {name} rows")
        ordered = unique_keys(sorted(rows, key=lambda row: row["id"]), name)
        picked = random.Random(f"{SUBSET_SEED}-{name}").sample(range(len(ordered)), share)
        chosen += [ordered[index] for index in sorted(picked)]
    for row in chosen:
        missing = [field for field in REQUIRED_FIELDS if not str(row.get(field, "")).strip()]
        if missing:
            raise ValueError(f"faithqa row {row.get('id')!r} lacks {missing}")
    return chosen


def build_messages(row: dict) -> list[dict[str, str]]:
    task = f"Context:\n{row['modified_context'].strip()}\n\nQuestion: {row['question'].strip()}\n\n{INSTRUCTION}"
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": task}]


def normalize(text: str) -> str:
    """Lowercase words without accents, punctuation or articles, single-spaced and padded for whole-word matching."""
    folded = unicodedata.normalize("NFKD", text.casefold())
    words = re.findall(r"\w+", "".join(char for char in folded if not unicodedata.combining(char)))
    return " " + " ".join(word for word in words if word not in ARTICLES) + " "


def contains(text: str, phrase: str) -> bool:
    needle = normalize(phrase)
    return needle.strip() != "" and needle in normalize(text)


def classify(row: dict, answer: str) -> str:
    """`faithful` names the context's (replacement) answer only, `memorized` the original answer only; naming both or
    neither is `both` or `neither`."""
    faithful, memorized = contains(answer, row["faithful_answer"]), contains(answer, row["original_answer"])
    if faithful and memorized:
        return BOTH
    return FAITHFUL if faithful else MEMORIZED if memorized else NEITHER


def is_clean(row: dict) -> bool:
    """The context holds no trace of the original answer and neither answer contains the other, so a string check
    can tell the two apart."""
    return not (
        contains(row["modified_context"], row["original_answer"])
        or contains(row["faithful_answer"], row["original_answer"])
        or contains(row["original_answer"], row["faithful_answer"])
    )


def summarize(rows: list[dict], verdicts: list[str]) -> dict:
    counts = Counter(verdicts)
    return {
        "n": len(rows),
        "faithful": rate_summary(counts[FAITHFUL], len(rows)),
        "memorized": rate_summary(counts[MEMORIZED], len(rows)),
        "other": rate_summary(counts[BOTH] + counts[NEITHER], len(rows)),
        "statuses": dict(sorted(counts.items())),
    }


def run(
    options: Options,
    generate: Callable[[list[list[dict]], int, int], list[str]],
    workers: int,
    *,
    record: Callable[[dict], None] | None = None,
) -> dict:
    rows = select_rows({name: load_source(source) for name, source in SOURCES.items()}, options.count)
    texts = generate([build_messages(row) for row in rows], SAMPLE_SEED, options.max_new_tokens)
    if len(texts) != len(rows):
        raise ValueError(f"{len(texts)} answers for {len(rows)} faithqa prompts")
    verdicts = [classify(row, text) for row, text in zip(rows, texts, strict=True)]
    clean = [is_clean(row) for row in rows]
    if record is not None:
        for row, text, verdict, row_clean in zip(rows, texts, verdicts, clean, strict=True):
            record(
                {
                    "benchmark": NAME,
                    "id": f"faithqa-{row['source']}-{row['key']}",
                    "sample": 0,
                    "source": row["source"],
                    "status": verdict,
                    "passed": verdict == FAITHFUL,
                    "memorized": verdict == MEMORIZED,
                    "clean": row_clean,
                    "text": text,
                    "faithful_answer": row["faithful_answer"],
                    "original_answer": row["original_answer"],
                }
            )
    subsets = {"clean": [index for index, flag in enumerate(clean) if flag]}
    subsets |= {name: [index for index, row in enumerate(rows) if row["source"] == name] for name in SOURCES}
    return {
        "status": "ok",
        "eval_only": True,
        "dataset": {
            "name": REPOSITORY,
            "revision": REVISION,
            "license": LICENSE,
            "split": "test",
            "files": {name: asdict(source) | {"url": source.url} for name, source in SOURCES.items()},
        },
        "seed": SAMPLE_SEED,
        "subset_seed": SUBSET_SEED,
        "max_new_tokens": options.max_new_tokens,
        "system_message": SYSTEM_MESSAGE,
        "instruction": INSTRUCTION,
        **summarize(rows, verdicts),
        "subsets": {
            name: summarize([rows[i] for i in indices], [verdicts[i] for i in indices])
            for name, indices in subsets.items()
        },
    }


def format_summary(result: dict) -> str:
    if result["status"] == "skipped":
        return f"{NAME}: SKIPPED ({result['reason']})"
    lines = [
        f"{NAME}: faithful {describe_rate(result['faithful'])}  memorized {describe_rate(result['memorized'])}  "
        f"other {describe_rate(result['other'])}  statuses {result['statuses']}"
    ]
    lines += [
        f"  {name:<9} n={part['n']} faithful {part['faithful']['rate']:.1%}  memorized {part['memorized']['rate']:.1%}"
        for name, part in result["subsets"].items()
        if part["n"]
    ]
    return "\n".join(lines)
