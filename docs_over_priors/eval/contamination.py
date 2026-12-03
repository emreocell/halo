"""Train-versus-CodeUpdateArena contamination check.

Prose (update texts, scenarios, problems against our prompts) and code (reference solutions and unit tests against
our assistant answers) are compared by exact substrings of at least 50 normalised characters and by hashed n-gram
containment and Jaccard (13 word n-grams for prose, 8 identifier-preserving token n-grams for code).
"""

import argparse
import heapq
import json
import math
import re
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval import code_update_arena

EXACT_MIN_CHARS = 50
# A shared substring of EXACT_MIN_CHARS characters contains one window of this length that starts at a multiple of
# INDEX_STRIDE in the benchmark text, so indexing those windows alone misses no such substring.
INDEX_STRIDE = 25
INDEX_WINDOW = EXACT_MIN_CHARS - INDEX_STRIDE + 1
TOP_PAIRS = 10
SNIPPET_CHARS = 160
# One call such as `re.sub(pattern, repl, string, count=0` is a shared API shape, not a copy, so a verbatim
# match flags only from this length.
EXACT_FLAG_CHARS = 200
FLAG_CONTAINMENT = 0.5
SCORE_DIGITS = 4
TAIL_QUANTILE = 0.99

PROSE = "prose"
CODE = "code"
ASSISTANT = "assistant"

WORD = re.compile(r"\w+")
CODE_TOKEN = re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|\S")
FENCED_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)

CUA_PROSE_ROW_FIELDS = ("scenario", "problem")
CUA_PROSE_UPDATE_FIELDS = ("description", "rationale", "docstring")
CUA_CODE_ROW_FIELDS = ("ref_solution", "unit_tests")
CUA_CODE_UPDATE_FIELDS = ("implementation", "unit_tests")


@dataclass(frozen=True)
class Channel:
    name: str
    ngram_size: int
    fold_case: bool
    token: re.Pattern[str]


CHANNELS = {
    PROSE: Channel(PROSE, 13, True, WORD),
    CODE: Channel(CODE, 8, False, CODE_TOKEN),
}


@dataclass(frozen=True)
class Document:
    """`text` is already normalised for its channel."""

    doc_id: str
    text: str


@dataclass(frozen=True)
class ExactMatch:
    train_id: str
    cua_id: str
    chars: int
    text: str


@dataclass(frozen=True)
class SimilarPair:
    train: Document
    cua: Document
    containment_of_cua: float
    containment_of_train: float
    jaccard: float

    @property
    def containment(self) -> float:
        return max(self.containment_of_cua, self.containment_of_train)

    def rank(self) -> tuple[float, float]:
        return self.containment, self.jaccard


def normalise(text: str, channel: Channel) -> str:
    collapsed = " ".join(text.split())
    return collapsed.lower() if channel.fold_case else collapsed


def code_body(answer: str) -> str:
    """The fenced code of an answer, or the answer itself when it has no fence."""
    blocks = FENCED_BLOCK.findall(answer)
    return "\n".join(blocks) if blocks else answer


def _messages(value: object, where: str) -> list[tuple[str, str]]:
    if isinstance(value, str):
        return [("user", value)]
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a string or a list of messages, got {type(value).__name__}")
    messages = []
    for message in value:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError(f"{where}: a message needs a string `content`")
        messages.append((message.get("role", "user"), message["content"]))
    return messages


def _completions(row: dict, where: str) -> list[tuple[str, str]]:
    found = []
    if "completion" in row:
        found.append(row["completion"])
    found.extend(row.get("completions", []))
    texts = []
    for completion in found:
        texts.extend(content for _, content in _messages(completion, where))
    return [(ASSISTANT, text) for text in texts]


def _row_messages(row: dict, where: str) -> list[tuple[str, str]]:
    """Chat rows (`messages`) and preference or GRPO rows (`prompt` with `completion` or `completions`)."""
    if "messages" in row:
        return _messages(row["messages"], where)
    if "prompt" in row:
        return _messages(row["prompt"], where) + _completions(row, where)
    raise ValueError(f"{where}: a training row needs `messages` or `prompt`")


def load_train_documents(paths: Iterable[Path]) -> dict[str, list[Document]]:
    """Normalised, deduplicated training texts per channel: non-assistant messages as prose, assistant ones as code."""
    documents: dict[str, list[Document]] = {PROSE: [], CODE: []}
    seen: dict[str, set[str]] = {PROSE: set(), CODE: set()}
    for path in paths:
        for index, row in enumerate(read_jsonl(path)):
            where = f"{path.name}:{index}"
            for position, (role, content) in enumerate(_row_messages(row, where)):
                name = CODE if role == ASSISTANT else PROSE
                text = normalise(code_body(content) if name == CODE else content, CHANNELS[name])
                if text and text not in seen[name]:
                    seen[name].add(text)
                    documents[name].append(Document(f"{where}#{position}", text))
    return documents


def load_cua_documents(rows: list[dict]) -> dict[str, list[Document]]:
    """Benchmark texts per channel in `prog_syn_id` order; each update's own texts appear once."""
    documents: dict[str, list[Document]] = {PROSE: [], CODE: []}
    updates_seen: set[str] = set()

    def add(name: str, doc_id: str, text: object) -> None:
        if isinstance(text, str) and (normalised := normalise(text, CHANNELS[name])):
            documents[name].append(Document(doc_id, normalised))

    for row in sorted(rows, key=lambda item: item["prog_syn_id"]):
        for name, fields in ((PROSE, CUA_PROSE_ROW_FIELDS), (CODE, CUA_CODE_ROW_FIELDS)):
            for field in fields:
                add(name, f"{row['prog_syn_id']}#{field}", row.get(field))
        update = row["update"]
        update_id = update.get("update_id") or row.get("update_id") or update["api_path"]
        if update_id in updates_seen:
            continue
        updates_seen.add(update_id)
        for name, fields in ((PROSE, CUA_PROSE_UPDATE_FIELDS), (CODE, CUA_CODE_UPDATE_FIELDS)):
            for field in fields:
                add(name, f"{update_id}#update.{field}", update.get(field))
    return documents


def _spans(text: str, channel: Channel) -> list[tuple[int, str]]:
    return [(match.start(), match.group()) for match in channel.token.finditer(text)]


def _gram_hashes(tokens: list[str], size: int) -> Iterator[int]:
    return (hash(gram) for gram in zip(*(tokens[offset:] for offset in range(size)), strict=False))


def _gram_set(text: str, channel: Channel) -> set[int]:
    return set(_gram_hashes([token for _, token in _spans(text, channel)], channel.ngram_size))


def _first_shared_snippets(train: Document, cua: Document, channel: Channel) -> tuple[str, str]:
    """The earliest n-gram of the training text that the benchmark text also holds, as a snippet from each."""
    size = channel.ngram_size

    def starts(document: Document) -> dict[int, int]:
        spans = _spans(document.text, channel)
        found: dict[int, int] = {}
        hashes = _gram_hashes([token for _, token in spans], size)
        for (start, _), gram in zip(spans, hashes, strict=False):
            found.setdefault(gram, start)
        return found

    train_starts, cua_starts = starts(train), starts(cua)
    shared = min((train_starts[gram], gram) for gram in train_starts.keys() & cua_starts.keys())
    return (
        train.text[shared[0] : shared[0] + SNIPPET_CHARS],
        cua.text[cua_starts[shared[1]] : cua_starts[shared[1]] + SNIPPET_CHARS],
    )


def _quantile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    return sorted_values[max(math.ceil(fraction * len(sorted_values)) - 1, 0)]


def _tail(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "max": round(ordered[-1], SCORE_DIGITS) if ordered else 0.0,
        "p99": round(_quantile(ordered, TAIL_QUANTILE), SCORE_DIGITS),
    }


def _gram_postings(documents: list[Document], channel: Channel) -> tuple[dict[int, int], dict[int, list[int]]]:
    """Gram count per document index (documents shorter than one gram left out) and gram -> document indices."""
    sizes: dict[int, int] = {}
    postings: defaultdict[int, list[int]] = defaultdict(list)
    for index, document in enumerate(documents):
        grams = _gram_set(document.text, channel)
        if grams:
            sizes[index] = len(grams)
            for gram in grams:
                postings[gram].append(index)
    return sizes, postings


def _shared_counts(grams: set[int], postings: dict[int, list[int]]) -> Counter[int]:
    shared: Counter[int] = Counter()
    for gram in grams:
        shared.update(postings.get(gram, ()))
    return shared


def similar_pairs(train: list[Document], cua: list[Document], channel: Channel) -> dict:
    """N-gram overlap through an inverted index of the benchmark's grams; documents shorter than one gram are skipped."""
    cua_sizes, postings = _gram_postings(cua, channel)
    best_of_cua = dict.fromkeys(cua_sizes, 0.0)
    best_of_train: list[float] = []
    best_jaccard: list[float] = []
    top: list[tuple[tuple[float, float, int, int], SimilarPair]] = []
    for train_index, document in enumerate(train):
        grams = _gram_set(document.text, channel)
        if not grams:
            continue
        shared = _shared_counts(grams, postings)
        train_best = jaccard_best = 0.0
        for cua_index, common in shared.items():
            of_cua = common / cua_sizes[cua_index]
            of_train = common / len(grams)
            jaccard = common / (len(grams) + cua_sizes[cua_index] - common)
            best_of_cua[cua_index] = max(best_of_cua[cua_index], of_cua)
            train_best, jaccard_best = max(train_best, of_train), max(jaccard_best, jaccard)
            pair = SimilarPair(document, cua[cua_index], of_cua, of_train, jaccard)
            entry = ((*pair.rank(), -train_index, -cua_index), pair)
            if len(top) < TOP_PAIRS:
                heapq.heappush(top, entry)
            elif entry[0] > top[0][0]:
                heapq.heapreplace(top, entry)
        best_of_train.append(train_best)
        best_jaccard.append(jaccard_best)
    ranked = [pair for _, pair in sorted(top, key=lambda entry: entry[0], reverse=True)]
    return {
        "ngram_size": channel.ngram_size,
        "train_documents_scored": len(best_of_train),
        "cua_documents_scored": len(cua_sizes),
        "containment_of_cua_in_train": _tail(list(best_of_cua.values())),
        "containment_of_train_in_cua": _tail(best_of_train),
        "jaccard": _tail(best_jaccard),
        "top_pairs": [_describe_pair(pair, channel) for pair in ranked],
        "max_containment": round(ranked[0].containment, SCORE_DIGITS) if ranked else 0.0,
    }


def nearest_matches(train: list[Document], reference: list[Document], channel: Channel) -> list[SimilarPair]:
    """Each training document's closest reference document, by containment in either direction and then Jaccard.

    A training document that shares no n-gram with any reference document, or is shorter than one gram, is left out.
    """
    sizes, postings = _gram_postings(reference, channel)
    found = []
    for document in train:
        grams = _gram_set(document.text, channel)
        best: tuple[tuple[float, float, int], SimilarPair] | None = None
        for index, common in _shared_counts(grams, postings).items():
            pair = SimilarPair(
                document,
                reference[index],
                common / sizes[index],
                common / len(grams),
                common / (len(grams) + sizes[index] - common),
            )
            rank = (*pair.rank(), -index)
            if best is None or rank > best[0]:
                best = (rank, pair)
        if best is not None:
            found.append(best[1])
    return found


def _describe_pair(pair: SimilarPair, channel: Channel) -> dict:
    train_snippet, cua_snippet = _first_shared_snippets(pair.train, pair.cua, channel)
    return {
        "train_id": pair.train.doc_id,
        "cua_id": pair.cua.doc_id,
        "containment_of_cua": round(pair.containment_of_cua, SCORE_DIGITS),
        "containment_of_train": round(pair.containment_of_train, SCORE_DIGITS),
        "jaccard": round(pair.jaccard, SCORE_DIGITS),
        "train_snippet": train_snippet,
        "cua_snippet": cua_snippet,
    }


def _common_prefix(left: str, left_start: int, right: str, right_start: int) -> int:
    low, high = 0, min(len(left) - left_start, len(right) - right_start)
    while low < high:
        middle = (low + high + 1) // 2
        if left[left_start : left_start + middle] == right[right_start : right_start + middle]:
            low = middle
        else:
            high = middle - 1
    return low


def _common_suffix(left: str, left_end: int, right: str, right_end: int) -> int:
    low, high = 0, min(left_end, right_end)
    while low < high:
        middle = (low + high + 1) // 2
        if left[left_end - middle : left_end] == right[right_end - middle : right_end]:
            low = middle
        else:
            high = middle - 1
    return low


def exact_matches(train: list[Document], cua: list[Document]) -> list[ExactMatch]:
    """Maximal common substrings of at least EXACT_MIN_CHARS characters, one per training text, benchmark text and diagonal."""
    index: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
    for cua_index, document in enumerate(cua):
        for start in range(0, len(document.text) - INDEX_WINDOW + 1, INDEX_STRIDE):
            index[hash(document.text[start : start + INDEX_WINDOW])].append((cua_index, start))
    found = []
    for document in train:
        text = document.text
        covered: dict[tuple[int, int], int] = {}
        for start in range(len(text) - INDEX_WINDOW + 1):
            window = text[start : start + INDEX_WINDOW]
            for cua_index, cua_start in index.get(hash(window), ()):
                cua_text = cua[cua_index].text
                diagonal = (cua_index, start - cua_start)
                if covered.get(diagonal, 0) > start or cua_text[cua_start : cua_start + INDEX_WINDOW] != window:
                    continue
                left = _common_suffix(text, start, cua_text, cua_start)
                right = _common_prefix(text, start, cua_text, cua_start)
                covered[diagonal] = start + right
                if left + right >= EXACT_MIN_CHARS:
                    found.append(
                        ExactMatch(
                            document.doc_id, cua[cua_index].doc_id, left + right, text[start - left : start + right]
                        )
                    )
    return found


def _describe_exact(matches: list[ExactMatch]) -> dict:
    longest = sorted(matches, key=lambda match: (-match.chars, match.train_id, match.cua_id))[:TOP_PAIRS]
    return {
        "min_chars": EXACT_MIN_CHARS,
        "matches": len(matches),
        "train_documents": len({match.train_id for match in matches}),
        "cua_documents": len({match.cua_id for match in matches}),
        "longest_chars": longest[0].chars if longest else 0,
        "longest": [
            {"train_id": m.train_id, "cua_id": m.cua_id, "chars": m.chars, "snippet": m.text[:SNIPPET_CHARS]}
            for m in longest
        ],
    }


def compare_channel(train: list[Document], cua: list[Document], channel: Channel) -> dict:
    exact = exact_matches(train, cua)
    overlap = similar_pairs(train, cua, channel)
    return {
        "train_documents": len(train),
        "cua_documents": len(cua),
        "exact_substring": _describe_exact(exact),
        "ngram": overlap,
        "flagged": any(match.chars >= EXACT_FLAG_CHARS for match in exact)
        or overlap["max_containment"] >= FLAG_CONTAINMENT,
    }


def build_report(train: dict[str, list[Document]], cua: dict[str, list[Document]]) -> dict:
    return {
        "settings": {
            "exact_min_chars": EXACT_MIN_CHARS,
            "flag_containment": FLAG_CONTAINMENT,
            "flag_exact_chars": EXACT_FLAG_CHARS,
            "ngram_sizes": {name: channel.ngram_size for name, channel in CHANNELS.items()},
        },
        **{name: compare_channel(train[name], cua[name], channel) for name, channel in CHANNELS.items()},
    }


def _summary_lines(report: dict) -> list[str]:
    lines = []
    for name in CHANNELS:
        section = report[name]
        ngram, exact = section["ngram"], section["exact_substring"]
        lines.append(
            f"{name}: flagged={section['flagged']} exact_matches={exact['matches']} "
            f"max_containment={ngram['max_containment']} "
            f"max_jaccard={ngram['jaccard']['max']} p99_jaccard={ngram['jaccard']['p99']}"
        )
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, type=Path, metavar="FILE", help="training JSONL files")
    parser.add_argument(
        "--cua", type=Path, default=None, help="local CodeUpdateArena JSONL; downloaded into the cache when omitted"
    )
    parser.add_argument("--cache-dir", type=Path, default=None, help="where a downloaded CodeUpdateArena is kept")
    parser.add_argument("--out", type=Path, required=True, help="report JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Exit status 1 when either channel is flagged, 2 when the benchmark data is unavailable."""
    args = build_parser().parse_args(argv)
    options = code_update_arena.Options(
        args.cua,
        args.cache_dir or Path(tempfile.gettempdir()) / "docs_over_priors_external",
        0,
        code_update_arena.DEFAULT_MAX_NEW_TOKENS,
    )
    try:
        cua_rows, cua_sha = code_update_arena.load_rows(options)
    except code_update_arena.ExternalEvalUnavailable as error:
        sys.stderr.write(f"{error}\n")
        return 2
    report = {
        "cua": {"rows": len(cua_rows), "sha256": cua_sha},
        "train_files": [str(path) for path in args.train],
        **build_report(load_train_documents(args.train), load_cua_documents(cua_rows)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.stdout.write("\n".join(_summary_lines(report)) + "\n")
    return int(any(report[name]["flagged"] for name in CHANNELS))


if __name__ == "__main__":
    sys.exit(main())
