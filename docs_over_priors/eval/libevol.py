"""Paired, evaluation-only LibEvolutionEval code completions with version-specific reference docs."""

import argparse
import hashlib
import io
import json
import random
import re
import shutil
import statistics
import tarfile
import tempfile
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path, PurePosixPath

from docs_over_priors.data_pipeline.jsonl import decode_jsonl_lines
from docs_over_priors.eval.code_update_arena import ExternalEvalUnavailable
from docs_over_priors.eval.settings import SAMPLE_SEED
from docs_over_priors.harness.extraction import extract_code_block

NAME = "libevol"
REPOSITORY = "amazon-science/LibEvolutionEval"
REVISION = "b5c0a2b2308e935ea01ab67b35b78fc2469b5769"
LICENSE = "CC-BY-NC-4.0"
DEFAULT_PER_CATEGORY = 72
DEFAULT_MAX_NEW_TOKENS = 96
SUBSET_SEED = 0
DOC_CHARS = 2400
WITHOUT_DOCS, WITH_DOCS = "without_docs", "with_docs"
CONDITIONS = (WITHOUT_DOCS, WITH_DOCS)
METRICS = ("em", "es", "api_em")
SYSTEM_MESSAGE = "You complete Python code for the specified library release."
INSTRUCTION = (
    "Continue the Python prefix using the specified library version. Return only the missing code, preserving "
    "the indentation and spacing needed to append it directly. Stop at the end of the completed expression or "
    "statement. Do not repeat the prefix or explain your answer."
)
PARSER_REQUIREMENTS = ("tree-sitter==0.24.0", "tree-sitter-python==0.23.2")

ARCHIVES = {
    "pytorch_eval_examples.tar.gz": "8cf464847b5a67301e43f3d140f88816438a7c0d3d026d00b3b0252b86870cea",
    "matplotlib_eval_examples.tar.gz": "4634dca884f481e0ebd23fa62cb1cfe8a8d2922820d98bd7cb24e07994d2d351",
    "package_apis.tar.gz": "c22955e3cc599e718e2a82c40408ba08dbfa69737d75efb8c729504f395b8581",
}
# Archive, library, source field containing the qualified API, and released row count.
CATEGORIES = {
    "torch_hard_introduced_or_deprecated": ("pytorch_eval_examples.tar.gz", "torch", "api", 316),
    "torch_synth_deprecated": ("pytorch_eval_examples.tar.gz", "torch", "API_Call", 223),
    "matplotlib_synth_deprecated": ("matplotlib_eval_examples.tar.gz", "matplotlib", "API_Name", 200),
    "matplotlib_synth_introduced": ("matplotlib_eval_examples.tar.gz", "matplotlib", "API_Name", 1000),
}
DOC_FIELDS = (
    "Signature",
    "Detailed_Description",
    "Parameters",
    "Keyword_Arguments",
    "Returns",
    "Return_Type",
    "Example",
)
# A fixed split of the selected items by sha256 of their id: `dev` (one in five) develops the answer handling and is
# then discarded; `final` (the rest) is scored once. Rows of a sliced run keep the answer text.
SLICES = ("dev", "final")
SLICE_MODULUS = 5
# How an answer becomes the completion that is scored: `upstream` is the released handling; `answer-v1` (opt-in,
# frozen in the pre-registration) reads a bare, unterminated or same-line fence, drops leading comment lines and a
# restated last line of the prefix, and cuts at the first newline where the completion's brackets balance: most prefixes
# are file fragments that never parse, so the upstream parse cut keeps the whole answer. The metrics are the same.
# Two more options exist for sensitivity analyses only. `upstream-literal` is the released scoring pipeline as released
# (evaluate.py `has_new_api_call`, then eval_metric_utils.py `extract_first_valid_python_statement`): it reads no fence,
# which the released code, written for base completion models, never needed. `raw` scores the whole answer uncut.
EXTRACTIONS = ("upstream", "answer-v1", "upstream-literal", "raw")
UPSTREAM, ANSWER_V1, UPSTREAM_LITERAL, RAW = EXTRACTIONS
FENCE_TAG = re.compile(r"[A-Za-z0-9_+-]*[ \t]*")
COMMENT = re.compile(r"#.*|//.*")
API_CALL = re.compile(r"\b(\w+)\(")
VERSION = re.compile(r"(?:v_)?(\d+_\d+_\d+)")


@dataclass(frozen=True)
class Options:
    cache_dir: Path
    per_category: int = DEFAULT_PER_CATEGORY
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    slice: str | None = None
    extraction: str = UPSTREAM


@dataclass(frozen=True)
class Item:
    id: str
    library: str
    category: str
    version: str
    prefix: str
    target: str
    documentation: str
    imports: tuple[str, ...] = ()  # the released row's `imports` (torch rows only); read by `upstream-literal`


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("LibEvolutionEval")
    group.add_argument("--libevol-cache-dir", type=Path, help="directory for the pinned source archives")
    group.add_argument(
        "--libevol-per-category", type=int, default=DEFAULT_PER_CATEGORY, help="seeded cap per category (0 = all)"
    )
    group.add_argument("--libevol-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    group.add_argument(
        "--libevol-slice", choices=SLICES, default=None, help="only this fixed slice of the selection; rows keep text"
    )
    group.add_argument(
        "--libevol-extraction", choices=EXTRACTIONS, default=UPSTREAM, help="how an answer becomes the scored code"
    )


def options_from_args(args: argparse.Namespace) -> Options:
    cache_dir = args.libevol_cache_dir or Path(tempfile.gettempdir()) / "docs_over_priors_external" / NAME / REVISION
    return Options(
        cache_dir,
        args.libevol_per_category,
        args.libevol_max_new_tokens,
        getattr(args, "libevol_slice", None),
        getattr(args, "libevol_extraction", UPSTREAM),
    )


def archive_digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch_archive(cache_dir: Path, name: str) -> Path:
    """Return a verified archive, publishing downloads to the cache only after their checksum matches."""
    path = cache_dir / name
    expected = ARCHIVES[name]
    try:
        if path.is_file() and archive_digest(path) == expected:
            return path
        cache_dir.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/data/{name}"
        with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False) as output:
            partial = Path(output.name)
        try:
            with partial.open("wb") as output, urllib.request.urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, output)
            if archive_digest(partial) != expected:
                raise ExternalEvalUnavailable(f"{name} at {REVISION} failed its SHA-256 check")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    except OSError as error:
        raise ExternalEvalUnavailable(f"cannot cache {name} ({type(error).__name__})") from error
    return path


def archive_rows(path: Path, directories: set[str]) -> Iterator[tuple[str, str, list[dict]]]:
    """Read only the selected, regular JSONL members. The archive never writes to disk."""
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            version = VERSION.fullmatch(name.stem)
            if (
                not member.isfile()
                or name.suffix != ".jsonl"
                or not version
                or name.parent.as_posix() not in directories
            ):
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"missing regular archive member {member.name}")
            with io.TextIOWrapper(source, encoding="utf-8") as handle:
                yield name.parent.name, version[1].replace("_", "."), decode_jsonl_lines(handle)


def render_documentation(row: dict) -> str:
    fields = [str(row["API_Call"])]
    for field in DOC_FIELDS:
        if value := row.get(field):
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            fields.append(f"{field.replace('_', ' ')}\n{text}")
    doc = "\n\n".join(fields)
    return doc if len(doc) <= DOC_CHARS else doc[:DOC_CHARS] + "\n[Documentation excerpt ends here]"


def select_items(options: Options) -> tuple[list[Item], dict]:
    """Join on library, release and qualified API, then sample each category in stable item order."""
    docs = {}
    docs_path = fetch_archive(options.cache_dir, "package_apis.tar.gz")
    for library, version, rows in archive_rows(docs_path, {entry[1] for entry in CATEGORIES.values()}):
        for row in rows:
            docs.setdefault((library, version, row["API_Call"]), row)

    candidates: Counter[str] = Counter()
    pools: dict[str, list[Item]] = {category: [] for category in CATEGORIES}
    for archive in dict.fromkeys(entry[0] for entry in CATEGORIES.values()):
        directories = {category for category, entry in CATEGORIES.items() if entry[0] == archive}
        for category, version, rows in archive_rows(fetch_archive(options.cache_dir, archive), directories):
            _, library, api_field, _ = CATEGORIES[category]
            candidates[category] += len(rows)
            for index, row in enumerate(rows):
                doc = docs.get((library, version, row[api_field]))
                if doc is None:
                    continue
                item_id = f"{NAME}-{category}-{version}-{index}"
                pools[category].append(
                    Item(
                        item_id,
                        library,
                        category,
                        version,
                        row["prompt"],
                        row["target"],
                        render_documentation(doc),
                        tuple(map(str, row.get("imports") or ())),
                    )
                )

    selected = []
    counts = {}
    for category, pool in pools.items():
        expected = CATEGORIES[category][3]
        if candidates[category] != expected or not pool:
            raise ValueError(
                f"{category}: read {candidates[category]} of {expected} released rows, {len(pool)} with docs"
            )
        ordered = sorted(pool, key=lambda item: item.id)
        count = min(options.per_category or len(ordered), len(ordered))
        indices = sorted(random.Random(f"{SUBSET_SEED}:{category}").sample(range(len(ordered)), count))
        selected.extend(ordered[index] for index in indices)
        counts[category] = {"released": expected, "eligible": len(ordered), "selected": count}
    return selected, counts


def in_slice(item_id: str, name: str) -> bool:
    """Whether the item belongs to the `dev` slice (sha256 of its id is 0 modulo 5) or the `final` slice (the rest)."""
    if name not in SLICES:
        raise ValueError(f"unknown LibEvolutionEval slice {name!r}")
    dev = int(hashlib.sha256(item_id.encode("utf-8")).hexdigest(), 16) % SLICE_MODULUS == 0
    return dev == (name == "dev")


def describe_dataset() -> dict:
    return {"name": REPOSITORY, "revision": REVISION, "license": LICENSE, "archive_sha256": ARCHIVES}


def build_messages(item: Item, condition: str) -> list[dict[str, str]]:
    task = f"{INSTRUCTION}\n\nLibrary version\n{item.library} {item.version}"
    if condition == WITH_DOCS:
        task += f"\n\nAPI documentation for this version\n{item.documentation}"
    task += f"\n\nPython prefix\n{item.prefix}"
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": task}]


def load_parser():
    try:
        import tree_sitter_python  # noqa: PLC0415
        from tree_sitter import Language, Parser  # noqa: PLC0415
    except ImportError as error:
        raise ExternalEvalUnavailable(f"LibEvolutionEval scoring needs {' and '.join(PARSER_REQUIREMENTS)}") from error
    return Parser(Language(tree_sitter_python.language()))


def has_parse_error(node) -> bool:
    # The released scorer checks ERROR nodes, allowing Tree-sitter's missing-token recovery.
    pending = [node]
    while pending:
        current = pending.pop()
        if current.type == "ERROR":
            return True
        if current.has_error:
            pending.extend(current.children)
    return False


def _fenced_body(text: str) -> str:
    """The body of the first fence, whatever its tag, up to its closing fence or the end of the text."""
    start = text.find("```")
    if start < 0:
        return text
    body = text[start + 3 :]
    first, newline, rest = body.partition("\n")
    if FENCE_TAG.fullmatch(first) and newline:
        body = rest
    end = body.find("```")
    return body if end < 0 else body[:end]


def extract_answer(prefix: str, text: str) -> str:
    """The `answer-v1` continuation of `prefix` that `text` holds (see EXTRACTIONS)."""
    body = _fenced_body(text.replace("\r\n", "\n"))
    lines = body.split("\n")
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith("#")):
        lines.pop(0)
    body = "\n".join(lines)
    last = prefix.rsplit("\n", 1)[-1].strip()
    stripped = body.lstrip()
    if last and stripped.startswith(last):
        after = stripped[len(last) :]
        if not (last[-1].isidentifier() and after[:1].isidentifier()):
            body = after
    if not prefix.endswith("\n"):
        body = body.lstrip(" \t")
    return body


def balanced_cut(text: str) -> str:
    """`text` up to its first newline outside a string, a comment, a line continuation or an open bracket."""
    depth, index, quote = 0, 0, ""
    while index < len(text):
        char = text[index]
        if quote:
            if char == "\\":
                index += 1
            elif text.startswith(quote, index):
                index += len(quote) - 1
                quote = ""
        elif char in "\"'":
            quote = text[index : index + 3] if text[index : index + 3] in ('"""', "'''") else char
            index += len(quote) - 1
        elif char == "#":
            newline = text.find("\n", index)
            index = len(text) if newline < 0 else newline - 1
        elif char == "\\" and text[index + 1 : index + 2] == "\n":
            index += 1
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "\n" and depth <= 0 and text[:index].strip():
            return text[:index].rstrip()
        index += 1
    return text.rstrip()


def parse_cut(parser, prefix: str, hypothesis: str) -> str:
    """The released cut: `hypothesis` up to its first newline where `prefix` plus the text parses without an ERROR node."""
    # The upstream loop can only cut immediately before a newline.
    for match in re.finditer("\n", hypothesis):
        end = match.start()
        if end and not has_parse_error(parser.parse((prefix + hypothesis[:end]).encode()).root_node):
            return hypothesis[:end].rstrip()
    return hypothesis


def first_import_statement(parser, text: str, imports) -> str:
    """The released `has_new_api_call`: the first expression statement, depth first, that starts with one of `imports`.

    Without a match, or without `imports`, the text is returned whole. The released code slices the str `text` with the
    parser's byte offsets; that is kept, so non-ASCII text shifts the slice exactly as it does there.
    """
    if not imports:
        return text
    pending = list(reversed(parser.parse(text.encode("utf-8")).root_node.children))
    while pending:
        node = pending.pop()
        if node.type == "expression_statement":
            statement = text[node.start_byte : node.end_byte]
            if statement.startswith(tuple(imports)):
                return statement
        pending.extend(reversed(node.children))
    return text


def completion_texts(parser, prefix: str, hypothesis: str, extraction: str = UPSTREAM, imports=()) -> tuple[str, str]:
    """The text whose first call is matched and the completion that is scored, for one answer under `extraction`."""
    if extraction == ANSWER_V1:
        hypothesis = extract_answer(prefix, hypothesis)
        return hypothesis, balanced_cut(hypothesis)
    if extraction == RAW:
        return hypothesis, hypothesis
    if extraction == UPSTREAM_LITERAL:
        hypothesis = first_import_statement(parser, hypothesis, imports)
    elif extraction != UPSTREAM:
        raise ValueError(f"unknown LibEvolutionEval extraction {extraction!r}")
    elif (block := extract_code_block(hypothesis)) is not None:
        hypothesis = block
    return hypothesis, parse_cut(parser, prefix, hypothesis)


def score_completion(
    parser, prefix: str, hypothesis: str, target: str, extraction: str = UPSTREAM, imports=()
) -> dict:
    """Return upstream completion EM, FuzzyWuzzy's pure-Python ES, and the first-call label."""
    hypothesis, prediction = completion_texts(parser, prefix, hypothesis, extraction, imports)
    prediction = COMMENT.sub("", prediction)
    target = COMMENT.sub("", target)
    prediction_lines = [line.strip() for line in prediction.split("\n") if line.strip()]
    target_lines = [line.strip() for line in target.split("\n") if line.strip()]
    return {
        "em": prediction_lines == target_lines,
        "es": round(100 * SequenceMatcher(None, prediction.strip(), target.strip()).ratio()),
        "api_em": API_CALL.findall(hypothesis)[:1] == API_CALL.findall(target)[:1],
    }


def summarize(pairs: list[dict]) -> dict:
    by_condition = {
        condition: {
            metric: statistics.fmean(pair[condition][metric] for pair in pairs) * (1 if metric == "es" else 100)
            for metric in METRICS
        }
        for condition in CONDITIONS
    }
    return {
        "n": len(pairs),
        **by_condition,
        "doc_gain": {
            metric: by_condition[WITH_DOCS][metric] - by_condition[WITHOUT_DOCS][metric] for metric in METRICS
        },
    }


def run(
    options: Options,
    generate: Callable[[list[list[dict]], int, int], list[str]],
    workers: int,
    *,
    record: Callable[[dict], None] | None = None,
) -> dict:
    parser = load_parser()
    items, counts = select_items(options)
    if options.slice is not None:
        items = [item for item in items if in_slice(item.id, options.slice)]
        if not items:
            raise ValueError(f"the {options.slice} slice of the selection is empty")
    prompts = [build_messages(item, condition) for item in items for condition in CONDITIONS]
    answers = generate(prompts, SAMPLE_SEED, options.max_new_tokens)
    if len(answers) != len(prompts):
        raise ValueError(f"{len(answers)} answers for {len(prompts)} LibEvolutionEval prompts")
    answer_iter = iter(answers)
    pairs = []
    for item in items:
        texts = {condition: next(answer_iter) for condition in CONDITIONS}
        pair = {
            condition: score_completion(
                parser, item.prefix, texts[condition], item.target, options.extraction, item.imports
            )
            for condition in CONDITIONS
        }
        pairs.append(pair)
        if record is not None:
            for condition, scores in pair.items():
                row = {
                    "benchmark": NAME,
                    "id": item.id,
                    "condition": condition,
                    "seed": SAMPLE_SEED,
                    "sample": 0,
                    "library": item.library,
                    "category": item.category,
                    "version": item.version,
                    **scores,
                }
                if options.slice is not None:
                    row |= {"slice": options.slice, "text": texts[condition]}
                if options.extraction != UPSTREAM:
                    row["extraction"] = options.extraction
                record(row)
    sliced = {} if options.slice is None else {"slice": {"name": options.slice, "items": len(items)}}
    if options.extraction != UPSTREAM:
        sliced["extraction"] = options.extraction
    return {
        "status": "ok",
        "eval_only": True,
        "dataset": describe_dataset(),
        "seed": SAMPLE_SEED,
        "subset_seed": SUBSET_SEED,
        "selection": counts,
        **sliced,
        "doc_chars": DOC_CHARS,
        "max_new_tokens": options.max_new_tokens,
        "overall": summarize(pairs),
        "by_library": {
            library: summarize([pair for item, pair in zip(items, pairs, strict=True) if item.library == library])
            for library in dict.fromkeys(item.library for item in items)
        },
        "by_category": {
            category: summarize([pair for item, pair in zip(items, pairs, strict=True) if item.category == category])
            for category in counts
            if any(item.category == category for item in items)
        },
    }


def format_summary(result: dict) -> str:
    if result["status"] == "skipped":
        return f"{NAME}: SKIPPED ({result['reason']})"
    lines = [f"{NAME} {REVISION} | with docs / without docs / gain (points)"]
    for name, scores in {"overall": result["overall"], **result["by_library"], **result["by_category"]}.items():
        metrics = "  ".join(
            f"{metric} {scores[WITH_DOCS][metric]:.2f}/{scores[WITHOUT_DOCS][metric]:.2f}/{scores['doc_gain'][metric]:+.2f}"
            for metric in METRICS
        )
        lines.append(f"  {name} n={scores['n']}  {metrics}")
    return "\n".join(lines)
