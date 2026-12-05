import hashlib
import io
import json
import tarfile
from types import SimpleNamespace

import pytest

from docs_over_priors.eval import libevol, paired, run_eval
from docs_over_priors.eval.libevol_dry_run import estimate


def write_archive(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name, rows in members.items():
            body = "".join(json.dumps(row) + "\n" for row in rows).encode()
            member = tarfile.TarInfo(name)
            member.size = len(body)
            archive.addfile(member, io.BytesIO(body))


@pytest.fixture
def options(tmp_path, monkeypatch):
    docs = {
        "torch/v_1_2_0.jsonl": [{"API_Call": "torch.op", "Signature": "op(x)", "Detailed_Description": "v1 doc"}],
        "torch/v_2_0_0.jsonl": [{"API_Call": "torch.op", "Signature": "op(x, y)", "Detailed_Description": "v2 doc"}],
        "matplotlib/3_2_0.jsonl": [{"API_Call": "matplotlib.op", "Signature": "op(x)"}],
    }
    categories = {}
    archives = {"package_apis.tar.gz": docs}
    for name, (archive, library, api_field, _) in libevol.CATEGORIES.items():
        version = "v_1_2_0" if library == "torch" else "3_2_0"
        categories[name] = (archive, library, api_field, 3)
        rows = [
            {"prompt": f"out{index} = {library}", "target": ".op(x)", api_field: f"{library}.op"} for index in range(2)
        ]
        rows.append({"prompt": "absent", "target": ".missing(x)", api_field: f"{library}.missing"})
        members = archives.setdefault(archive, {})
        members[f"{name}/{version}.jsonl"] = rows
        members[f"{name}/._{version}.jsonl"] = [{"unexpected": "AppleDouble entry"}]
    for name, members in archives.items():
        write_archive(tmp_path / name, members)
    monkeypatch.setattr(libevol, "CATEGORIES", categories)
    monkeypatch.setattr(libevol, "ARCHIVES", {name: libevol.archive_digest(tmp_path / name) for name in archives})
    monkeypatch.setattr(
        libevol.urllib.request, "urlopen", lambda *args, **kwargs: pytest.fail("cache must be offline")
    )
    return libevol.Options(tmp_path, per_category=1)


class ParserFixture:
    def parse(self, text):
        error = text.count(b"(") > text.count(b")")
        child = SimpleNamespace(type="ERROR" if error else ")", has_error=error, children=[])
        return SimpleNamespace(root_node=SimpleNamespace(type="module", has_error=error, children=[child]))


def test_source_join_selection_and_identical_prefix(options):
    chosen, counts = libevol.select_items(options)
    assert [item.id for item in chosen] == [item.id for item in libevol.select_items(options)[0]]
    assert len(chosen) == len(counts) == 4
    assert all(count == {"released": 3, "eligible": 2, "selected": 1} for count in counts.values())
    full, _ = libevol.select_items(libevol.Options(options.cache_dir, per_category=0))
    assert len({item.id for item in full}) == 8
    torch = chosen[0]
    left = libevol.build_messages(torch, libevol.WITHOUT_DOCS)[1]["content"]
    right = libevol.build_messages(torch, libevol.WITH_DOCS)[1]["content"]
    assert "v1 doc" in right and "v2 doc" not in right
    assert right.replace(f"\n\nAPI documentation for this version\n{torch.documentation}", "") == left
    assert torch.target not in left
    assert left.endswith(torch.prefix)


def test_archive_cache_writes_only_verified_content(tmp_path, monkeypatch):
    data = b"fixture archive bytes"
    name = "fixture.tar.gz"
    monkeypatch.setattr(libevol, "ARCHIVES", {name: hashlib.sha256(data).hexdigest()})
    requests = []

    def download(url, *, timeout):
        requests.append(url)
        return io.BytesIO(b"wrong bytes" if len(requests) == 1 else data)

    monkeypatch.setattr(libevol.urllib.request, "urlopen", download)
    with pytest.raises(libevol.ExternalEvalUnavailable, match="SHA-256"):
        libevol.fetch_archive(tmp_path, name)
    assert list(tmp_path.iterdir()) == []
    assert libevol.fetch_archive(tmp_path, name).read_bytes() == data
    assert libevol.fetch_archive(tmp_path, name).read_bytes() == data
    assert requests == [f"https://raw.githubusercontent.com/{libevol.REPOSITORY}/{libevol.REVISION}/data/{name}"] * 2


def test_upstream_scoring_keeps_multiline_and_matches_the_first_call():
    parser = ParserFixture()
    assert libevol.score_completion(parser, "a = demo", ".op(\n    x) # comment\nx = 4", ".op(\n    x)") == {
        "em": True,
        "es": 100,
        "api_em": True,
    }
    assert libevol.score_completion(parser, "a = ", "```python\nop(y)\n```", "op(x)// comment") == {
        "em": False,
        "es": 80,
        "api_em": True,
    }
    assert libevol.score_completion(parser, "", "tide", "diet")["es"] == 25
    assert libevol.score_completion(parser, "", "", "op(x)") == {"em": False, "es": 0, "api_em": False}


def test_external_only_report_and_paired_comparison(options, monkeypatch, tmp_path):
    monkeypatch.setattr(libevol, "load_parser", ParserFixture)
    rows_a, rows_b = [], []

    def tuned(prompts, seed, limit):
        assert len(prompts) == 8 and seed == libevol.SAMPLE_SEED and limit == options.max_new_tokens
        return [".op(x)" if "API documentation for this version" in p[1]["content"] else ".wrong(x)" for p in prompts]

    def base(prompts, seed, limit):
        return [".wrong(x)"] * len(prompts)

    class FakeGenerator:
        def __call__(self, prompts, seed, max_new_tokens):
            return [SimpleNamespace(text=text) for text in tuned(prompts, seed, max_new_tokens)]

        def describe(self):
            return {}

    def reject_main(*args):
        pytest.fail("external-only must skip synthetic items and their executor")

    output, completions = tmp_path / "result.json", tmp_path / "completions.jsonl"
    args = [
        "--model",
        "fixture",
        "--external",
        "libevol",
        "--external-only",
        "--libevol-cache-dir",
        str(options.cache_dir),
        "--libevol-per-category",
        "1",
        "--out",
        str(output),
        "--completions-out",
        str(completions),
    ]
    assert run_eval.main(args, load_generator=lambda _: FakeGenerator(), build_rows=reject_main) == 0
    report = json.loads(output.read_text())["external"][libevol.NAME]
    rows_b = [json.loads(line) for line in completions.read_text().splitlines()]
    libevol.run(options, base, 1, record=rows_a.append)
    assert report["dataset"]["revision"] == libevol.REVISION
    assert report["overall"]["n"] == 4
    assert report["overall"]["doc_gain"]["em"] == 100
    assert report["by_library"]["torch"]["n"] == 2
    assert all(part["doc_gain"]["em"] == 100 for part in report["by_category"].values())
    assert all({"text", "prompt", "target", "documentation"}.isdisjoint(row) for row in rows_b)
    comparison = paired.compare_runs(rows_a, list(reversed(rows_b)))
    assert comparison["libevol_with_docs_em"]["b_better"] == 4
    assert comparison["libevol_with_docs_em"]["test"] == "mcnemar_exact"
    assert comparison["libevol_without_docs_em"]["difference"] == 0
    assert comparison["libevol_doc_gain_em"]["difference"] == 1
    assert comparison["libevol_doc_gain_es"]["test"] == "sign_exact"
    with pytest.raises(ValueError, match="both documentation conditions"):
        paired.collect_metrics(rows_b[1:])


def test_dry_run_counts_padding_and_renders_three_pairs(options):
    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            return " ".join(message["content"] for message in messages)

        def __call__(self, texts, *, add_special_tokens):
            return {"input_ids": [text.split() for text in texts]}

    items, _ = libevol.select_items(options)
    report, examples = estimate(Tokenizer(), items, batch_size=8, max_new_tokens=16)
    assert report["prompts"] == 8 and report["decode_token_budget"] == 128
    assert report["padded_prompt_tokens"] == 8 * report["longest_prompt_tokens"]
    assert (
        report["prompt_tokens_by_condition"][libevol.WITH_DOCS]
        > report["prompt_tokens_by_condition"][libevol.WITHOUT_DOCS]
    )
    assert len(examples) == 6 and len({row["id"] for row in examples}) == 3


def test_the_slices_split_the_selection_one_in_five_and_their_rows_keep_the_text(options, monkeypatch):
    ids = [f"libevol-x-1.0.0-{index}" for index in range(2000)]
    dev = [item for item in ids if libevol.in_slice(item, "dev")]
    assert 300 < len(dev) < 500 and not [item for item in dev if libevol.in_slice(item, "final")]
    with pytest.raises(ValueError, match="slice"):
        libevol.in_slice(ids[0], "test")
    monkeypatch.setattr(libevol, "load_parser", ParserFixture)
    everything = libevol.Options(options.cache_dir, per_category=0)
    items, _ = libevol.select_items(everything)
    seen = {}
    for name in libevol.SLICES:
        rows = []
        sliced = libevol.Options(options.cache_dir, per_category=0, slice=name)
        expected = [item.id for item in items if libevol.in_slice(item.id, name)]
        if not expected:
            with pytest.raises(ValueError, match="empty"):
                libevol.run(sliced, lambda prompts, seed, limit: [".op(x)"] * len(prompts), 1)
            continue
        result = libevol.run(sliced, lambda prompts, seed, limit: [".op(x)"] * len(prompts), 1, record=rows.append)
        assert result["slice"] == {"name": name, "items": len(expected)}
        assert sorted({row["id"] for row in rows}) == sorted(expected)
        assert all(row["slice"] == name and row["text"] == ".op(x)" for row in rows)
        seen[name] = set(expected)
    assert set().union(*seen.values()) <= {item.id for item in items}
    plain = []
    assert "slice" not in libevol.run(
        everything, lambda prompts, seed, limit: [".op(x)"] * len(prompts), 1, record=plain.append
    )
    assert all("text" not in row and "slice" not in row for row in plain)


@pytest.mark.parametrize(
    ("prefix", "answer", "expected"),
    [
        ("model = ", "```\n    torch.jit.script(m)\n```", "torch.jit.script(m)\n"),  # bare fence, indentation
        (
            "model = ",
            "```python\nmodel = torch.jit.script(m)\nelse:\n",
            "torch.jit.script(m)\nelse:\n",
        ),  # restated, open
        ("x = torch", "```torch.istft(a)```", "torch.istft(a)"),  # same-line fence; prefix ends mid-name
        ("x = torch", "x = torch.cat(a)", ".cat(a)"),
        ("y = ", "```python\n# Docs: op changed.\n\nop(x)\n```", "op(x)\n"),
        ("return ", "returned(x)", "returned(x)"),  # a longer name is no restatement
        ("    pass\n", "    op(x)", "    op(x)"),  # a new line keeps its indentation
    ],
)
def test_answer_v1_reads_any_fence_and_drops_comments_and_a_restated_prefix(prefix, answer, expected):
    assert libevol.extract_answer(prefix, answer) == expected


def test_the_balanced_cut_ends_at_the_first_complete_line():
    assert libevol.balanced_cut("op(\n    x,\n    y)\nnext()") == "op(\n    x,\n    y)"
    assert libevol.balanced_cut('op(\'(\', """\n)""")\nnext()') == 'op(\'(\', """\n)""")'
    assert libevol.balanced_cut("op(x)  # (open\nnext()") == "op(x)  # (open"
    assert libevol.balanced_cut("a + \\n  b\nc") == "a + \\n  b"
    assert libevol.balanced_cut("\nop(x)\nnext()") == "\nop(x)"
    assert libevol.balanced_cut("op(x") == "op(x"


def test_answer_v1_scores_what_upstream_misses_and_only_when_asked():
    parser = ParserFixture()
    answer = "```\nmodel = torch.jit.script(m)\nelse:\n    other()\n```"
    upstream = libevol.score_completion(parser, "if a:\n    model = ", answer, "torch.jit.script(m)")
    fixed = libevol.score_completion(parser, "if a:\n    model = ", answer, "torch.jit.script(m)", "answer-v1")
    assert not upstream["em"] and fixed == {"em": True, "es": 100, "api_em": True}
    # A call named only in a leading comment is not code.
    comment = libevol.score_completion(parser, "y = ", "```\n# uses op(x)\nother(x)\n```", "op(x)", "answer-v1")
    assert not comment["api_em"]
    with pytest.raises(ValueError, match="extraction"):
        libevol.score_completion(parser, "", "x", "x", "loose")


def test_the_extraction_is_recorded_only_when_not_upstream(options, monkeypatch):
    monkeypatch.setattr(libevol, "load_parser", ParserFixture)
    rows = []
    fixed = libevol.Options(options.cache_dir, per_category=1, extraction="answer-v1")
    result = libevol.run(
        fixed, lambda prompts, seed, limit: ["```\n.op(x)\n```"] * len(prompts), 1, record=rows.append
    )
    assert result["extraction"] == "answer-v1" and all(row["extraction"] == "answer-v1" for row in rows)
    assert result["overall"][libevol.WITH_DOCS]["em"] == 100
    args = run_eval.parse_args(
        ["--model", "m", "--external-only", "--external", "libevol", "--libevol-extraction", "answer-v1"]
    )
    assert libevol.options_from_args(args).extraction == "answer-v1"


def fake_statement(kind, start, end, children=()):
    return SimpleNamespace(type=kind, start_byte=start, end_byte=end, children=list(children))


class StatementParser:
    """A parser whose tree holds the given top-level nodes; the text is ignored."""

    def __init__(self, *nodes):
        self.nodes = nodes

    def parse(self, text):
        return SimpleNamespace(root_node=SimpleNamespace(type="module", has_error=False, children=list(self.nodes)))


def test_the_released_import_statement_is_found_depth_first_and_sliced_as_released():
    text = "intro()\ntorch.op(x)\nrest()"
    inner = fake_statement("expression_statement", 8, 19)
    wrapper = fake_statement("ERROR", 8, 19, [inner])
    other = fake_statement("expression_statement", 0, 7)
    parser = StatementParser(other, wrapper)
    assert libevol.first_import_statement(parser, text, ["torch"]) == "torch.op(x)"
    assert libevol.first_import_statement(parser, text, ["intro", "torch"]) == "intro()"  # first in document order
    assert libevol.first_import_statement(parser, text, ["numpy"]) == text
    assert libevol.first_import_statement(parser, text, []) == text
    # The released code slices the str with the parser's byte offsets, so non-ASCII text shifts the slice.
    shifted = StatementParser(fake_statement("expression_statement", 3, 8))
    assert libevol.first_import_statement(shifted, "é\nop(x)", ["p("]) == "p(x)"


def test_upstream_literal_reads_no_fence_and_raw_reads_nothing():
    parser = ParserFixture()
    fenced = "```python\nop(y)\n```"
    # The literal released pipeline has no fence handling; the `upstream` option reads a single python block.
    assert libevol.score_completion(parser, "a = ", fenced, "op(y)", "upstream")["em"]
    literal = libevol.score_completion(parser, "a = ", fenced, "op(y)", "upstream-literal")
    assert not literal["em"] and literal["es"] < 100
    assert libevol.completion_texts(parser, "a = ", fenced, "raw") == (fenced, fenced)
    assert libevol.score_completion(parser, "a = ", "op(y)", "op(y)", "raw") == {"em": True, "es": 100, "api_em": True}
    # Without a prefix that parses, the literal rule cuts at the first newline where the text parses.
    assert libevol.completion_texts(parser, "", "op(x)\nnext(y)", "upstream-literal")[1] == "op(x)"
    # A released import statement replaces the whole text before the cut, and api_em reads it.
    text = "op(x)\nnoise(y)"
    got = libevol.completion_texts(
        StatementParser(fake_statement("expression_statement", 0, 5)), "", text, "upstream-literal", ["op"]
    )
    assert got == ("op(x)", "op(x)")


def test_the_default_extraction_and_answer_v1_are_unchanged_by_the_new_options():
    assert libevol.Options(None).extraction == libevol.UPSTREAM == "upstream"
    assert libevol.EXTRACTIONS[:2] == ("upstream", "answer-v1")
    parser = ParserFixture()
    answer = "```python\nmodel = op(x)\nnext(y)\n```"
    assert libevol.completion_texts(parser, "model = ", answer, "answer-v1") == ("op(x)\nnext(y)\n", "op(x)")
    assert libevol.completion_texts(parser, "model = ", answer, "upstream") == (
        "model = op(x)\nnext(y)\n",
        "model = op(x)",
    )


def test_imports_reach_the_scored_item_and_the_new_options_are_recorded(options, monkeypatch):
    items, _ = libevol.select_items(options)
    assert all(item.imports == () for item in items)  # fixture rows carry no `imports`
    monkeypatch.setattr(libevol, "load_parser", ParserFixture)
    rows = []
    literal = libevol.Options(options.cache_dir, per_category=1, extraction="upstream-literal")
    result = libevol.run(literal, lambda prompts, seed, limit: [".op(x)"] * len(prompts), 1, record=rows.append)
    assert result["extraction"] == "upstream-literal" and all(row["extraction"] == "upstream-literal" for row in rows)
    args = run_eval.parse_args(
        ["--model", "m", "--external-only", "--external", "libevol", "--libevol-extraction", "raw"]
    )
    assert libevol.options_from_args(args).extraction == "raw"


def test_the_released_steps_with_the_real_tree_sitter_parser():
    pytest.importorskip("tree_sitter")
    parser = libevol.load_parser()
    fenced = "```python\nx = 1\ntorch.cuda.amp.autocast()\nother()\n```"
    assert libevol.first_import_statement(parser, fenced, ["torch"]) == "torch.cuda.amp.autocast()"
    assert libevol.first_import_statement(parser, fenced, ["numpy"]) == fenced
    assert libevol.parse_cut(parser, "y = ", "foo(\n  1)\nbar()") == "foo(\n  1)"
    assert libevol.parse_cut(parser, "def f():\n    ", "a = 1\nb = 2") == "a = 1"
    assert libevol.parse_cut(parser, "", "no newline") == "no newline"
