import json
import shutil
from io import BytesIO
from types import SimpleNamespace

import pytest

from docs_over_priors.bench import cli, dataset, freeze, leaderboard, runner
from docs_over_priors.bench.endpoint import EndpointGenerator
from docs_over_priors.catalog.prompts import SYSTEM_MESSAGE
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval.hf_generation import Completion
from docs_over_priors.harness.expectations import Case, Suite, suite_to_data
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER

ADD = "```python\ndef solve(a, b):\n    return a + b\n```"
SUB = "```python\ndef solve(a, b):\n    return a - b\n```"
PROMPT = [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": "add two numbers"}]
TESTS = suite_to_data(Suite((Case((1, 2), 3), Case((5, 7), 12))))
NUMPY_TESTS = suite_to_data(Suite((Case((1, 2), 3),), imports=("numpy",)))


def own_row(family: str, seed: int, index: int, *, control: bool = False, presentation=None, tests=TESTS) -> dict:
    meta = {"difficulty": 3, "family_seen": family == "rename", "primary_family_seen": family == "rename"}
    if presentation:
        meta["presentation"] = presentation
    return {
        "id": f"{family}-f-d3-{1_000_000_000 + index}" + ("-control" if control else ""),
        "seed": 1_000_000_000 + index,
        "split": "eval",
        "family": family,
        "library": "math",
        "function": "f",
        "control": control,
        "doc": "withheld",
        "prompt": PROMPT,
        "shim_source": "",
        "tests": tests,
        "reference_solution": "withheld",
        "naive_solution": "withheld",
        "meta": meta,
    }


def natural_row(name: str) -> dict:
    row = own_row("natural_update", 0, 0)
    row |= {
        "id": f"natural-{name}",
        "meta": {"change": f"mod.{name}", "source": "docs-3.13", "presentation": "natural"},
    }
    return row


def make_release(root, *, seeds=(0, 1), numpy=False):
    """A two-seed release: per seed one rename item (module), one semantic_tweak item (in place) and the twins."""
    mutated = {
        seed: [
            own_row("rename", seed * 10, seed * 10),
            own_row("semantic_tweak", seed * 10 + 1, seed * 10 + 1, presentation="in_place"),
            *([own_row("rename", seed * 10 + 2, seed * 10 + 2, tests=NUMPY_TESTS)] if numpy else []),
        ]
        for seed in seeds
    }
    twin = lambda row, seed, pools: SimpleNamespace(control=SimpleNamespace(**{**row, "meta": row["meta"]}))  # noqa: E731
    rows = freeze.build_own_rows(mutated, rebuild=twin)
    natural = [dataset.public_natural_row(natural_row(name)) for name in ("a", "b")]
    write_jsonl(root / dataset.OWN_FILE, rows)
    write_jsonl(root / dataset.natural_file(dataset.NATURAL_V1), natural)
    manifest = freeze.build_manifest(
        root,
        rows,
        {dataset.NATURAL_V1: natural},
        {dataset.NATURAL_V1: ["natural-rejected"]},
        comparability={},
        generator_commit="g" * 40,
        run_commit="r" * 40,
    )
    (root / dataset.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    make_release(root)
    return root


def refreshed(root, mutate):
    """Apply `mutate` to the own rows, then fix the manifest's digest so only the content check can object."""
    rows = read_jsonl(root / dataset.OWN_FILE)
    write_jsonl(root / dataset.OWN_FILE, mutate(rows))
    manifest = json.loads((root / dataset.MANIFEST_FILE).read_text(encoding="utf-8"))
    manifest["files"][dataset.OWN_FILE] = dataset.describe_file(root, dataset.OWN_FILE)
    (root / dataset.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")


def test_release_loads_and_manifest_counts_describe_it(release):
    bench = dataset.load(release)
    counts = bench.manifest["own"]["counts"]
    assert bench.seeds == [0, 1]
    assert counts["mutated"] == counts["control"] == 4
    assert counts["by_seed"] == {"0": {"mutated": 2, "control": 2}, "1": {"mutated": 2, "control": 2}}
    assert counts["by_family"]["semantic_tweak"] == {"mutated": 2, "control": 2}
    assert counts["by_presentation"] == {
        "in_place": {"mutated": 2, "control": 2},
        "module": {"mutated": 2, "control": 2},
    }
    assert counts["by_pool"] == {"stdlib": {"mutated": 4, "control": 4}}
    assert bench.manifest["licenses"]["own"] == "Apache-2.0"
    assert bench.manifest["natural"]["slices"][0]["gate_rejected"] == ["natural-rejected"]
    assert all(set(row) == set(dataset.OWN_FIELDS) for row in bench.own)
    assert not {"reference_solution", "naive_solution", "doc"} & set(bench.own[0])


def test_altered_file_is_refused_by_its_digest(release):
    path = release / dataset.OWN_FILE
    path.write_text(path.read_text(encoding="utf-8").replace("add two numbers", "add 2 numbers", 1), encoding="utf-8")
    with pytest.raises(dataset.BenchmarkError, match="sha256"):
        dataset.load(release)


def test_missing_manifest_names_the_data_option(tmp_path):
    with pytest.raises(dataset.BenchmarkError, match="--data"):
        dataset.load(tmp_path)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda rows: [row for row in rows if not row["id"].endswith("-control") or row["family"] != "rename"],
            "twin",
        ),
        (lambda rows: [*rows, rows[0]], "repeat"),
        (lambda rows: [{**rows[0], "tests": {"compare": "exact", "cases": []}}, *rows[1:]], "wire format"),
        (lambda rows: [{**rows[0], "prompt": rows[0]["prompt"][1:]}, *rows[1:]], "system message"),
        (lambda rows: [{**rows[0], "extra": 1}, *rows[1:]], "schema"),
    ],
)
def test_inconsistent_rows_are_refused_even_with_a_matching_digest(release, mutate, message):
    refreshed(release, mutate)
    with pytest.raises(dataset.BenchmarkError, match=message):
        dataset.load(release)


def test_counts_that_disagree_with_the_manifest_are_refused(release):
    refreshed(release, lambda rows: [{**row, "pool": "numpy"} if row["id"] == rows[0]["id"] else row for row in rows])
    with pytest.raises(dataset.BenchmarkError, match="counts"):
        dataset.load(release)


def test_build_own_rows_labels_rows_and_regenerates_the_twin():
    mutated = {3: [own_row("rename", 1, 1), own_row("rename", 2, 2, tests=NUMPY_TESTS, presentation="in_place")]}
    twin = lambda row, seed, pools: SimpleNamespace(control=SimpleNamespace(**row))  # noqa: E731
    rows = freeze.build_own_rows(mutated, rebuild=twin)
    assert [row["control"] for row in rows] == [False, False, True, True]
    assert rows[2]["id"] == rows[0]["id"] + "-control"
    assert {row["eval_seed"] for row in rows} == {3}
    assert [row["pool"] for row in rows] == ["stdlib", "numpy", "stdlib", "numpy"]
    assert [row["presentation"] for row in rows] == ["module", "in_place", "module", "in_place"]


def test_evaluation_overlap_and_reference_check():
    rows = [dataset.public_own_row(own_row("rename", 1, 1), 0), dataset.public_own_row(own_row("rename", 2, 2), 0)]
    rows += [dataset.public_own_row(own_row("rename", 1, 1, control=True), 0)]
    scored = [{"seed": 0, "id": rows[0]["id"], "control": False, "outcomes": [True]}]
    overlap = freeze.evaluation_overlap(rows, scored, reference=[])
    assert overlap["mutated_items_scored_by_the_run"] == {"0": 1}
    assert overlap["controls_without_validation"] == [rows[2]["id"]]
    assert freeze.evaluation_overlap(rows, scored, reference=[rows[2]])["controls_without_validation"] == []
    freeze.check_reference(rows[:1] + rows[2:], [rows[0], rows[2]])
    with pytest.raises(ValueError, match="prompt differs"):
        freeze.check_reference(rows, [{**rows[0], "prompt": []}, rows[1], rows[2]])
    with pytest.raises(ValueError, match="different items"):
        freeze.check_reference(rows[:1], [rows[0], rows[1]])


class ScriptedGenerator:
    """Answers every prompt with the correct solution of the fixture task; no model involved."""

    def __init__(self):
        self.calls = []

    def __call__(self, prompts, seed, max_new_tokens=None):
        self.calls.append((seed, len(prompts), max_new_tokens))
        return [Completion(ADD, 12, False) for _ in prompts]

    def describe(self):
        return {"calls": self.calls}


def parse(argv):
    """Arguments of a `run` over the two-seed fixture release unless the test names its seeds."""
    parser = cli.build_parser()
    if argv[0] == "run" and "--seeds" not in argv:
        argv = [*argv, "--seeds", "0", "1"]
    return parser, parser.parse_args(argv)


def test_run_scores_hf_style_model_and_writes_report_and_completions(release, tmp_path):
    parser, args = parse(
        ["run", "--model", "fake/model", "--data", str(release), "--out", str(tmp_path / "r.json"), "--workers", "2"]
        + ["--pools", "stdlib"]
    )
    generator = ScriptedGenerator()
    assert runner.run(args, parser, factory=lambda *_: generator) == 0
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert report["bench"]["manifest_sha256"] == dataset.load(release).sha256
    assert report["model"] == {
        "label": "fake/model",
        "kind": "hf",
        "model": "fake/model",
        "adapter": None,
        "base_url": None,
    }
    assert report["protocol"]["max_new_tokens"] == 700 and report["protocol"]["samples"] == 1
    slices = report["slices"]
    assert slices["mutated"]["passed"] == [2, 2] and slices["control"]["total"] == [2, 2]
    assert slices["mutated_in_place"]["total"] == [1, 1] and slices["mutated_module"]["total"] == [1, 1]
    assert report["families"]["semantic_tweak"]["mutated"]["mean"] == 1.0
    assert report["natural"]["natural-v1"]["items"] == 2
    assert report["natural"]["natural-v1"]["pass"]["mean"] == 1.0
    assert report["natural"]["natural-v1"]["rejected_candidates"] == {
        "natural-rejected": "rejected by the release gate"
    }
    assert [call[0] for call in generator.calls] == [0, 1, 0, 1]
    completions = read_jsonl(tmp_path / report["completions"])
    assert len(completions) == 8 + 4 and all(row["text"] == ADD for row in completions)
    assert {row.get("benchmark") for row in completions} == {None, "natural"}


def test_wrong_answers_fail_in_the_sandbox(release, tmp_path):
    parser, args = parse(["run", "--model", "m", "--data", str(release), "--out", str(tmp_path / "r.json")])
    args.pools = "stdlib"

    def answer(prompts, seed, max_new_tokens=None):
        return [Completion(SUB, 5, False) for _ in prompts]

    answer.describe = dict
    assert runner.run(args, parser, factory=lambda *_: answer) == 0
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert report["slices"]["mutated"]["passed"] == [0, 0]
    assert report["hygiene"]["statuses"] == {"failed": 8}
    assert report["natural"]["natural-v1"]["pass"]["mean"] == 0.0


def test_dry_run_checks_the_release_and_generates_nothing(release, tmp_path, capsys):
    parser, args = parse(["run", "--model", "m", "--data", str(release), "--pools", "stdlib", "--dry-run"])

    def refuse(*_):
        pytest.fail("a dry run built a generator")

    assert runner.run(args, parser, factory=refuse) == 0
    assert "8 own-eval rows over seeds [0, 1]" in capsys.readouterr().out
    parser, args = parse(["run", "--model", "m", "--data", str(release), "--seeds", "0", "--dry-run"])
    assert runner.run(args, parser, factory=refuse) == 0
    assert "4 own-eval rows over seeds [0]" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--model", "m", "--base-url", "http://x/v1"],
        ["--base-url", "http://x/v1"],
        ["--model", "m", "--model-name", "served"],
        ["--base-url", "http://x/v1", "--model-name", "n", "--adapter", "dir"],
        ["--model", "m", "--seeds", "0", "0"],
        ["--model", "m", "--max-new-tokens", "0"],
        ["--model", "m", "--adapter-label", "x"],
    ],
)
def test_model_arguments_are_checked(argv, release):
    parser, args = parse(["run", "--data", str(release), *argv])
    with pytest.raises(SystemExit):
        runner.run(args, parser, factory=lambda *_: pytest.fail("built a generator"))


def test_unknown_seed_and_natural_slice_exit_cleanly(release):
    for extra in (["--seeds", "7"], ["--natural-slices", "natural-v9"]):
        parser, args = parse(["run", "--model", "m", "--data", str(release), "--pools", "stdlib", *extra])
        with pytest.raises(SystemExit):
            runner.run(args, parser, factory=lambda *_: pytest.fail("built a generator"))


def test_numpy_items_need_the_container_marker(tmp_path, monkeypatch):
    root = tmp_path / "np"
    root.mkdir()
    make_release(root, numpy=True)
    monkeypatch.delenv(CONTAINER_MARKER, raising=False)
    parser, args = parse(["run", "--model", "m", "--data", str(root), "--seeds", "0"])
    with pytest.raises(RuntimeError, match="locked sandbox container"):
        runner.run(args, parser, factory=lambda *_: pytest.fail("built a generator"))
    parser, args = parse(["run", "--model", "m", "--data", str(root), "--seeds", "0", "--pools", "numpy", "--dry-run"])
    with pytest.raises(RuntimeError, match="locked sandbox container"):
        runner.run(args, parser, factory=lambda *_: pytest.fail("built a generator"))
    monkeypatch.setenv(CONTAINER_MARKER, "1")
    parser, args = parse(["run", "--model", "m", "--data", str(root), "--seeds", "0", "--dry-run"])
    assert runner.run(args, parser) == 0
    monkeypatch.delenv(CONTAINER_MARKER)
    parser, args = parse(
        ["run", "--model", "m", "--data", str(root), "--seeds", "0", "--pools", "stdlib", "--dry-run"]
    )
    assert runner.run(args, parser) == 0


def fake_chat(answer, seen):
    def request(http, *, timeout):
        payload = json.loads(http.data)
        seen.append(payload)
        reply = {
            "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 7},
        }
        return BytesIO(json.dumps(reply).encode())

    return request


def test_endpoint_generator_journals_and_resumes(tmp_path):
    seen = []
    generator = EndpointGenerator(
        "http://localhost:9/v1",
        "served",
        0.7,
        700,
        4096,
        "secret",
        3,
        tmp_path / "journal",
        request=fake_chat(ADD, seen),
    )
    prompts = [PROMPT, [*PROMPT, {"role": "user", "content": "again"}]]
    completions = generator(prompts, 0)
    assert completions == [Completion(ADD, 7, False)] * 2
    assert {payload["max_completion_tokens"] for payload in seen} == {4796}
    assert all(payload["model"] == "served" and payload["temperature"] == 0.7 for payload in seen)
    again = EndpointGenerator(
        "http://localhost:9/v1",
        "served",
        0.7,
        700,
        4096,
        "secret",
        3,
        tmp_path / "journal",
        request=fake_chat("x", seen),
    )
    assert again(prompts, 0) == completions and len(seen) == 2
    assert generator.describe()["completion_tokens"] == 14
    assert "secret" not in "".join(path.read_text(encoding="utf-8") for path in (tmp_path / "journal").iterdir())


def test_run_through_an_endpoint_reports_its_protocol(release, tmp_path):
    seen = []
    parser, args = parse(
        ["run", "--base-url", "http://localhost:9/v1", "--model-name", "served", "--reasoning-tokens", "100"]
        + ["--data", str(release), "--out", str(tmp_path / "api.json"), "--pools", "stdlib", "--label", "Hosted X"]
    )

    def factory(settings, namespace, journal_dir):
        return EndpointGenerator(
            namespace.base_url,
            namespace.model_name,
            settings.temperature,
            settings.max_new_tokens,
            namespace.reasoning_tokens,
            "unused",
            settings.workers,
            journal_dir,
            request=fake_chat(ADD, seen),
        )

    assert runner.run(args, parser, factory=factory) == 0
    report = json.loads((tmp_path / "api.json").read_text(encoding="utf-8"))
    assert report["model"]["label"] == "Hosted X" and report["model"]["kind"] == "endpoint"
    assert report["protocol"]["reasoning_tokens"] == 100
    assert report["slices"]["mutated"]["passed"] == [2, 2]
    assert {payload["max_completion_tokens"] for payload in seen} == {800}
    assert (tmp_path / "api.journal").is_dir()
    entry = leaderboard.entry_from_report(tmp_path / "api.json")
    assert (entry.label, entry.k, entry.serving) == ("Hosted X", "700+100", leaderboard.ENDPOINT)


def scored(seed: int, item: str, control: bool, passed: bool, family="rename", presentation="module") -> dict:
    return {
        "id": item + ("-control" if control else ""),
        "seed": seed,
        "family": family,
        "function": "f",
        "difficulty": 3,
        "control": control,
        "family_seen": True,
        "primary_family_seen": True,
        "presentation": presentation,
        "pool": "stdlib",
        "outcomes": [passed],
        "status": "passed" if passed else "failed",
        "detail": "",
        "empty": False,
        "new_tokens": 1,
        "truncated": False,
        "text": "",
    }


def fixture_rows(release_rows: list[dict], passes: dict[str, bool], seeds=(0, 1)) -> list[dict]:
    """Scored rows for every release row of `seeds`; mutated items pass as `passes` says, controls always pass."""
    return [
        scored(
            row["eval_seed"],
            row["id"].removesuffix("-control"),
            row["control"],
            row["control"] or passes[row["family"]],
            row["family"],
            row["presentation"],
        )
        for row in release_rows
        if row["eval_seed"] in seeds
    ]


def natural_scored(seed: int, name: str, passed: bool) -> dict:
    return {"benchmark": "natural", "id": f"natural-{name}", "seed": seed, "passed": passed}


SPEC = {"serving": "local", "k": "700", "temperature": 0.7}


@pytest.fixture
def entries(release):
    bench = dataset.load(release)
    strong = fixture_rows(bench.own, {"rename": True, "semantic_tweak": True})
    strong += [natural_scored(seed, name, True) for seed in (0, 1) for name in "ab"]
    weak = fixture_rows(bench.own, {"rename": True, "semantic_tweak": False})
    weak += [natural_scored(seed, name, name == "a") for seed in (0, 1) for name in "ab"]
    hosted = fixture_rows(bench.own, {"rename": False, "semantic_tweak": True}, seeds=(0,))
    # The hosted run lacks one control that the others scored, so the tables must restrict to shared items.
    hosted = [row for row in hosted if row["id"] != "rename-f-d3-1000000000-control"]
    return bench, [
        leaderboard.entry_from_rows(strong, {**SPEC, "label": "Strong"}),
        leaderboard.entry_from_rows(weak, {**SPEC, "label": "Weak", "notes": "ours"}),
        leaderboard.entry_from_rows(hosted, {**SPEC, "label": "Hosted", "serving": "api", "k": "700+4096"}),
    ]


def test_seed_zero_view_compares_rows_on_the_items_all_of_them_scored(entries):
    bench, rows = entries
    view = leaderboard.build_view(rows, bench, leaderboard.SEED_VIEW)
    assert view["items"] == {"seeds": [0], "mutated_per_seed": [2], "control_per_seed": [1], "natural": 2}
    by_model = {row["model"]: row for row in view["rows"]}
    assert by_model["Strong"]["metrics"]["mutated"] == {"rate": 1.0, "passed": 2, "total": 2}
    assert by_model["Weak"]["metrics"]["mutated"]["rate"] == 0.5
    assert by_model["Weak"]["metrics"]["in_place"] == {"rate": 0.0, "passed": 0, "total": 1}
    assert by_model["Weak"]["families"]["semantic_tweak"]["rate"] == 0.0
    assert by_model["Hosted"]["metrics"]["natural"] is None
    assert by_model["Strong"]["metrics"]["natural"] == {"rate": 1.0, "passed": 2, "total": 2}
    assert by_model["Weak"]["metrics"]["natural"]["rate"] == 0.5
    assert by_model["Strong"]["families"]["default_flip"] is None
    assert [row["model"] for row in view["rows"]][0] == "Strong"


def test_mean_view_covers_rows_with_several_seeds_only(entries):
    bench, rows = entries
    view = leaderboard.build_view(rows, bench, leaderboard.MEAN_VIEW)
    assert view["items"]["seeds"] == [0, 1]
    assert [row["model"] for row in view["rows"]] == ["Strong", "Weak"]
    weak = view["rows"][1]["metrics"]
    assert weak["mutated"]["rate"] == 0.5 and weak["mutated"]["std"] == 0.0
    assert leaderboard.cell(weak["mutated"]) == "50.0 ± 0.0"


def test_markdown_and_json_state_protocol_differences(entries):
    bench, rows = entries
    text = leaderboard.render_markdown(rows, bench)
    assert "## Evaluation seed 0 (every row)" in text and "## All seeds" in text
    assert "| Hosted | api | 700+4096 | 0.7 | 0 | no | - |" in text
    assert "| Weak | local | 700 | 0.7 | 0,1 | yes | ours |" in text
    assert "semantic_tweak†" in text and "100.0 (2/2)" in text and "n/a" in text
    document = json.loads(leaderboard.render_json(rows, bench))
    assert set(document) == {"views", "protocol"} and set(document["views"]) == {"seed0", "mean"}
    assert [row["k"] for row in document["protocol"]] == ["700", "700", "700+4096"]


def test_entries_file_verifies_sources_and_report_cli_renders(release, tmp_path, entries, capsys):
    _, rows = entries
    sources = tmp_path / "board" / "sources"
    sources.mkdir(parents=True)
    bench = dataset.load(release)
    scored_rows = fixture_rows(bench.own, {"rename": True, "semantic_tweak": True})
    write_jsonl(sources / "a.jsonl", scored_rows)
    digest = dataset.sha256_file(sources / "a.jsonl")
    listing = tmp_path / "board" / "entries.json"
    spec = {"label": "A", "path": "sources/a.jsonl", "sha256": digest, **SPEC}
    listing.write_text(json.dumps({"entries": [spec]}), encoding="utf-8")
    assert cli.main(["report", "--data", str(release), "--entries", str(listing)]) == 0
    assert "| A | 100.0 (2/2) |" in capsys.readouterr().out
    out = tmp_path / "board.json"
    assert (
        cli.main(["report", "--data", str(release), "--entries", str(listing), "--format", "json", "--out", str(out)])
        == 0
    )
    assert json.loads(out.read_text(encoding="utf-8"))["views"]["seed0"]["rows"][0]["model"] == "A"
    listing.write_text(json.dumps({"entries": [{**spec, "sha256": "0" * 64}]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["report", "--data", str(release), "--entries", str(listing)])
    with pytest.raises(SystemExit):
        cli.main(["report", "--data", str(release)])
    with pytest.raises(leaderboard.LeaderboardError, match="needs serving"):
        leaderboard.entry_from_rows(scored_rows, {"label": "x", "k": "1"})
    with pytest.raises(leaderboard.LeaderboardError, match="no own-eval rows"):
        leaderboard.entry_from_rows([natural_scored(0, "a", True)], {**SPEC, "label": "x"})


def test_report_of_a_real_run_feeds_the_leaderboard(release, tmp_path):
    parser, args = parse(["run", "--model", "fake/model", "--data", str(release), "--out", str(tmp_path / "r.json")])
    args.pools = "stdlib"
    assert runner.run(args, parser, factory=lambda *_: ScriptedGenerator()) == 0
    shutil.copy(tmp_path / "r.json", tmp_path / "copy.json")
    entry = leaderboard.entry_from_report(tmp_path / "copy.json")
    assert entry.label == "fake/model" and len(entry.own) == 8 and len(entry.natural) == 4
    view = leaderboard.build_view([entry], dataset.load(release), leaderboard.MEAN_VIEW)
    assert view["rows"][0]["metrics"]["mutated"]["rate"] == 1.0


def test_verify_command_reports_the_manifest_digest(release, capsys):
    assert cli.main(["verify", "--data", str(release)]) == 0
    out = capsys.readouterr().out
    assert "4 mutated + 4 control" in out and dataset.load(release).sha256 in out
    (release / dataset.OWN_FILE).write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["verify", "--data", str(release)])
