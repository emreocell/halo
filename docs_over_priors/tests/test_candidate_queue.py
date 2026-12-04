"""The candidate queue with fakes: manifest checks, dry-run commands, resume, cost refusal and the selection rule."""

import hashlib
import json
from pathlib import Path

import pytest

from docs_over_priors.anywhere import cli, evals
from docs_over_priors.anywhere.candidates import ManifestError, load_manifest, verify_manifest
from docs_over_priors.anywhere.queue_backends import group_flags, modal_eval_flags
from docs_over_priors.anywhere.queue_runner import eval_arguments
from docs_over_priors.anywhere.selection import (
    format_selection,
    is_dev,
    select,
    selection_to_json,
)
from docs_over_priors.eval import run_eval
from docs_over_priors.hf_jobs import cli as hf_cli
from docs_over_priors.hf_jobs.stages import BASE_MODEL
from docs_over_priors.tests.test_anywhere import FakeHost, FakeRunner

SENTINEL_TOKEN = "hf_SENTINEL_QUEUE_TOKEN_0123456789"
ADAPTER_URI = "hf://datasets/owner/halo-dop-work/runs/{name}-0123456789ab/outputs/adapter"
RESAMPLES = 200
NL = chr(10)


# --- fixtures -------------------------------------------------------------------------------------------------------


def training_rows(count: int, tag: str) -> str:
    row = {"prompt": [{"role": "user", "content": tag}, {"role": "assistant", "content": "a"}]}
    return "".join(json.dumps({**row, "n": number}) + "\n" for number in range(count))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def entry(path: Path, name: str, role: str = "candidate", seed=None, **extra) -> dict:
    return {
        "name": name,
        "label": name.upper(),
        "role": role,
        "path": str(path),
        "sha256": digest(path),
        "rows": sum(1 for line in path.read_text().splitlines() if line),
        "teacher_share": 0.1,
        "description": f"candidate {name}",
        "seed": seed,
        **extra,
    }


@pytest.fixture
def workspace(tmp_path: Path) -> dict:
    """A manifest with the reference b, candidates c2 and r, control a (seed 43), and the stored base/b completions."""
    files = {name: tmp_path / f"{name}.jsonl" for name in ("b", "c2", "r", "a")}
    for name, path in files.items():
        path.write_text(training_rows(3 if name != "r" else 4, name), encoding="utf-8")
    stored = {
        name: write_jsonl(tmp_path / f"stored_{name}.jsonl", [{"benchmark": "humaneval", "id": "x"}])
        for name in ("base", "b")
    }
    completions = {"eval": [str(stored["base"])], "side_effects": [str(stored["base"])]}
    manifest = {
        "version": 1,
        "base": completions,
        "candidates": [
            entry(
                files["b"], "b", "reference", results={"eval": [str(stored["b"])], "side_effects": [str(stored["b"])]}
            ),
            entry(files["c2"], "c2"),
            entry(files["r"], "r"),
            entry(files["a"], "a", "control", seed=43),
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    keys = tmp_path / "keys.ps1"
    keys.write_text("# fake key wrapper\n")
    return {"manifest": path, "raw": manifest, "files": files, "stored": stored, "keys": keys, "tmp": tmp_path,
            "results": tmp_path / "out" / "queue-results", "scratch": tmp_path / "volume"}  # fmt: skip


def rewrite(workspace: dict, mutate) -> None:
    raw = json.loads(workspace["manifest"].read_text())
    mutate(raw)
    workspace["manifest"].write_text(json.dumps(raw), encoding="utf-8")


class FakeKeyedRunner:
    """Stands in for the key wrapper: records every command and writes what the real hf or modal command would."""

    def __init__(self, fail_when=None):
        self.calls: list[list[str]] = []
        self.fail_when = fail_when

    def __call__(self, argv, log, environment):
        argv = list(argv)
        self.calls.append(argv)
        if self.fail_when and self.fail_when(argv):
            return 1
        log.parent.mkdir(parents=True, exist_ok=True)
        text = " ".join(argv)
        if "hf_jobs train" in text:
            name = argv[argv.index("--output-name") + 1]
            with log.open("ab") as sink:
                sink.write(f"noise\n{ADAPTER_URI.format(name=name)}\n".encode())
        elif "hf_jobs eval" in text:
            Path(argv[argv.index("--out") + 1]).parent.mkdir(parents=True, exist_ok=True)
            Path(argv[argv.index("--out") + 1]).write_text("{}")
            Path(argv[argv.index("--completions-out") + 1]).write_text('{"id": "x"}\n')
        elif "run_eval.py" in text:
            Path(argv[argv.index("--out") + 1]).write_text("{}")
        elif "volume get" in text:
            Path(argv[-2]).write_text('{"id": "x"}\n')
        return 0

    def commands(self, needle: str) -> list[str]:
        return [" ".join(argv) for argv in self.calls if needle in " ".join(argv)]


def invoke(workspace: dict, *extra: str, runner=None, keyed=None, environ=None):
    lines: list[str] = []
    runner = runner if runner is not None else FakeRunner()
    keyed = keyed if keyed is not None else FakeKeyedRunner()
    argv = ["queue", "--manifest", str(workspace["manifest"]), "--results-dir", str(workspace["results"])]
    argv += ["--scratch", str(workspace["scratch"]), "--keys-script", str(workspace["keys"]), *extra]
    workspace["scratch"].mkdir(exist_ok=True)
    code = cli.main(argv, runner=runner, keyed_runner=keyed, host=FakeHost(), environ=environ or {}, say=lines.append)
    return code, lines, runner, keyed


# --- manifest -------------------------------------------------------------------------------------------------------


def test_manifest_loads_and_verifies(workspace):
    manifest = load_manifest(workspace["manifest"])
    verify_manifest(manifest)
    assert [c.name for c in manifest.candidates] == ["b", "c2", "r", "a"]
    assert [c.name for c in manifest.select(None)] == ["c2", "r", "a"], "the reference is never queued"
    assert manifest.select(["R", "C2"])[0].name == "c2" and manifest.candidates[3].overrides == ("seed=43",)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda files: files["c2"].write_text(training_rows(3, "other")), "sha256"),
        (lambda files: files["c2"].unlink(), "does not exist"),
    ],
)
def test_verify_refuses_a_changed_or_missing_file(workspace, damage, message):
    damage(workspace["files"])
    with pytest.raises(ManifestError, match=message):
        verify_manifest(load_manifest(workspace["manifest"]))


def test_verify_refuses_wrong_row_count_and_non_prompt_rows(workspace):
    rewrite(workspace, lambda raw: raw["candidates"][1].update(rows=99))
    with pytest.raises(ManifestError, match="has 3 rows, the manifest says 99"):
        verify_manifest(load_manifest(workspace["manifest"]))
    path = workspace["files"]["r"]
    path.write_text('{"prompt": []}\n{"nothing": 1}\n')
    rewrite(workspace, lambda raw: raw["candidates"][1].update(rows=3))
    rewrite(workspace, lambda raw: raw["candidates"][2].update(sha256=digest(path), rows=2))
    with pytest.raises(ManifestError, match="no `prompt` message list"):
        verify_manifest(load_manifest(workspace["manifest"]))


def test_manifest_refuses_bad_names_roles_and_reference_counts(workspace):
    rewrite(workspace, lambda raw: raw["candidates"][1].update(name="Has Space"))
    with pytest.raises(ManifestError, match="lowercase slug"):
        load_manifest(workspace["manifest"])
    rewrite(workspace, lambda raw: raw["candidates"][1].update(name="c2", role="winner"))
    with pytest.raises(ManifestError, match="role must be"):
        load_manifest(workspace["manifest"])
    rewrite(workspace, lambda raw: raw["candidates"][1].update(role="candidate", results=raw["base"]))
    with pytest.raises(ManifestError, match="only a reference lists"):
        load_manifest(workspace["manifest"])
    rewrite(workspace, lambda raw: raw["candidates"][1].update(role="candidate"))
    rewrite(workspace, lambda raw: raw["candidates"][1].pop("results"))
    rewrite(workspace, lambda raw: raw["candidates"].pop(0))
    with pytest.raises(ManifestError, match="exactly one reference"):
        load_manifest(workspace["manifest"])


def test_only_names_unknown_candidates_and_never_the_reference(workspace):
    manifest = load_manifest(workspace["manifest"])
    with pytest.raises(ManifestError, match="names no candidate"):
        manifest.select(["nope"])
    with pytest.raises(ManifestError, match="only already-trained references"):
        manifest.select(["b"])


# --- dry-run commands -----------------------------------------------------------------------------------------------


def test_dry_run_docker_prints_commands_and_writes_nothing(workspace):
    code, lines, runner, _ = invoke(
        workspace, "--backend", "docker", "--only", "a", "--dry-run", environ={"HF_TOKEN": SENTINEL_TOKEN}
    )
    text = "\n".join(lines)
    assert code == 0 and not runner.calls and not workspace["results"].exists()
    assert SENTINEL_TOKEN not in text
    runs = [line for line in lines if line.startswith("docker run --rm") and "container prefetch" not in line]
    assert len(runs) == 3, "train, final eval and side-effect eval of one candidate; no base evaluation"
    assert all("HF_TOKEN" not in line for line in runs)  # only the prefetch container receives the token
    sandboxes = [line for line in lines if line.startswith("docker run -d")]
    assert len(sandboxes) == 2 and all("--network none" in line for line in sandboxes)  # one per evaluation
    assert "--override seed=43" in runs[0] and "--override" not in runs[1]
    assert "--external mbpp_test --external faithqa" in runs[2] and "gsm8k" not in runs[2]
    assert "--cua-n 670 --cua-samples 3" in runs[1] and "--difficulty 3" in runs[1] and "--seeds 0 1 2" in runs[1]
    assert "dop-anywhere-a-base" not in text


def test_dry_run_hf_and_modal_commands(workspace):
    _, hf_lines, _, keyed = invoke(workspace, "--backend", "hf", "--only", "a", "--dry-run", "--max-usd", "50")
    hf = "\n".join(hf_lines)
    assert not keyed.calls and "docs_over_priors.hf_jobs train --config-name sft_rft" in hf
    assert "--override seed=43" in hf and "--max-cost 50.0" in hf
    assert "hf_jobs eval --model base --adapter" in hf and "--external-only" in hf
    assert hf.count("--completions-out") == 2
    _, modal_lines, _, keyed = invoke(workspace, "--backend", "modal", "--only", "a", "--dry-run")
    modal = "\n".join(modal_lines)
    assert not keyed.calls and "modal volume put halo-dop-smoke" in modal and "--overrides seed=43" in modal
    assert "train_halo.py --stage merge --output-name queue-a" in modal
    assert "--model /mnt/halo/merged/queue-a" in modal and "'0 1 2'" in modal
    assert "--external code_update_arena,natural,general,humaneval" in modal
    assert "--external mbpp_test,faithqa" in modal and "--external-only" in modal
    assert not workspace["results"].exists()


def test_queue_side_effect_pass_is_greedy_external_only_mbpp_and_faithqa_in_every_launcher():
    arguments = eval_arguments("side-effects")
    parsed = run_eval.parse_args(["--model", BASE_MODEL, *arguments])
    assert parsed.external_only and parsed.temperature == 0 and parsed.external == ["mbpp_test", "faithqa"]
    hf = hf_cli.build_parser().parse_args(
        ["eval", "--external-only", "--seeds", "0", "--temperature", "0", "--external", "mbpp_test,faithqa"]
    )
    emitted = hf_cli.eval_arguments(hf)
    assert emitted[-1] == "--external-only" and emitted[-5:-1] == ["--external", "mbpp_test", "--external", "faithqa"]
    assert eval_arguments("final") == evals.build_final_arguments()


def test_modal_flag_translation():
    flags = ["--seeds", "0", "1", "--n", "128", "--external-only", "--external", "a", "--external", "b"]
    assert group_flags(flags)[2] == ("--external-only", [])
    assert modal_eval_flags(flags) == ["--seeds", "0 1", "--n", "128", "--external-only", "--external", "a,b"]


# --- real runs with fakes, resume ----------------------------------------------------------------------------------


def test_docker_queue_writes_results_and_resumes(workspace):
    code, lines, runner, _ = invoke(workspace, "--backend", "docker", "--only", "c2")
    results = workspace["results"]
    assert code == 0, NL.join(lines)
    for name in (
        "eval_c2.json",
        "completions_c2.jsonl",
        "eval_c2-side-effects.json",
        "completions_c2-side-effects.jsonl",
    ):
        assert (results / name).is_file(), name
    assert json.loads((results / "train_c2.json").read_text())["adapter"].endswith("adapter")
    assert [job.label for job, _, _ in runner.calls if job.label != "pull"] == ["train", "c2", "c2-side-effects"]
    code, lines, runner, _ = invoke(workspace, "--backend", "docker", "--only", "c2")
    assert code == 0 and not runner.calls, "a finished queue starts nothing"
    assert sum(line.startswith("skip") for line in lines) == 3
    (results / "completions_c2.jsonl").unlink()
    code, _, runner, _ = invoke(workspace, "--backend", "docker", "--only", "c2")
    assert code == 0 and (results / "completions_c2.jsonl").is_file()
    assert "train" not in [job.label for job, _, _ in runner.calls]


def test_a_changed_seed_makes_the_old_markers_stale(workspace):
    invoke(workspace, "--backend", "docker", "--only", "a")
    rewrite(workspace, lambda raw: raw["candidates"][3].update(seed=44))
    code, _, runner, _ = invoke(workspace, "--backend", "docker", "--only", "a")
    train = [job for job, _, _ in runner.calls if job.label == "train"]
    assert code == 0 and len(train) == 1 and "seed=44" in " ".join(train[0].argv)


def test_hf_queue_reads_the_adapter_uri_and_moves_staged_results(workspace):
    code, lines, _, keyed = invoke(workspace, "--backend", "hf", "--only", "c2", "--max-usd", "100")
    assert code == 0, NL.join(lines)
    evals = keyed.commands("hf_jobs eval")
    assert len(evals) == 2 and all(ADAPTER_URI.format(name="c2") in command for command in evals)
    assert (workspace["results"] / "eval_c2-side-effects.json").is_file()
    assert not (workspace["results"] / "staging" / "c2-final").exists()
    assert json.loads((workspace["results"] / "train_c2.json").read_text()) == {
        "adapter": ADAPTER_URI.format(name="c2")
    }


def test_modal_queue_fetches_completions_from_the_volume(workspace):
    code, lines, _, keyed = invoke(workspace, "--backend", "modal", "--only", "c2", "--max-usd", "100")
    assert code == 0, NL.join(lines)
    assert len(keyed.commands("volume get halo-dop-smoke eval_out/queue-c2-final.jsonl")) == 1
    assert (workspace["results"] / "completions_c2.jsonl").read_text() == '{"id": "x"}\n'


def test_a_failed_candidate_does_not_stop_the_others(workspace):
    keyed = FakeKeyedRunner(fail_when=lambda argv: "queue-c2" in " ".join(argv) and "--stage train" in " ".join(argv))
    code, lines, _, keyed = invoke(
        workspace, "--backend", "modal", "--only", "c2", "r", "--max-usd", "100", keyed=keyed
    )
    assert code == 1
    assert any(line.startswith("FAILED c2") for line in lines) and "failed candidates: c2" in "\n".join(lines)
    assert (workspace["results"] / "eval_r.json").is_file() and not (workspace["results"] / "eval_c2.json").exists()


# --- cost ---------------------------------------------------------------------------------------------------------


def test_a_cost_estimate_above_max_usd_refuses_before_starting(workspace, capsys):
    code, lines, _, keyed = invoke(workspace, "--backend", "modal", "--max-usd", "5")
    assert code == 1 and not keyed.calls and not workspace["results"].exists()
    assert "above --max-usd 5.00" in capsys.readouterr().err
    assert any(line.startswith("estimate (modal") for line in lines)


def test_a_paid_backend_needs_max_usd_and_docker_does_not(workspace, capsys):
    code, _, _, keyed = invoke(workspace, "--backend", "hf", "--only", "c2")
    assert code == 1 and not keyed.calls and "pass --max-usd" in capsys.readouterr().err
    code, _, runner, _ = invoke(workspace, "--backend", "docker", "--only", "c2")
    assert code == 0 and runner.calls
    _, lines, _, _ = invoke(workspace, "--backend", "modal", "--only", "c2", "--dry-run", "--max-usd", "0.01")
    assert any("c2" in line for line in lines), "a dry run prints the estimate and the commands whatever the cap"


def test_only_the_pending_steps_are_priced(workspace):
    invoke(workspace, "--backend", "docker", "--only", "c2")
    _, lines, _, _ = invoke(workspace, "--backend", "docker", "--only", "c2", "r")
    assert "estimate (docker, list price, rough): 3 steps" in "\n".join(lines)


def test_usd_per_hour_overrides_the_list_price(workspace):
    _, lines, _, _ = invoke(workspace, "--backend", "docker", "--only", "c2", "--dry-run", "--usd-per-hour", "10")
    assert "estimate (docker, list price, rough): 3 steps, about" in lines[0] and "0.00 USD" not in lines[0]


# --- selection ------------------------------------------------------------------------------------------------------

DEV_IDS = [f"cua-{n}" for n in range(400) if is_dev(f"cua-{n}")][:12]
TEST_IDS = [f"cua-{n}" for n in range(400) if not is_dev(f"cua-{n}")][:8]
TASKS = 20


def cua_rows(ids: list[str], upass_samples: int) -> list[dict]:
    """Three documented samples per item; the first `upass_samples` samples over the items (in order) pass."""
    rows, remaining = [], upass_samples
    for item in ids:
        for sample in range(3):
            passed = remaining > 0
            remaining -= passed
            rows.append(
                {"benchmark": "code_update_arena", "id": item, "condition": "documented", "sample": sample,
                 "new_all": passed, "upass": passed, "stale_unrun": False}
            )  # fmt: skip
    return rows


def model_rows(*, dev, test, humaneval=15, general=15, mbpp=15, in_place=0.5) -> tuple[list[dict], list[dict]]:
    """(final-pass rows, side-effect rows): the first `k` of 20 tasks pass in each pass/fail slice."""
    final = cua_rows(DEV_IDS, dev) + cua_rows(TEST_IDS, test)
    final += [{"benchmark": "humaneval", "id": f"h{n}", "sample": 0, "passed": n < humaneval} for n in range(TASKS)]
    final += [{"benchmark": "general", "id": f"g{n}", "seed": 0, "passed": n < general} for n in range(TASKS)]
    final += [
        {"id": f"o{n}", "seed": 0, "control": False, "presentation": "in_place", "outcomes": [n < in_place * 10]}
        for n in range(10)
    ]
    side = [{"benchmark": "mbpp_test", "id": f"m{n}", "sample": 0, "passed": n < mbpp} for n in range(TASKS)]
    return final, side


@pytest.fixture
def plan(workspace) -> dict:
    """base, B and a place to add candidates: `add(name, role, **model)` writes their queue results."""
    tmp = workspace["tmp"]

    def stored(name, **model):
        final, side = model_rows(**model)
        return {"eval": [str(write_jsonl(tmp / f"{name}_f.jsonl", final))],
                "side_effects": [str(write_jsonl(tmp / f"{name}_s.jsonl", side))]}  # fmt: skip

    raw = json.loads(workspace["manifest"].read_text())
    raw["base"] = stored("base", dev=10, test=10)
    raw["candidates"][0]["results"] = stored("b", dev=20, test=18)
    raw["candidates"] = [raw["candidates"][0]]
    workspace["raw"] = raw
    results = workspace["results"]
    results.mkdir(parents=True)

    def add(name, role="candidate", **model):
        raw["candidates"].append(entry(workspace["files"]["c2"], name, role))
        final, side = model_rows(**model)
        write_jsonl(results / f"completions_{name}.jsonl", final)
        write_jsonl(results / f"completions_{name}-side-effects.jsonl", side)
        workspace["manifest"].write_text(json.dumps(raw), encoding="utf-8")

    workspace["add"] = add
    return workspace


def run_selection(plan, **kwargs):
    manifest = load_manifest(plan["manifest"])
    calls: list[str] = []
    selection = select(manifest, plan["results"], resamples=RESAMPLES, test_hook=calls.append)
    return selection, calls, format_selection(selection, manifest.reference())


def test_dev_half_is_the_even_last_hex_digit_of_the_id_hash():
    for item in ("a", "b", "[math.comb]:[add-function]", "cua-7"):
        assert is_dev(item) == (hashlib.sha256(item.encode()).hexdigest()[-1] in "02468ace")
    assert DEV_IDS and TEST_IDS and not set(DEV_IDS) & set(TEST_IDS)


def test_the_best_qualifier_wins_and_only_its_test_half_is_computed(plan):
    plan["add"]("c2", dev=25, test=21)
    plan["add"]("r", dev=30, test=19)
    plan["add"]("weak", dev=20, test=24)
    selection, calls, text = run_selection(plan)
    assert selection.winner.name == "r" and calls == ["r"]
    assert [r.name for r in selection.results if r.qualifies] == ["c2", "r"], "DEV equal to B's does not qualify"
    assert "Winner: R (DEV 30 of 36)" in text and "TEST half of the winner only" in text
    assert selection.test["passes"] == 19 and selection.test["items"] == len(TEST_IDS)
    saved = selection_to_json(selection)
    assert saved["winner"] == "r" and not any("test" in key for entry in saved["candidates"] for key in entry)
    assert "87.5" not in text and "100.0" not in text, "no other candidate's TEST rate is shown"


def test_a_regression_vs_base_disqualifies_even_the_best_dev(plan):
    plan["add"]("c2", dev=34, test=20, humaneval=5)
    plan["add"]("r", dev=26, test=20, humaneval=12)
    selection, _, text = run_selection(plan)
    assert [r.regressions for r in selection.results] == [["humaneval"], []], "5 of 20 vs base 15 is significant"
    assert selection.winner.name == "r", "a drop of 3 (p=0.25) is not a regression"
    assert "humaneval-0.500(p=" in text.replace(" ", "") or "humaneval" in text


@pytest.mark.parametrize("metric", ["humaneval", "general", "mbpp"])
def test_each_gate_metric_can_block_a_candidate(plan, metric):
    plan["add"]("c2", dev=30, test=20, **{metric: 4})
    selection, calls, text = run_selection(plan)
    assert selection.winner is None and not calls
    assert selection.results[0].regressions == ["mbpp_test" if metric == "mbpp" else metric]
    assert "stays B" in text and "No TEST-half number is shown" in text


def test_a_positive_or_insignificant_change_passes_the_gate(plan):
    plan["add"]("c2", dev=30, test=20, humaneval=19, general=14, mbpp=15)
    selection, _, _ = run_selection(plan)
    assert selection.results[0].regressions == [] and selection.winner.name == "c2"


def test_ties_on_dev_go_to_humaneval_then_to_in_place(plan):
    plan["add"]("low", dev=27, test=20, humaneval=15, in_place=0.9)
    plan["add"]("high", dev=27, test=20, humaneval=17, in_place=0.1)
    assert run_selection(plan)[0].winner.name == "high"
    plan["add"]("same-he", dev=27, test=20, humaneval=17, in_place=0.8)
    assert run_selection(plan)[0].winner.name == "same-he", "equal DEV and HumanEval: higher own in_place"
    plan["add"]("dev-wins", dev=28, test=3, humaneval=15, in_place=0.0)
    assert run_selection(plan)[0].winner.name == "dev-wins", "DEV outranks both tie-breakers"


def test_a_full_tie_keeps_manifest_order(plan):
    plan["add"]("first", dev=27, test=20)
    plan["add"]("second", dev=27, test=20)
    assert run_selection(plan)[0].winner.name == "first"


def test_test_half_never_selects_or_qualifies(plan):
    plan["add"]("test-star", dev=15, test=24)
    plan["add"]("dev-star", dev=22, test=0)
    selection, calls, _ = run_selection(plan)
    assert selection.winner.name == "dev-star" and calls == ["dev-star"]
    assert not selection.results[0].qualifies


def test_no_qualifier_means_b_stays_and_no_test_numbers(plan):
    plan["add"]("c2", dev=20, test=24)
    selection, calls, text = run_selection(plan)
    assert selection.winner is None and selection.test is None and not calls
    assert selection_to_json(selection)["test_half_of_winner"] is None and "stays B" in text


def test_a_control_is_reported_but_never_selected(plan):
    plan["add"]("a", "control", dev=35, test=24)
    plan["add"]("c2", dev=22, test=20)
    selection, _, text = run_selection(plan)
    assert selection.winner.name == "c2" and "control (not selectable)" in text


def test_pending_and_incomplete_candidates_are_listed_not_selected(plan):
    plan["add"]("c2", dev=30, test=20)
    raw = plan["raw"]
    raw["candidates"].append(entry(plan["files"]["r"], "r"))
    plan["manifest"].write_text(json.dumps(raw), encoding="utf-8")
    selection, _, text = run_selection(plan)
    assert selection.pending == ["r"] and "pending (no results yet): r" in text
    results = plan["results"]
    final = [
        row
        for row in map(json.loads, (results / "completions_c2.jsonl").read_text().splitlines())
        if row.get("benchmark") != "general"
    ]
    write_jsonl(results / "completions_c2.jsonl", final)
    selection, _, text = run_selection(plan)
    assert selection.winner is None and "incomplete: no general" in text


def test_dev_passes_are_counted_on_items_decided_in_base_and_b_too(plan):
    plan["add"]("c2", dev=30, test=20)
    results = plan["results"]
    rows = list(map(json.loads, (results / "completions_c2.jsonl").read_text().splitlines()))
    dropped = DEV_IDS[0]
    for row in rows:
        if row.get("id") == dropped:
            row["stale_unrun"] = True
    write_jsonl(results / "completions_c2.jsonl", rows)
    selection, _, _ = run_selection(plan)
    assert selection.results[0].dev_samples == 33, (
        "an undecided item leaves its three samples out, as the 984 of the plan"
    )


def test_report_action_prints_and_saves_the_selection(plan, capsys):
    plan["add"]("c2", dev=25, test=21)
    lines: list[str] = []
    code = cli.main(
        [
            "queue",
            "report",
            "--manifest",
            str(plan["manifest"]),
            "--results-dir",
            str(plan["results"]),
            "--resamples",
            "200",
        ],
        say=lines.append,
    )
    assert code == 0 and "Winner: C2" in "\n".join(lines)
    saved = json.loads((plan["results"] / "selection.json").read_text())
    assert saved["winner"] == "c2" and saved["test_half_of_winner"]["items"] == len(TEST_IDS)


def test_verify_action_lists_the_manifest(workspace):
    lines: list[str] = []
    assert cli.main(["queue", "verify", "--manifest", str(workspace["manifest"])], say=lines.append) == 0
    assert any(line.startswith("a ") and "43" in line for line in lines) and "manifest verified" in lines[-1]


# --- adapter candidates and a named reference -----------------------------------------------------------------------


def adapter_entry(folder: Path, name: str = "soup", **extra) -> dict:
    folder.mkdir(exist_ok=True)
    (folder / "adapter_config.json").write_text('{"peft_type": "LORA"}')
    (folder / "adapter_model.safetensors").write_bytes(b"weights of " + name.encode())
    return {"name": name, "label": name.upper(), "role": "candidate", "adapter": str(folder),
            "sha256": digest(folder / "adapter_model.safetensors"), "description": "a weight average", **extra}  # fmt: skip


def add_adapter(workspace: dict, **extra) -> Path:
    folder = workspace["tmp"] / "soup-adapter"
    rewrite(workspace, lambda raw: raw["candidates"].append(adapter_entry(folder, **extra)))
    return folder


def test_an_adapter_candidate_is_verified_by_its_weights_and_takes_no_training_fields(workspace):
    folder = add_adapter(workspace)
    manifest = load_manifest(workspace["manifest"])
    verify_manifest(manifest)
    soup = manifest.select(["soup"])[0]
    assert soup.adapter == folder and soup.path is None and soup.rows is None
    (folder / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ManifestError, match="adapter_model.safetensors has sha256"):
        verify_manifest(manifest)
    (folder / "adapter_config.json").unlink()
    with pytest.raises(ManifestError, match=r"lacks \['adapter_config.json'\]"):
        verify_manifest(manifest)
    for extra, message in (({"rows": 3}, r"drop \['rows'\]"), ({"seed": 43}, r"drop \['seed'\]")):
        rewrite(workspace, lambda raw: raw["candidates"].pop())
        add_adapter(workspace, **extra)
        with pytest.raises(ManifestError, match=message):
            load_manifest(workspace["manifest"])


def test_modal_merges_an_adapter_candidate_without_training_and_evaluates_it(workspace):
    folder = add_adapter(workspace)
    code, lines, _, keyed = invoke(workspace, "--backend", "modal", "--only", "soup", "--max-usd", "100")
    assert code == 0, NL.join(lines)
    assert not keyed.commands("--stage train") and not keyed.commands("--stage merge --output-name")
    assert keyed.commands(f"volume put halo-dop-smoke {folder} adapters/queue-soup --force")
    merges = keyed.commands("--stage merge-adapter --adapter-path adapters/queue-soup --output-name queue-soup")
    evals = keyed.commands("run_eval.py")
    assert len(merges) == 1 and len(evals) == 2 and all("--model /mnt/halo/merged/queue-soup" in e for e in evals)
    results = workspace["results"]
    assert json.loads((results / "train_soup.json").read_text()) == {"model": "/mnt/halo/merged/queue-soup"}
    assert (results / "completions_soup.jsonl").is_file() and (
        results / "completions_soup-side-effects.jsonl"
    ).is_file()
    code, lines, _, keyed = invoke(workspace, "--backend", "modal", "--only", "soup", "--max-usd", "100")
    assert code == 0 and not keyed.calls and sum(line.startswith("skip") for line in lines) == 3


def test_docker_evaluates_a_trained_adapter_folder_and_hf_refuses_it(workspace):
    folder = add_adapter(workspace)
    code, lines, runner, _ = invoke(workspace, "--backend", "docker", "--only", "soup")
    assert code == 1 and not runner.calls and "lacks ['trainer_state.json']" in NL.join(lines)
    (folder / "trainer_state.json").write_text("{}")
    code, lines, runner, _ = invoke(workspace, "--backend", "docker", "--only", "soup")
    assert code == 0, NL.join(lines)
    assert "train" not in [job.label for job, _, _ in runner.calls]
    assert json.loads((workspace["results"] / "train_soup.json").read_text()) == {"adapter": str(folder)}
    code, lines, _, keyed = invoke(workspace, "--backend", "hf", "--only", "soup", "--max-usd", "100")
    assert code == 1 and not keyed.calls and "run adapter candidates with --backend modal or docker" in NL.join(lines)


def test_the_adapter_step_is_priced_and_dry_run_prints_the_merge(workspace):
    add_adapter(workspace)
    _, lines, _, keyed = invoke(workspace, "--backend", "modal", "--only", "soup", "--dry-run")
    text = NL.join(lines)
    assert not keyed.calls and "adapter-soup" in text and "train-soup" not in text
    assert "train_halo.py --stage merge-adapter --adapter-path adapters/queue-soup" in text


def test_a_named_reference_replaces_b_and_is_not_ranked(plan):
    plan["add"]("rc", dev=30, test=20)
    plan["add"]("better", dev=31, test=22)
    plan["add"]("between", dev=25, test=22)
    manifest = load_manifest(plan["manifest"])
    against_b = select(manifest, plan["results"], resamples=RESAMPLES)
    assert [r.name for r in against_b.results if r.qualifies] == ["rc", "better", "between"]
    calls: list[str] = []
    selection = select(manifest, plan["results"], resamples=RESAMPLES, test_hook=calls.append, reference_name="rc")
    assert [r.name for r in selection.results] == ["better", "between"], "the reference itself is not ranked"
    assert [r.reference_dev_passes for r in selection.results] == [30, 30]
    assert selection.winner.name == "better" and calls == ["better"]
    assert selection.test["reference_rate"] == 20 / (3 * len(TEST_IDS))
    text = format_selection(selection, manifest.reference("RC"))
    assert "(reference 30)" in text and "vs base" in text and " and RC " in text
    with pytest.raises(ManifestError, match="names no candidate"):
        manifest.reference("nope")


def test_a_named_reference_needs_its_queue_results(plan):
    plan["add"]("rc", dev=30, test=20)
    (plan["results"] / "completions_rc-side-effects.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="the reference rc has no queue results"):
        select(load_manifest(plan["manifest"]), plan["results"], resamples=RESAMPLES, reference_name="rc")


def test_report_action_takes_a_reference(plan):
    plan["add"]("rc", dev=30, test=20)
    plan["add"]("c2", dev=25, test=21)
    lines: list[str] = []
    argv = ["queue", "report", "--manifest", str(plan["manifest"]), "--results-dir", str(plan["results"])]
    code = cli.main([*argv, "--resamples", "200", "--reference", "rc"], say=lines.append)
    text = NL.join(lines)
    assert code == 0 and "No candidate qualifies: the submitted model stays RC" in text and "(reference 30)" in text
    assert json.loads((plan["results"] / "selection.json").read_text())["winner"] is None
