"""The judges' eval command with fakes: model resolution, evaluator flags, the scoring environment and the summary."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from docs_over_priors import judge
from docs_over_priors.eval import code_update_arena as cua
from docs_over_priors.eval import run_eval
from docs_over_priors.harness.environment import is_credential
from docs_over_priors.harness.sandbox_users import DEFAULT_UID_BASE, UID_BASE_ENV
from docs_over_priors.hf_jobs.stages import BASE_MODEL
from docs_over_priors.tests.test_cua_diagnostics import arena
from docs_over_priors.tests.test_run_eval import GOOD_SOLUTION, fenced

TOKEN = "hf_judge_test_value_not_a_real_token"
NOT_ROOT = 1000
DEV_ID = next(
    f"[a.b]:[add-argument]:[update-0]:[prog_syn-{n}]"
    for n in range(50)
    if cua.is_dev(f"[a.b]:[add-argument]:[update-0]:[prog_syn-{n}]")
)
TEST_ID = next(
    f"[a.b]:[add-argument]:[update-0]:[prog_syn-{n}]"
    for n in range(50)
    if not cua.is_dev(f"[a.b]:[add-argument]:[update-0]:[prog_syn-{n}]")
)


@pytest.fixture
def credential_free_environ(monkeypatch):
    """`main` drops credential variables from os.environ; unset this process's own first so monkeypatch restores all."""
    for name in [name for name in os.environ if is_credential(name)]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(judge, "protect_process", lambda: None)


def adapter_dir(path: Path, files=judge.ADAPTER_FILES) -> Path:
    path.mkdir(parents=True)
    for name in files:
        (path / name).write_text("{}")
    return path


def completion(item: str, sample: int, upass: bool, condition: str = "documented") -> dict:
    return {"benchmark": "code_update_arena", "id": item, "sample": sample, "condition": condition, "upass": upass}


@pytest.mark.parametrize("seeds", [[0, 1, 2], [3, 4, 5], [7]])
def test_contiguous_seeds_are_accepted(seeds):
    assert judge.contiguous(seeds) == seeds


@pytest.mark.parametrize("seeds", [[0, 2], [2, 1], [-1, 0], [1, 1]])
def test_other_seed_lists_are_refused(seeds):
    with pytest.raises(ValueError, match="contiguous"):
        judge.contiguous(seeds)


def test_the_evaluator_runs_the_stored_cua_settings_with_one_sample_per_seed():
    arguments = judge.evaluator_arguments([3, 4, 5], "all", 32)
    flags = dict(zip(arguments[1::2], arguments[2::2], strict=False))
    assert arguments[0] == "--external-only" and "--cua-half" not in arguments
    assert flags["--external"] == "code_update_arena" and flags["--cua-n"] == "670"
    assert flags["--temperature"] == "0.7" and flags["--batch-size"] == "32" and flags["--max-new-tokens"] == "700"
    assert flags["--cua-samples"] == "3" and flags["--cua-first-seed"] == "3"
    assert flags["--cua-conditions"] == "documented"
    assert judge.evaluator_arguments([0], "test", 16)[-2:] == ["--cua-half", "test"]
    # The flags parse as the evaluator's own: no option the evaluator would refuse.
    parsed = run_eval.parse_args(["--model", BASE_MODEL, *judge.evaluator_arguments([3, 4, 5], "dev", 32)])
    assert parsed.cua_samples == 3 and parsed.cua_first_seed == 3 and parsed.cua_half == "dev"


def test_the_base_model_needs_no_adapter_and_a_local_adapter_is_used_in_place(tmp_path):
    def refuse(*_):
        raise AssertionError("no download for the base model or a local folder")

    assert judge.resolve_model(BASE_MODEL, tmp_path / "in", refuse) == (None, None)
    local = adapter_dir(tmp_path / "local")
    assert judge.resolve_model(str(local), tmp_path / "in", refuse) == (local, None)


def test_an_incomplete_local_adapter_and_a_hub_repo_without_one_are_refused(tmp_path):
    partial = adapter_dir(tmp_path / "partial", files=("adapter_config.json",))
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        judge.resolve_model(str(partial), tmp_path / "in", lambda *_: None)
    with pytest.raises(ValueError, match="public LoRA adapter"):
        judge.resolve_model("someone/full-model", tmp_path / "in", lambda *_: None)
    fetched = []
    resolved = judge.resolve_model("owner/adapter", tmp_path / "in", lambda r, d: fetched.append(r) or (d, "abc123"))
    assert resolved == (tmp_path / "in", "abc123") and fetched == ["owner/adapter"]


def test_a_hub_adapter_is_downloaded_tokenless_at_the_commit_it_was_checked_at(tmp_path, monkeypatch):
    calls = []

    def model_info(repo_id, token):
        calls.append(("info", repo_id, token))
        names = ["adapter_config.json", "adapter_model.safetensors"] if repo_id == "owner/adapter" else ["config.json"]
        return SimpleNamespace(sha="abc123", siblings=[SimpleNamespace(rfilename=name) for name in names])

    def snapshot_download(repo_id, **kwargs):
        calls.append(("download", repo_id, kwargs))

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(model_info=model_info, snapshot_download=snapshot_download)
    )
    assert judge.fetch_adapter("owner/adapter", tmp_path) == (tmp_path, "abc123")
    assert calls[0] == ("info", "owner/adapter", False)
    kwargs = calls[1][2]
    assert kwargs["revision"] == "abc123" and kwargs["token"] is False and kwargs["local_dir"] == tmp_path
    assert sorted(kwargs["allow_patterns"]) == sorted(judge.ADAPTER_FILES)
    calls.clear()
    assert judge.fetch_adapter("someone/full-model", tmp_path) is None
    assert [call[0] for call in calls] == ["info"]


def test_the_summary_counts_documented_upass_per_seed_and_half():
    rows = [
        completion(DEV_ID, 0, True), completion(DEV_ID, 1, False),
        completion(TEST_ID, 0, True), completion(TEST_ID, 1, True),
        completion(TEST_ID, 0, False, condition="undocumented"),
        {"benchmark": "humaneval", "id": "h", "sample": 0, "condition": "documented", "upass": True},
    ]  # fmt: skip
    halves = judge.summarize(rows, [5, 6], "all", 2)
    assert halves["dev"]["per_seed"] == {
        "5": {"upass": 1, "items": 1, "rate": 100.0},
        "6": {"upass": 0, "items": 1, "rate": 0.0},
    }
    assert halves["test"]["upass"] == 2 and halves["test"]["samples"] == 2 and halves["test"]["mean_rate"] == 100.0
    assert halves["all"]["upass"] == 3 and halves["all"]["samples"] == 4 and halves["all"]["items"] == 2
    assert halves["all"]["mean_rate"] == 75.0 and halves["dev"]["sd_rate"] == pytest.approx(70.71, abs=0.01)
    only_test = judge.summarize([row for row in rows if row["id"] != DEV_ID], [5, 6], "test", 1)
    assert list(only_test) == ["test"] and only_test["test"]["upass"] == 2


@pytest.mark.parametrize(
    ("rows", "scorable"),
    [
        ([], 1),  # nothing scored
        ([completion(DEV_ID, 0, True)], 1),  # a seed is missing
        ([completion(DEV_ID, 0, True), completion(DEV_ID, 0, True)], 1),  # a duplicate in place of seed 6
        ([completion(DEV_ID, 0, True), completion(DEV_ID, 1, True)], 2),  # a scorable item has no completion
        ([completion(DEV_ID, k, True) for k in range(3)], 1),  # a sample beyond the seeds asked for
    ],
)
def test_a_summary_missing_a_completion_or_holding_one_twice_is_refused(rows, scorable):
    with pytest.raises(ValueError, match="expected one documented completion"):
        judge.summarize(rows, [5, 6], "all", scorable)


def owned_by(uid: int):
    """`prepare_work` as if `uid` owned the test's folder, which the host's own user owns."""
    real = judge.prepare_work

    def prepare(work, euid):
        assert euid == uid
        return real(work, Path(work).parent.stat().st_uid)

    return prepare


def fake_evaluator(calls: list, status: str = "ok"):
    def run(command, **kwargs):
        calls.append((command, kwargs))
        out = Path(command[command.index("--completions-out") + 1])
        samples = range(int(command[command.index("--cua-samples") + 1]))
        rows = [row for k in samples for row in (completion(DEV_ID, k, True), completion(TEST_ID, k, False))]
        out.write_text("\n".join(json.dumps(row) for row in rows))
        arena = {"status": status, "references": {"scorable": 2}}
        Path(command[command.index("--out") + 1]).write_text(json.dumps({"external": {"code_update_arena": arena}}))
        return SimpleNamespace(returncode=0)

    return run


def test_as_root_children_run_as_pool_users_after_the_credential_check(tmp_path, monkeypatch, credential_free_environ):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setattr(judge, "prepare_work", owned_by(0))
    calls, verified = [], []
    local = adapter_dir(tmp_path / "adapter")
    code = judge.main(
        ["--model", str(local), "--seeds", "0", "--work", str(tmp_path / "work")],
        run=fake_evaluator(calls), fetch=lambda *_: None, verify=verified.append, euid=lambda: 0,
    )  # fmt: skip
    assert code == 0 and verified == [DEFAULT_UID_BASE]
    command, kwargs = calls[0]
    assert command[1:5] == ["-m", "docs_over_priors.eval.run_eval", "--model", BASE_MODEL]
    assert command[command.index("--adapter") + 1] == str(local)
    assert command[command.index("--adapter-label") + 1] == str(local)
    environment = kwargs["env"]
    assert environment[UID_BASE_ENV] == str(DEFAULT_UID_BASE) and kwargs["cwd"] == judge.SOURCE_ROOT
    assert "HF_TOKEN" not in environment and "HF_TOKEN" not in os.environ
    assert "DOP_SANDBOX_CONTAINER" not in environment  # no claim of a locked container that is not there
    assert environment["HF_HOME"] == str(tmp_path / "work" / "hf")
    summary = json.loads((tmp_path / "work" / "out" / "summary.json").read_text())
    assert summary["sandbox_users"] is True and summary["seeds"] == [0] and summary["adapter_revision"] is None
    assert summary["halves"]["all"]["upass"] == 1 and summary["halves"]["dev"]["mean_rate"] == 100.0


def test_as_another_user_children_share_it_and_the_summary_says_so(tmp_path, monkeypatch, credential_free_environ):
    monkeypatch.setattr(judge, "prepare_work", owned_by(NOT_ROOT))
    calls, verified = [], []
    code = judge.main(
        ["--work", str(tmp_path / "work"), "--seeds", "1", "2"],
        run=fake_evaluator(calls), fetch=lambda *_: None, verify=verified.append, euid=lambda: NOT_ROOT,
    )  # fmt: skip
    command, kwargs = calls[0]
    assert code == 0 and verified == [None] and UID_BASE_ENV not in kwargs["env"]
    assert "--adapter" not in command and command[command.index("--cua-first-seed") + 1] == "1"
    assert json.loads((tmp_path / "work" / "out" / "summary.json").read_text())["sandbox_users"] is False


def test_a_failed_evaluation_returns_its_code_and_writes_no_summary(tmp_path, monkeypatch, credential_free_environ):
    monkeypatch.setattr(judge, "prepare_work", owned_by(NOT_ROOT))
    code = judge.main(
        ["--work", str(tmp_path / "work")],
        run=lambda *a, **k: SimpleNamespace(returncode=3), fetch=lambda *_: None, verify=lambda uid: None,
        euid=lambda: NOT_ROOT,
    )  # fmt: skip
    assert code == 3 and not (tmp_path / "work" / "out" / "summary.json").exists()
    code = judge.main(
        ["--work", str(tmp_path / "work")],
        run=fake_evaluator([], status="error"), fetch=lambda *_: None, verify=lambda uid: None, euid=lambda: NOT_ROOT,
    )  # fmt: skip
    assert code == 1 and not (tmp_path / "work" / "out" / "summary.json").exists()


def test_the_work_folder_must_be_the_judges_own_and_starts_with_an_empty_out(tmp_path):
    owner = tmp_path.stat().st_uid
    stale = tmp_path / "work" / "out" / "summary.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    out = judge.prepare_work(tmp_path / "work", owner)
    assert out == tmp_path / "work" / "out" and list(out.iterdir()) == []
    with pytest.raises(ValueError, match="belongs to another user"):
        judge.prepare_work(tmp_path / "work", owner + 1)


def test_a_linked_work_folder_or_entry_is_refused(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    try:
        (tmp_path / "link").symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("this host cannot create symbolic links")
    with pytest.raises(ValueError, match="symbolic link"):
        judge.prepare_work(tmp_path / "link", tmp_path.stat().st_uid)
    work = tmp_path / "work"
    work.mkdir()
    (work / "input").symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        judge.seal_work_folder(work)


def test_a_first_seed_shifts_every_sample_seed_and_the_default_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(cua, "probe_modules", lambda python=None: {})
    path, _ = arena(tmp_path, count=2)
    seeds = []

    def generate(prompts, seed, max_new_tokens):
        seeds.append(seed)
        return [fenced(GOOD_SOLUTION) for _ in prompts]

    shifted = cua.run(
        cua.Options(path, tmp_path, 0, 256, samples=2, conditions="documented", first_seed=3), generate, 1
    )
    assert seeds == [3, 4] and shifted["first_seed"] == 3 and shifted["samples"]["seeds"] == [3, 4]
    seeds.clear()
    default = cua.run(cua.Options(path, tmp_path, 0, 256, samples=2, conditions="documented"), generate, 1)
    assert seeds == [0, 1] and "first_seed" not in default and default["samples"]["seeds"] == [0, 1]
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--model", BASE_MODEL, "--external", "code_update_arena", "--cua-first-seed", "-1"])


def test_the_pool_user_itself_is_asked_which_credentials_it_can_read(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout=json.dumps(found_environ))

    monkeypatch.setattr(judge.subprocess, "run", run)
    monkeypatch.setattr(judge, "find_readable_files", lambda paths, uid: list(found_files))
    found_environ, found_files = [], []
    judge.verify_isolation(DEFAULT_UID_BASE)
    command, kwargs = calls[0]
    assert (
        kwargs["user"] == kwargs["group"] == DEFAULT_UID_BASE and kwargs["env"] == {} and kwargs["extra_groups"] == []
    )
    assert command[-1] == str(judge.SOURCE_ROOT) and "find_reachable_credentials" in command[-2]
    found_environ = ["HF_TOKEN in /proc/7/environ"]
    with pytest.raises(RuntimeError, match="HF_TOKEN in /proc/7/environ"):
        judge.verify_isolation(DEFAULT_UID_BASE)
    found_environ, found_files = [], ["/root/.cache/huggingface/token"]
    with pytest.raises(RuntimeError, match="huggingface/token"):
        judge.verify_isolation(DEFAULT_UID_BASE)


def test_a_probe_that_cannot_run_as_the_pool_user_stops_the_run_with_its_error(monkeypatch):
    def run(command, **kwargs):
        raise judge.subprocess.CalledProcessError(1, command, stderr="PermissionError: /workspace\n")

    monkeypatch.setattr(judge.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="uid 61000.*PermissionError: /workspace"):
        judge.verify_isolation(DEFAULT_UID_BASE)


def test_as_the_same_user_the_whole_process_tree_is_checked(monkeypatch):
    checked = []
    monkeypatch.setattr(judge, "verify_credentials_unreachable", lambda: checked.append(True))
    judge.verify_isolation(None)
    assert checked == [True]
