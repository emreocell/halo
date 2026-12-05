"""The judges' eval command with fakes: model resolution, evaluator flags, the scoring environment and the summary."""

import hashlib
import io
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


def completion(item: str, sample: int, upass: bool, condition: str = "documented", **extra) -> dict:
    return {
        "benchmark": "code_update_arena", "id": item, "sample": sample, "condition": condition, "upass": upass, **extra
    }  # fmt: skip


def pinned_data(path: Path) -> Path:
    """`fetch_arena` without the download: the pinned file's path, as the evaluator is told to read it."""
    return path


def summary_of(work: Path, model: str = BASE_MODEL, half: str = "all", seeds=(1, 2, 3)) -> Path:
    return work / "out" / judge.run_name(model, half, list(seeds)) / "summary.json"


@pytest.mark.parametrize("seeds", [[0, 1, 2], [3, 4, 5], [7]])
def test_contiguous_seeds_are_accepted(seeds):
    assert judge.contiguous(seeds) == seeds


@pytest.mark.parametrize("seeds", [[0, 2], [2, 1], [-1, 0], [1, 1]])
def test_other_seed_lists_are_refused(seeds):
    with pytest.raises(ValueError, match="contiguous"):
        judge.contiguous(seeds)


def test_the_evaluator_runs_the_stored_cua_settings_with_one_sample_per_seed():
    data = Path("input") / "arena.jsonl"
    arguments = judge.evaluator_arguments([3, 4, 5], "all", 32, data)
    rest = [argument for argument in arguments if argument != "--external-only"]
    flags = dict(zip(rest[::2], rest[1::2], strict=True))
    assert "--external-only" in arguments and "--cua-half" not in arguments
    assert flags["--model-revision"] == judge.BASE_REVISION and flags["--cua-data"] == str(data)
    assert flags["--external"] == "code_update_arena" and flags["--cua-n"] == "670"
    assert flags["--temperature"] == "0.7" and flags["--batch-size"] == "32" and flags["--max-new-tokens"] == "700"
    assert flags["--cua-samples"] == "3" and flags["--cua-first-seed"] == "3"
    assert flags["--cua-conditions"] == "documented"
    assert judge.evaluator_arguments([0], "test", 16, data)[-2:] == ["--cua-half", "test"]
    # The flags parse as the evaluator's own: no option the evaluator would refuse.
    parsed = run_eval.parse_args(["--model", BASE_MODEL, *judge.evaluator_arguments([3, 4, 5], "dev", 32, data)])
    assert parsed.cua_samples == 3 and parsed.cua_first_seed == 3 and parsed.cua_half == "dev"
    assert parsed.model_revision == judge.BASE_REVISION and parsed.cua_data == data


def test_the_base_model_and_the_arena_are_pinned_to_the_stored_runs_revisions():
    assert judge.BASE_MODEL == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert judge.BASE_REVISION == "fb3313d27dd71163eb24636a1845883489b542f2"
    assert judge.CUA_REVISION == "3fe9d5f914524241a9e09b379464b5e8ac7472db"
    assert judge.CUA_SHA256 == "d5380a7fa2e7b95ba28c1066ad4eb4214b771d84f35ab104b12ac9da3e8ebd27"
    assert f"/resolve/{judge.CUA_REVISION}/" in judge.CUA_URL and "/main/" not in judge.CUA_URL


def test_the_arena_is_downloaded_once_at_its_pinned_commit_and_checked(tmp_path, monkeypatch):
    body = b'{"prog_syn_id": "x"}\n'
    opened = []

    def urlopen(url, timeout):
        opened.append(url)
        return io.BytesIO(body)

    monkeypatch.setattr(judge.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(judge, "CUA_SHA256", hashlib.sha256(body).hexdigest())
    target = tmp_path / "cua" / "arena.jsonl"
    assert judge.fetch_arena(target) == target and target.read_bytes() == body
    assert judge.fetch_arena(target) == target and opened == [judge.CUA_URL]
    target.write_bytes(body + b"tampered")
    with pytest.raises(ValueError, match="not the pinned"):
        judge.fetch_arena(target)
    assert opened == [judge.CUA_URL]  # a wrong local copy is refused, never silently replaced


def test_a_download_with_the_wrong_digest_is_never_put_in_place(tmp_path, monkeypatch):
    monkeypatch.setattr(judge.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"not the arena"))
    target = tmp_path / "cua" / "arena.jsonl"
    with pytest.raises(ValueError, match="not the pinned"):
        judge.fetch_arena(target)
    assert list(target.parent.iterdir()) == []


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
        "5": {"upass": 1, "items": 1, "decided": 1, "stale_unrun": 0, "rate": 100.0},
        "6": {"upass": 0, "items": 1, "decided": 1, "stale_unrun": 0, "rate": 0.0},
    }
    assert halves["test"]["upass"] == 2 and halves["test"]["samples"] == 2 and halves["test"]["mean_rate"] == 100.0
    assert halves["test"]["decided"] == 2 and halves["test"]["stale_unrun"] == 0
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


def test_a_stale_unrun_sample_leaves_the_denominator_and_is_reported_as_in_the_evaluator():
    second = next(
        f"[a.b]:[add-argument]:[update-1]:[prog_syn-{n}]"
        for n in range(50)
        if cua.is_dev(f"[a.b]:[add-argument]:[update-1]:[prog_syn-{n}]")
    )
    rows = [
        completion(DEV_ID, 0, True, status="ok"),
        completion(second, 0, False, status=cua.STALE_UNRUN, stale_unrun=True),
        completion(DEV_ID, 1, False, status="ok"),
        completion(second, 1, True, status="ok"),
    ]
    dev = judge.summarize(rows, [0, 1], "dev", 2)["dev"]
    assert dev["per_seed"]["0"] == {"upass": 1, "items": 2, "decided": 1, "stale_unrun": 1, "rate": 100.0}
    assert dev["per_seed"]["1"] == {"upass": 1, "items": 2, "decided": 2, "stale_unrun": 0, "rate": 50.0}
    assert (dev["samples"], dev["decided"], dev["stale_unrun"]) == (4, 3, 1)
    assert dev["statuses"] == {"ok": 3, cua.STALE_UNRUN: 1}
    only_stale = [completion(DEV_ID, 0, False, status=cua.STALE_UNRUN)]
    with pytest.raises(ValueError, match="UPass is undefined"):
        judge.summarize(only_stale, [0], "dev", 1)


def owned_by(uid: int):
    """`prepare_work` as if `uid` owned the test's folder, which the host's own user owns."""
    real = judge.prepare_work

    def prepare(work, euid, name):
        assert euid == uid
        return real(work, Path(work).parent.stat().st_uid, name)

    return prepare


def fake_evaluator(calls: list, status: str = "ok", sha256: str = judge.CUA_SHA256, revision=judge.BASE_REVISION):
    def run(command, **kwargs):
        calls.append((command, kwargs))
        out = Path(command[command.index("--completions-out") + 1])
        samples = range(int(command[command.index("--cua-samples") + 1]))
        rows = [row for k in samples for row in (completion(DEV_ID, k, True), completion(TEST_ID, k, False))]
        out.write_text("\n".join(json.dumps(row) for row in rows))
        arena = {"status": status, "references": {"scorable": 2}, "dataset": {"sha256": sha256}}
        result = {"settings": {"model_revision": revision}, "external": {"code_update_arena": arena}}
        Path(command[command.index("--out") + 1]).write_text(json.dumps(result))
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
        get_data=pinned_data,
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
    data = tmp_path / "work" / "input" / "cua" / judge.CUA_REVISION / cua.DATASET_FILE
    assert command[command.index("--cua-data") + 1] == str(data)
    assert command[command.index("--model-revision") + 1] == judge.BASE_REVISION
    summary = json.loads(summary_of(tmp_path / "work", str(local), seeds=[0]).read_text())
    assert summary["sandbox_users"] is True and summary["seeds"] == [0] and summary["adapter_revision"] is None
    assert summary["halves"]["all"]["upass"] == 1 and summary["halves"]["dev"]["mean_rate"] == 100.0
    assert summary["halves"]["all"]["stale_unrun"] == 0 and summary["halves"]["all"]["decided"] == 2
    assert summary["pins"] == {
        "base_model": BASE_MODEL,
        "base_revision": judge.BASE_REVISION,
        "cua_dataset_revision": judge.CUA_REVISION,
        "cua_sha256": judge.CUA_SHA256,
    }


def test_as_another_user_children_share_it_and_the_summary_says_so(tmp_path, monkeypatch, credential_free_environ):
    monkeypatch.setattr(judge, "prepare_work", owned_by(NOT_ROOT))
    calls, verified = [], []
    code = judge.main(
        ["--work", str(tmp_path / "work"), "--seeds", "1", "2"],
        run=fake_evaluator(calls), fetch=lambda *_: None, verify=verified.append, euid=lambda: NOT_ROOT,
        get_data=pinned_data,
    )  # fmt: skip
    command, kwargs = calls[0]
    assert code == 0 and verified == [None] and UID_BASE_ENV not in kwargs["env"]
    assert "--adapter" not in command and command[command.index("--cua-first-seed") + 1] == "1"
    assert json.loads(summary_of(tmp_path / "work", seeds=[1, 2]).read_text())["sandbox_users"] is False


def test_each_model_run_writes_its_own_folder_and_an_earlier_run_is_kept(
    tmp_path, monkeypatch, credential_free_environ
):
    monkeypatch.setattr(judge, "prepare_work", owned_by(NOT_ROOT))
    work = tmp_path / "work"
    local = adapter_dir(tmp_path / "adapter")
    for arguments in (["--seeds", "1"], ["--model", str(local), "--seeds", "1"], ["--seeds", "1", "--half", "dev"]):
        code = judge.main(
            ["--work", str(work), *arguments],
            run=fake_evaluator([]), fetch=lambda *_: None, verify=lambda uid: None, euid=lambda: NOT_ROOT,
            get_data=pinned_data,
        )  # fmt: skip
        assert code == 0
    base = summary_of(work, seeds=[1])
    assert json.loads(base.read_text())["model"] == BASE_MODEL
    assert json.loads(summary_of(work, str(local), seeds=[1]).read_text())["model"] == str(local)
    assert json.loads(summary_of(work, half="dev", seeds=[1]).read_text())["half"] == "dev"
    before = base.read_bytes()
    with pytest.raises(ValueError, match="earlier run"):
        judge.main(
            ["--work", str(work), "--seeds", "1"],
            run=fake_evaluator([]), fetch=lambda *_: None, verify=lambda uid: None, euid=lambda: NOT_ROOT,
            get_data=pinned_data,
        )  # fmt: skip
    assert base.read_bytes() == before


def test_a_result_on_other_data_than_the_pinned_file_is_refused(tmp_path, monkeypatch, credential_free_environ):
    monkeypatch.setattr(judge, "prepare_work", owned_by(NOT_ROOT))
    code = judge.main(
        ["--work", str(tmp_path / "work"), "--seeds", "1"],
        run=fake_evaluator([], sha256="0" * 64), fetch=lambda *_: None, verify=lambda uid: None,
        euid=lambda: NOT_ROOT, get_data=pinned_data,
    )  # fmt: skip
    assert code == 1 and not summary_of(tmp_path / "work", seeds=[1]).exists()


def test_a_result_from_another_base_revision_is_refused(tmp_path, monkeypatch, credential_free_environ):
    monkeypatch.setattr(judge, "prepare_work", owned_by(NOT_ROOT))
    code = judge.main(
        ["--work", str(tmp_path / "work"), "--seeds", "1"],
        run=fake_evaluator([], revision=None), fetch=lambda *_: None, verify=lambda uid: None,
        euid=lambda: NOT_ROOT, get_data=pinned_data,
    )  # fmt: skip
    assert code == 1 and not summary_of(tmp_path / "work", seeds=[1]).exists()


def test_a_failed_evaluation_returns_its_code_and_writes_no_summary(tmp_path, monkeypatch, credential_free_environ):
    monkeypatch.setattr(judge, "prepare_work", owned_by(NOT_ROOT))
    code = judge.main(
        ["--work", str(tmp_path / "work")],
        run=lambda *a, **k: SimpleNamespace(returncode=3), fetch=lambda *_: None, verify=lambda uid: None,
        euid=lambda: NOT_ROOT, get_data=pinned_data,
    )  # fmt: skip
    assert code == 3 and not summary_of(tmp_path / "work").exists()
    code = judge.main(
        ["--work", str(tmp_path / "work")],
        run=fake_evaluator([], status="error"), fetch=lambda *_: None, verify=lambda uid: None, euid=lambda: NOT_ROOT,
        get_data=pinned_data,
    )  # fmt: skip
    assert code == 1 and not summary_of(tmp_path / "work").exists()


def test_the_work_folder_must_be_the_judges_own_and_a_run_never_empties_another(tmp_path):
    owner = tmp_path.stat().st_uid
    earlier = tmp_path / "work" / "out" / "other__all__seeds0-2" / "summary.json"
    earlier.parent.mkdir(parents=True)
    earlier.write_text("{}")
    out = judge.prepare_work(tmp_path / "work", owner, "model__all__seeds0-2")
    assert out == tmp_path / "work" / "out" / "model__all__seeds0-2" and list(out.iterdir()) == []
    assert earlier.read_text() == "{}"
    (out / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="earlier run"):
        judge.prepare_work(tmp_path / "work", owner, "model__all__seeds0-2")
    assert (out / "summary.json").read_text() == "{}"
    with pytest.raises(ValueError, match="belongs to another user"):
        judge.prepare_work(tmp_path / "work", owner + 1, "x")


def test_a_run_name_is_a_safe_folder_name_for_hub_ids_and_paths():
    assert judge.run_name(BASE_MODEL, "all", [0, 1, 2]) == "mistralai_Ministral-3-8B-Instruct-2512-BF16__all__seeds0-2"
    assert judge.run_name("/abs/../adapter dir/", "dev", [3]) == "abs_.._adapter_dir__dev__seeds3-3"
    assert "/" not in judge.run_name("../..", "test", [0]) and judge.run_name("..", "test", [0]).startswith("model")


def test_a_linked_work_folder_or_entry_is_refused(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    try:
        (tmp_path / "link").symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("this host cannot create symbolic links")
    with pytest.raises(ValueError, match="symbolic link"):
        judge.prepare_work(tmp_path / "link", tmp_path.stat().st_uid, "run")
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
