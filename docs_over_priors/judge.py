"""Score one model on CodeUpdateArena from a clean checkout inside the public Halo image: the judges' eval command.

    python -m docs_over_priors.judge --model mistralai/Ministral-3-8B-Instruct-2512-BF16
    python -m docs_over_priors.judge --model <owner>/<adapter repo>

`--model` is the base model's Hub id, or a LoRA adapter trained on it: a public Hub repository or a local directory
holding `adapter_config.json`. Nothing needs a token, Docker or an install: the base model, the adapter and the
CodeUpdateArena data are public downloads, and the evaluator is `python -m docs_over_priors.eval.run_eval` with the
settings of our stored CUA runs (670 sampled items, temperature 0.7, batch 32, the documented condition). Each seed
of `--seeds` (contiguous, default 0 1 2) is one full pass over the items with that sampling seed.

Model-written code runs only in the evaluator's contained children: as root, each with a uid of its own, after a check
that this uid can read no credential variable or credential file; always with an allow-listed environment and resource
limits. As another user than root, children run as that user, and the summary says so. Everything lands under `--work`
(default `$HALO_SCRATCH/dop-judge`, else `/tmp/dop-judge`), outside the checkout; `out/summary.json` there holds the
documented UPass per seed for the requested half (and for DEV, TEST and both when both halves run).
"""

import argparse
import ctypes
import json
import os
import shutil
import statistics
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from docs_over_priors.eval.code_update_arena import is_dev
from docs_over_priors.eval.settings import DEFAULT_BATCH_SIZE, DEFAULT_MAX_NEW_TOKENS, DEFAULT_TEMPERATURE
from docs_over_priors.harness.environment import (
    credential_files,
    drop_credentials,
    find_readable_files,
    verify_credentials_unreachable,
)
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.sandbox_users import DEFAULT_UID_BASE, UID_BASE_ENV
from docs_over_priors.hf_jobs.local_stages import build_eval_command, stage_environment
from docs_over_priors.hf_jobs.stages import BASE_MODEL

PR_SET_DUMPABLE = 4
SOURCE_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
CUA_ITEMS = 670
DEFAULT_SEEDS = (0, 1, 2)
HALVES = ("dev", "test", "all")
METRIC = "CodeUpdateArena documented UPass"
CUA = "code_update_arena"
# Run as the pool user: the credential variables of every process environment that user can read.
ENVIRON_PROBE = (
    "import json, sys; sys.path.insert(0, sys.argv[1]); "
    "from docs_over_priors.harness.environment import find_reachable_credentials; "
    "print(json.dumps(sorted({f'{n} in /proc/{p}/environ' for p, n in find_reachable_credentials()})))"
)
PROBE_SECONDS = 60


def protect_process() -> None:
    """Keep this process unreadable to the model code its children score."""
    if ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise RuntimeError("Could not protect the judge process")


def contiguous(seeds: list[int]) -> list[int]:
    if not seeds or min(seeds) < 0 or seeds != list(range(seeds[0], seeds[0] + len(seeds))):
        raise ValueError("--seeds must be contiguous non-negative integers in increasing order, such as 0 1 2")
    return seeds


def fetch_adapter(repo_id: str, destination: Path) -> tuple[Path, str] | None:
    """The adapter files of a public Hub repository at its current commit, downloaded without a token, and that
    commit; None when the repository holds no adapter."""
    from huggingface_hub import model_info, snapshot_download  # noqa: PLC0415 - in the image, not on the host

    info = model_info(repo_id, token=False)
    if ADAPTER_FILES[0] not in {sibling.rfilename for sibling in info.siblings or ()}:
        return None
    snapshot_download(
        repo_id, revision=info.sha, allow_patterns=list(ADAPTER_FILES), local_dir=destination, token=False
    )
    return destination, info.sha


def resolve_model(
    model: str, destination: Path, fetch: Callable[[str, Path], tuple[Path, str] | None]
) -> tuple[Path | None, str | None]:
    """The adapter directory `model` names and the Hub commit it came from; (None, None) for the base model itself.

    A local directory must hold a complete adapter; a Hub id other than the base must be a public adapter repository.
    The evaluator then checks that the adapter was trained on the base (`check_adapter_base`)."""
    if model == BASE_MODEL:
        return None, None
    local = Path(model)
    if local.is_dir():
        if not all((local / name).is_file() for name in ADAPTER_FILES):
            raise FileNotFoundError(f"{model} must hold {' and '.join(ADAPTER_FILES)}")
        return local, None
    fetched = fetch(model, destination)
    if fetched is None:
        raise ValueError(f"{model} is neither {BASE_MODEL} nor a public LoRA adapter repository trained on it")
    return fetched


def verify_isolation(uid: int | None) -> None:
    """Raise unless scored children can read no credential variable of any process and none of the known credential
    files (`credential_files`). With `uid`, the pool user they run as is asked itself: a root process's environment is
    closed to it, so the image's own variables in PID 1 do not count. Network endpoints are not probed."""
    if uid is None:
        verify_credentials_unreachable()
        return
    try:
        probe = subprocess.run(
            [sys.executable, "-I", "-S", "-c", ENVIRON_PROBE, str(SOURCE_ROOT)],
            cwd="/",
            env={},
            user=uid,
            group=uid,
            extra_groups=[],
            capture_output=True,
            text=True,
            timeout=PROBE_SECONDS,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"the credential probe could not run as uid {uid} (the checkout must be readable by every user): "
            f"{error.stderr.strip()[-500:]}"
        ) from error
    found = json.loads(probe.stdout) + find_readable_files(credential_files(), uid)
    if found:
        raise RuntimeError(f"scored code could read {', '.join(found)}; start the judge with no credential set")


def prepare_work(work: Path, uid: int) -> Path:
    """The work folder, owned by `uid` and not a link, with an empty `out/`: the judge changes modes and writes results
    there, as root when it runs as root, so a folder another user planted is refused."""
    if work.is_symlink():
        raise ValueError(f"{work} is a symbolic link; pass a real folder as --work")
    work.mkdir(parents=True, exist_ok=True)
    if work.stat().st_uid != uid:
        raise ValueError(f"{work} belongs to another user; pass an empty --work that uid {uid} owns")
    out = work / "out"
    if out.is_symlink():
        raise ValueError(f"{out} is a symbolic link; remove it")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    return out


def seal_work_folder(root: Path) -> None:
    """Let the children's users pass through `root` and `tmp/` (their working directories live there, under random
    names) and nothing else: the inputs, the caches and the outputs stay root's alone."""
    root.chmod(0o711)
    for entry in root.iterdir():
        if entry.is_symlink():
            raise ValueError(f"{entry} is a symbolic link; the judge seals only real entries")
        entry.chmod(0o711 if entry.name == "tmp" else 0o700 if entry.is_dir() else 0o600)


def judge_environment(root: Path, *, as_root: bool) -> dict[str, str]:
    """The evaluator's environment: no credential, every cache under `root`, and children dropped to pool users when
    this process is root. It does not claim the locked sandbox container (DOP_SANDBOX_CONTAINER), which is not here,
    so the evaluator's container-only item pools refuse to run; CodeUpdateArena does not need it."""
    environment = stage_environment(root, SOURCE_ROOT)
    environment.pop(CONTAINER_MARKER, None)
    if as_root:
        environment[UID_BASE_ENV] = str(DEFAULT_UID_BASE)
    return environment


def evaluator_arguments(seeds: list[int], half: str, batch_size: int) -> list[str]:
    """The flags of the stored CUA runs (`_results/rc-next-train/run_modal.sh`), documented condition only."""
    arguments = [
        "--external-only", "--external", CUA, "--seeds", "0",
        "--max-new-tokens", str(DEFAULT_MAX_NEW_TOKENS), "--temperature", str(DEFAULT_TEMPERATURE),
        "--batch-size", str(batch_size), "--cua-n", str(CUA_ITEMS), "--cua-samples", str(len(seeds)),
        "--cua-first-seed", str(seeds[0]), "--cua-conditions", "documented",
    ]  # fmt: skip
    return arguments if half == "all" else [*arguments, "--cua-half", half]


def summarize(rows: Iterable[dict], seeds: list[int], half: str, scorable: int) -> dict:
    """Documented UPass per seed for `half` (and for DEV and TEST apart when `half` is `all`), with the mean and the
    standard deviation over seeds. Raises unless there is exactly one completion per scorable item and seed."""
    rows = [row for row in rows if row.get("benchmark") == CUA and row["condition"] == "documented"]
    keys = [(row["id"], row["sample"]) for row in rows]
    items = {item for item, _ in keys}
    if (
        not rows
        or len(set(keys)) != len(keys)
        or {sample for _, sample in keys} != set(range(len(seeds)))
        or len(items) != scorable
        or len(rows) != scorable * len(seeds)
    ):
        raise ValueError(
            f"expected one documented completion for each of {scorable} scorable items and {len(seeds)} seeds; got "
            f"{len(rows)} rows ({len(set(keys))} distinct) over {len(items)} items"
        )
    halves = {}
    for name in HALVES if half == "all" else (half,):
        chosen = [row for row in rows if name == "all" or is_dev(row["id"]) == (name == "dev")]
        if not chosen:
            raise ValueError(f"the evaluator scored no {name} item")
        per_seed = {}
        for index, seed in enumerate(seeds):
            sample = [row for row in chosen if row["sample"] == index]
            passed = sum(bool(row["upass"]) for row in sample)
            per_seed[str(seed)] = {"upass": passed, "items": len(sample), "rate": round(100 * passed / len(sample), 2)}
        rates = [value["rate"] for value in per_seed.values()]
        halves[name] = {
            "items": len({row["id"] for row in chosen}),
            "upass": sum(value["upass"] for value in per_seed.values()),
            "samples": len(chosen),
            "mean_rate": round(statistics.mean(rates), 2),
            "sd_rate": round(statistics.stdev(rates), 2) if len(rates) > 1 else 0.0,
            "per_seed": per_seed,
        }
    return halves


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m docs_over_priors.judge",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", default=BASE_MODEL, help=f"{BASE_MODEL} or a LoRA adapter on it (Hub id or folder)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="contiguous sampling seeds")
    parser.add_argument("--half", choices=HALVES, default="all", help="CodeUpdateArena DEV half, TEST half or both")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="lower it on a GPU under 80 GB")
    parser.add_argument("--work", type=Path, help="output folder (default: $HALO_SCRATCH/dop-judge or /tmp/dop-judge)")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    fetch: Callable[[str, Path], tuple[Path, str] | None] = fetch_adapter,
    verify: Callable[[int | None], None] = verify_isolation,
    euid: Callable[[], int] = lambda: os.geteuid(),
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        seeds = contiguous(args.seeds)
    except ValueError as error:
        parser.error(str(error))
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    protect_process()
    dropped = drop_credentials()
    if dropped:
        sys.stderr.write(f"ignoring credential variables: {', '.join(sorted(dropped))}\n")
    work = args.work or Path(os.environ.get("HALO_SCRATCH") or "/tmp") / "dop-judge"
    user = euid()
    out = prepare_work(work, user)
    adapter, revision = resolve_model(args.model, work / "input" / "adapter", fetch)
    as_root = user == 0
    environment = judge_environment(work, as_root=as_root)
    if as_root:
        seal_work_folder(work)
        verify(DEFAULT_UID_BASE)
    else:
        verify(None)
        sys.stderr.write("not root: scored children run as this user, not as a pool user of their own\n")
    completions, result = out / "completions.jsonl", out / "result.json"
    command = build_eval_command(
        BASE_MODEL,
        result,
        evaluator_arguments(seeds, args.half, args.batch_size),
        adapter=adapter,
        adapter_label=args.model if adapter is not None else None,
        completions_out=completions,
    )
    code = run(command, cwd=SOURCE_ROOT, env=environment, check=False).returncode
    if code != 0:
        sys.stderr.write(f"the evaluator exited with {code}; see {result}\n")
        return code
    arena = json.loads(result.read_text(encoding="utf-8"))["external"][CUA]
    if arena["status"] != "ok":
        sys.stderr.write(f"CodeUpdateArena did not run: {arena['status']}; see {result}\n")
        return 1
    rows = [json.loads(line) for line in completions.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {
        "metric": METRIC,
        "unit": "% of samples",
        "model": args.model,
        "adapter_revision": revision,
        "seeds": seeds,
        "half": args.half,
        "sandbox_users": as_root,
        "halves": summarize(rows, seeds, args.half, arena["references"]["scorable"]),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for half, values in summary["halves"].items():
        seeds_text = ", ".join(f"seed {seed}: {value['rate']}" for seed, value in values["per_seed"].items())
        sys.stdout.write(
            f"{METRIC} {half.upper()} ({values['items']} items): {values['mean_rate']} +- {values['sd_rate']} "
            f"({seeds_text}; {values['upass']}/{values['samples']} samples)\n"
        )
    sys.stdout.write(f"summary written to {out / 'summary.json'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
