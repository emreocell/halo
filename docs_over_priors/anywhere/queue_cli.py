"""`python -m docs_over_priors.anywhere queue`: run the candidate queue, verify the manifest, or report the selection.

queue --manifest M --backend docker|hf|modal [--only NAME ...] [--dry-run] [--max-usd N] [--results-dir D]
queue verify --manifest M
queue report --manifest M [--results-dir D] [--reference NAME] [--seeds]
"""

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path

from docs_over_priors.anywhere.candidates import Manifest, load_manifest, result_files, verify_manifest
from docs_over_priors.anywhere.pipeline import Pipeline, Settings
from docs_over_priors.anywhere.preflight import Host
from docs_over_priors.anywhere.queue_backends import Backend, DockerBackend, HfBackend, ModalBackend
from docs_over_priors.anywhere.queue_runner import Queue
from docs_over_priors.anywhere.seed_replicas import format_seed_view, seed_view, write_seed_view
from docs_over_priors.anywhere.selection import format_selection, select, write_selection
from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.eval.paired import DEFAULT_RESAMPLES
from docs_over_priors.modal.experiment import DEFAULT_KEYS_SCRIPT, Runner
from docs_over_priors.modal.experiment_workspace import validate_results_dir

BACKENDS = ("docker", "hf", "modal")
ACTIONS = ("run", "verify", "report")
RESULTS_FOLDER = "queue-results"
SEED_VIEW_FILE = "seed_view.json"
QUEUE_RUN_NAME = "queue"


def non_negative_number(value: str) -> float:
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Expected a non-negative number")
    return number


def add_queue_parser(stages, add_host_arguments: Callable[[argparse.ArgumentParser], None]) -> None:
    queue = stages.add_parser(
        "queue", help="train and evaluate every candidate of a manifest, or report the selection"
    )
    queue.add_argument("action", nargs="?", choices=ACTIONS, default="run", help="`run` (default), `verify`, `report`")
    queue.add_argument("--manifest", type=Path, required=True, help="candidates/manifest.json")
    queue.add_argument(
        "--results-dir",
        type=Path,
        help=f"eval_<name>.json and completions_<name>.jsonl (default: <manifest dir>/{RESULTS_FOLDER})",
    )
    queue.add_argument("--backend", choices=BACKENDS, help="where to train and evaluate (run only)")
    queue.add_argument("--only", nargs="+", metavar="NAME", help="only these candidates, by slug or label")
    queue.add_argument("--max-usd", type=non_negative_number, help="refuse to start when the estimate is above this")
    queue.add_argument(
        "--usd-per-hour", type=non_negative_number, help="override the backend's list price per GPU hour"
    )
    queue.add_argument(
        "--keys-script", type=Path, default=DEFAULT_KEYS_SCRIPT, help="the key wrapper hf and modal run through"
    )
    queue.add_argument("--modal-scripts", type=Path, help="folder holding the Modal scripts (default: this repo's)")
    queue.add_argument(
        "--resamples", type=int, default=DEFAULT_RESAMPLES, help="permutation draws of the paired tests"
    )
    queue.add_argument(
        "--reference",
        metavar="NAME",
        help="report only: compare with this candidate's queue results instead of the manifest's reference",
    )
    queue.add_argument(
        "--seeds",
        action="store_true",
        help=f"report only: also show each candidate beside its seed replications, all items ({SEED_VIEW_FILE})",
    )
    add_host_arguments(queue)
    queue.set_defaults(run_name=QUEUE_RUN_NAME)


def resolve_results_dir(args: argparse.Namespace) -> Path:
    path = args.results_dir or args.manifest.resolve().parent / RESULTS_FOLDER
    return validate_results_dir(path.resolve().parent, path.resolve().name)


def build_backend(
    args: argparse.Namespace,
    argv: list[str],
    *,
    runner,
    keyed_runner: Runner,
    host: Host,
    environ: Mapping[str, str],
    say: Callable[[str], None],
    build_settings,
    secrets: Mapping[str, str],
) -> Backend:
    rate = None if args.usd_per_hour is None else (args.usd_per_hour, args.usd_per_hour)
    if args.backend == "docker":
        template = build_settings(args, argv, environ, host, secrets)

        def make_pipeline(settings: Settings, say: Callable[[str], None]) -> Pipeline:
            return Pipeline(settings, runner=runner, host=host, environment=environ, secrets=secrets, say=say)

        backend = DockerBackend(template, make_pipeline)
        if rate is not None:
            backend.usd_per_hour = rate
        return backend
    if not args.dry_run and not args.keys_script.is_file():
        raise FileNotFoundError(f"the key wrapper {args.keys_script} does not exist: pass --keys-script")
    if args.backend == "hf":
        return HfBackend(args.keys_script, keyed_runner, args.max_usd, rate)
    return ModalBackend(
        args.keys_script, keyed_runner, args.modal_scripts.resolve() if args.modal_scripts else None, rate
    )


def verify(manifest: Manifest, say: Callable[[str], None]) -> int:
    """Every training file against its hash and rows, and every listed completions file as parseable JSON Lines."""
    verify_manifest(manifest)
    for path in result_files(manifest):
        if not path.is_file():
            raise FileNotFoundError(f"listed results file {path} does not exist")
        read_jsonl(path)
    say(f"{'name':<11}{'role':<11}{'rows':>6}{'teacher':>9}  {'seed':<5}sha256")
    for candidate in manifest.candidates:
        seed = "-" if candidate.seed is None else str(candidate.seed)
        rows = "adapter" if candidate.adapter else f"{candidate.rows:>6}{candidate.teacher_share:>8.1%}"
        say(f"{candidate.name:<11}{candidate.role:<11}{rows:>14}  {seed:<5}{candidate.sha256[:16]}")
    say(f"manifest verified: {len(manifest.candidates)} training files, {len(result_files(manifest))} results files")
    return 0


def run_queue(
    args: argparse.Namespace,
    argv: list[str],
    *,
    runner,
    keyed_runner: Runner,
    host: Host,
    environ: Mapping[str, str],
    say: Callable[[str], None],
    build_settings,
    secrets: Mapping[str, str],
) -> int:
    manifest = load_manifest(args.manifest)
    results_dir = resolve_results_dir(args)
    if args.action == "verify":
        return verify(manifest, say)
    if args.action == "report":
        selection = select(manifest, results_dir, resamples=args.resamples, reference_name=args.reference)
        say(format_selection(selection, manifest.reference(args.reference)))
        write_selection(selection, results_dir / "selection.json")
        if args.seeds:
            view = seed_view(manifest, results_dir)
            say(format_seed_view(view))
            write_seed_view(view, results_dir / SEED_VIEW_FILE)
        return 0
    if args.backend is None:
        raise ValueError("queue run needs --backend docker|hf|modal")
    backend = build_backend(
        args, argv, runner=runner, keyed_runner=keyed_runner, host=host, environ=environ, say=say,
        build_settings=build_settings, secrets=secrets,
    )  # fmt: skip
    queue = Queue(manifest, backend, results_dir, say=say, dry_run=args.dry_run, max_usd=args.max_usd, only=args.only)
    return queue.run()
