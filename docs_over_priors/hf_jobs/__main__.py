"""Submit and follow a Docs-over-Priors stage on Hugging Face Jobs."""

import math
import os
import re
import sys
from functools import partial
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, HFValidationError

from docs_over_priors.hf_jobs.cli import Request, build_parser, build_request
from docs_over_priors.hf_jobs.hub_retry import HubUnreachableError, retry_transient
from docs_over_priors.hf_jobs.stages import HALO_IMAGE, TERMINAL_STAGES, VLLM_IMAGE, build_artifact_uri
from docs_over_priors.hf_jobs.workspace import download_artifact, open_private_dataset, upload_request


def estimated_cost(seconds: float, price_per_minute: float) -> float:
    return math.ceil(seconds / 60) * price_per_minute


def write_progress(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


def poll(api: HfApi, job_id: str, namespace: str, stage: str):
    previous_stage = None
    while True:
        job = retry_transient(
            partial(api.inspect_job, job_id=job_id, namespace=namespace),
            action="checking job status",
            stage=stage,
            job_id=job_id,
        )
        job_stage = str(job.status.stage) if job.status is not None else "PENDING"
        if job_stage != previous_stage:
            write_progress(f"{job_id} {job_stage}")
            previous_stage = job_stage
        if job_stage in TERMINAL_STAGES:
            return job
        sleep(10)


def follow(api: HfApi, request: Request, job_id: str, price: float, *, cancel_on_exit: bool) -> int:
    started = monotonic()
    try:
        job = poll(api, job_id, request.namespace, request.stage)
    except KeyboardInterrupt:
        if cancel_on_exit:
            api.cancel_job(job_id=job_id, namespace=request.namespace)
            sys.stderr.write(f"Cancellation requested for {job_id}\n")
        return 1
    wall = monotonic() - started
    if job.created_at is not None and job.finished_at is not None:
        wall = (job.finished_at - job.created_at).total_seconds()
    write_progress(
        f"Job wall time {wall:.1f}s, elapsed-time compute upper estimate ${estimated_cost(wall, price):.4f}"
    )
    if job.durations is not None and job.durations.running_secs is not None:
        running = job.durations.running_secs
        write_progress(
            f"HF running duration {running}s, running-time compute estimate ${estimated_cost(running, price):.4f}"
        )
    terminal_stage = str(job.status.stage)
    completed = terminal_stage == "COMPLETED"
    if not completed:
        sys.stderr.write(f"Job {job_id} ended with status {terminal_stage}. Inspect its logs in HF Jobs.\n")
        if request.stage != "eval":
            return 1
    retry = partial(retry_transient, stage=request.stage, job_id=job_id)
    info = retry(partial(api.repo_info, request.repo_id, repo_type="dataset"), action="checking the workspace dataset")
    if not info.private:
        raise ValueError("The workspace dataset must be private")
    output = f"{request.prefix}/outputs"
    for remote, local in request.downloads.items():
        path = f"{output}/{remote}"
        if completed or retry(
            partial(api.file_exists, request.repo_id, path, revision=info.sha, repo_type="dataset"),
            action="checking for a partial artifact",
        ):
            retry(
                partial(download_artifact, api, request.repo_id, path, local, info.sha), action="downloading artifacts"
            )
            write_progress(str(local.resolve()))
    if request.stage in ("train", "merge"):
        leaf = "adapter" if request.stage == "train" else "model"
        write_progress(build_artifact_uri(request.repo_id, f"{output}/{leaf}"))
    return 0 if completed else 1


def submit(api: HfApi, request: Request) -> int:
    catalog = {flavor.name: flavor for flavor in api.list_jobs_hardware()}
    hardware = catalog.get(request.flavor)
    if hardware is None or hardware.unit_label != "minute":
        raise ValueError(f"Could not price flavor {request.flavor} from the live per-minute catalog")
    price = hardware.unit_cost_usd
    cap = estimated_cost(request.timeout, price)
    write_progress(f"{request.flavor} at ${60 * price:.2f}/hour, maximum estimated compute ${cap:.4f}")
    if request.max_cost is not None and cap > request.max_cost:
        raise ValueError("The estimated job charge exceeds --max-cost")
    open_private_dataset(api, request.repo_id)
    required_artifact = None
    if request.stage == "merge":
        required_artifact = f"{request.options['adapter']}/adapter_config.json"
    elif request.options.get("workspace_model") or (
        request.stage == "sample" and request.options["model"] is not None
    ):
        required_artifact = f"{request.options['model']}/config.json"
    elif request.stage == "eval" and request.options["adapter"]:
        required_artifact = f"{request.options['adapter']}/adapter_config.json"
    if required_artifact and not api.file_exists(request.repo_id, required_artifact, repo_type="dataset"):
        raise ValueError(f"Missing workspace artifact: {required_artifact}")
    revision = upload_request(
        api, request.repo_id, request.prefix, {"stage": request.stage, "options": request.options}, request.input_path
    )
    container_script = Path(__file__).with_name("bootstrap.py").read_text(encoding="utf-8")
    image = VLLM_IMAGE if request.stage == "sample" else HALO_IMAGE
    write_progress(f"Workspace {build_artifact_uri(request.repo_id, request.prefix)}")
    if request.stage == "train":
        write_progress(f"Overrides {' '.join(request.options['overrides']) or 'none'}")
    job = api.run_job(
        image=image,
        command=["python3", "-c", container_script, request.repo_id, request.prefix, revision],
        secrets={"HF_TOKEN": api.token},
        flavor=request.flavor,
        timeout=request.timeout,
        attempts=1,
        labels={"dop-stage": request.stage},
        namespace=request.namespace,
        name=request.prefix.removeprefix("runs/"),
    )
    write_progress(f"HF job {job.id} {job.url}")
    return follow(api, request, job.id, price, cancel_on_exit=True)


def reconnect(api: HfApi, args, account: str) -> int:
    job = retry_transient(
        partial(api.inspect_job, job_id=args.job_id, namespace=args.namespace or account),
        action="looking up the job",
        stage=args.stage,
        job_id=args.job_id,
    )
    labels = job.labels or {}
    name = labels.get("name", "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}-[0-9a-f]{12}", name):
        raise ValueError("The job has no Docs-over-Priors workspace label")
    if labels.get("dop-stage", args.stage) != args.stage:
        raise ValueError("Reconnect using the command for the submitted stage")
    args.output_name, run_id = name.rsplit("-", 1)
    request = build_request(args, account, run_id)
    hardware = next((flavor for flavor in api.list_jobs_hardware() if flavor.name == job.flavor), None)
    if hardware is None:
        raise ValueError(f"Current Jobs catalog has no price for {job.flavor}")
    return follow(api, request, job.id, hardware.unit_cost_usd, cancel_on_exit=False)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.output_name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", args.output_name):
        parser.error("--output-name needs 1-96 letters, digits, dots, underscores or hyphens")
    token = os.environ.get("HF_TOKEN")
    if not token:
        parser.error("HF_TOKEN must be injected by the credential launcher")
    api = HfApi(token=token)
    try:
        account = api.whoami()["name"]
        if args.job_id:
            return reconnect(api, args, account)
        return submit(api, build_request(args, account, uuid4().hex[:12]))
    except HfHubHTTPError as error:
        status = error.response.status_code if error.response is not None else "unknown"
        sys.stderr.write(f"Hugging Face request failed (HTTP {status}). Check the workspace and Jobs permissions.\n")
    except (ValueError, HFValidationError, HubUnreachableError) as error:
        sys.stderr.write(f"{error}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
