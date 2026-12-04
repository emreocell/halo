"""Host checks (Docker, scratch disk, RAM, GPUs) that fail before any container starts."""

import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

GIB = 1024**3
MIB = 1024**2
IDLE_FRACTION = 0.9
# The Hopper image carries no SM100 kernels.
BLACKWELL_CAPABILITY = 10.0
GPU_QUERY = "index,name,memory.free,memory.total,compute_cap"
COMMAND_TIMEOUT_SECONDS = 60


class PreflightError(RuntimeError):
    """The host cannot run the requested stages; the message lists every failed check and its remedy."""


@dataclass(frozen=True)
class Needs:
    disk_gib: int
    ram_gib: int
    gpu_free_gib: int


# Train: weights, caches and checkpoints on disk (the HF worker's floor); an 80 GB class GPU. Eval: the HF floor.
TRAIN_NEEDS = Needs(disk_gib=50, ram_gib=64, gpu_free_gib=60)
EVAL_NEEDS = Needs(disk_gib=25, ram_gib=32, gpu_free_gib=40)


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    free_gib: float
    total_gib: float
    capability: float


def run_text(command: Sequence[str]) -> str:
    try:
        return subprocess.run(
            list(command), check=True, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_SECONDS
        ).stdout
    except FileNotFoundError:
        raise PreflightError(f"`{command[0]}` is not installed or not on PATH") from None
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or "").strip().splitlines()
        raise PreflightError(f"`{' '.join(command)}` failed: {detail[-1] if detail else error.returncode}") from None
    except subprocess.TimeoutExpired:
        raise PreflightError(f"`{' '.join(command)}` did not answer within {COMMAND_TIMEOUT_SECONDS}s") from None


def read_meminfo() -> str:
    try:
        return Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        raise PreflightError("/proc/meminfo is unreadable: the run-anywhere path needs a Linux host") from None


@dataclass(frozen=True)
class Host:
    """The probes a preflight reads; tests replace them."""

    run_text: Callable[[Sequence[str]], str] = run_text
    disk_free_bytes: Callable[[Path], int] = lambda path: shutil.disk_usage(path).free
    meminfo: Callable[[], str] = read_meminfo


def list_gpus(host: Host) -> list[Gpu]:
    gpus = []
    for line in host.run_text(
        ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"]
    ).splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        try:
            index, name, free, total, capability = fields
            gpus.append(Gpu(int(index), name, int(free) * MIB / GIB, int(total) * MIB / GIB, float(capability)))
        except ValueError:
            raise PreflightError(f"cannot parse the nvidia-smi line {line!r}") from None
    if not gpus:
        raise PreflightError("nvidia-smi lists no GPU")
    return gpus


def available_ram_gib(host: Host) -> float:
    match = re.search(r"^MemAvailable:\s+(\d+) kB", host.meminfo(), re.MULTILINE)
    if match is None:
        raise PreflightError("/proc/meminfo has no MemAvailable line")
    return int(match[1]) * 1024 / GIB


def choose_gpus(gpus: list[Gpu], requested: str) -> list[int]:
    """`auto` picks the idlest GPU; otherwise a comma-separated list of distinct indices that exist."""
    if requested == "auto":
        return [max(gpus, key=lambda gpu: gpu.free_gib).index]
    try:
        indices = [int(part) for part in requested.split(",")]
    except ValueError:
        raise PreflightError(f"--gpus must be `auto` or comma-separated GPU indices, not {requested!r}") from None
    known = {gpu.index for gpu in gpus}
    if len(set(indices)) != len(indices) or not set(indices) <= known:
        raise PreflightError(f"--gpus {requested} must be distinct indices of {sorted(known)}")
    return indices


def check_gpu(gpu: Gpu, needed_gib: int, *, blackwell_ok: bool) -> list[str]:
    failures = []
    if gpu.free_gib < max(needed_gib, IDLE_FRACTION * gpu.total_gib):
        failures.append(
            f"GPU {gpu.index} ({gpu.name}) has {gpu.free_gib:.1f} of {gpu.total_gib:.1f} GiB free; it needs "
            f"{needed_gib} GiB and an idle card (a process may hold it: see `nvidia-smi`)"
        )
    if gpu.capability >= BLACKWELL_CAPABILITY and not blackwell_ok:
        failures.append(
            f"GPU {gpu.index} ({gpu.name}) is Blackwell; the pinned Hopper image has no kernels for it. "
            "Pass a Blackwell Halo image with --image"
        )
    return failures


def run_preflight(
    host: Host,
    *,
    scratch: Path,
    train: bool,
    evaluate: bool,
    gpus: str,
    blackwell_ok: bool,
    containers: Sequence[str],
) -> list[int]:
    """Check Docker, the scratch volume, RAM and the GPUs for the stages requested; return the GPU indices to use.

    Raises PreflightError naming every failed check, never launching on a full disk, a short host or a busy GPU.
    """
    failures = []
    try:
        host.run_text(["docker", "version", "--format", "{{.Server.Version}}"])
        for name in containers:
            if host.run_text(["docker", "ps", "-a", "--filter", f"name=^{name}$", "--format", "{{.Names}}"]).strip():
                failures.append(f"a container named {name} exists; remove it with `docker rm -f {name}`")
    except PreflightError as error:
        failures.append(f"Docker is unusable: {error}")
    needs = [TRAIN_NEEDS] * train + [EVAL_NEEDS] * evaluate
    disk_gib = max(need.disk_gib for need in needs)
    free = host.disk_free_bytes(scratch) / GIB
    if free < disk_gib:
        failures.append(f"scratch {scratch} has {free:.1f} GiB free, the stages need {disk_gib} GiB")
    ram_gib = max(need.ram_gib for need in needs)
    ram = available_ram_gib(host)
    if ram < ram_gib:
        failures.append(f"{ram:.1f} GiB of RAM is available, the stages need {ram_gib} GiB")
    inventory = list_gpus(host)
    chosen = choose_gpus(inventory, gpus)
    by_index = {gpu.index: gpu for gpu in inventory}
    for position, index in enumerate(chosen):
        needed = TRAIN_NEEDS.gpu_free_gib if train and position == 0 else EVAL_NEEDS.gpu_free_gib
        failures += check_gpu(by_index[index], needed, blackwell_ok=blackwell_ok)
    if failures:
        raise PreflightError("preflight failed:\n- " + "\n- ".join(failures))
    return chosen
