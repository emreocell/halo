"""Which environment variables untrusted code may see: the credential-name test, the explicit allow-list children of
model-written code are built from, and the check that no credential variable or file is readable from the scoring
process tree.

Names only: nothing here reads, prints or returns a credential's value.
"""

import json
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping, MutableMapping
from pathlib import Path

# `_`-separated words that make a variable name a credential (`HF_TOKEN`, `OPENAI_API_KEY`, `AWS_SECRET_ACCESS_KEY`).
CREDENTIAL_WORDS = frozenset(
    {"APIKEY", "CREDENTIAL", "CREDENTIALS", "KEY", "KEYS", "PASSWD", "PASSWORD", "PAT", "SECRET", "SECRETS", "TOKEN"}
)
CREDENTIAL_PREFIXES = ("AWS_", "MODAL_")
# Names that hold a credential word but whose values are public: a flag, the release-signing key fingerprint the
# official Python images set, and the AWS OFI NCCL plugin version the public Halo image sets.
PUBLIC_CREDENTIAL_NAMES = frozenset({"AWS_OFI_NCCL_VERSION", "GPG_KEY", "HF_HUB_DISABLE_IMPLICIT_TOKEN"})
# Prefixes no child of model-written code starts with, credential or not: the services that hand out credentials.
UNTRUSTED_REFUSED_PREFIXES = ("AWS_", "HF_", "HUGGING_FACE_", "HUGGINGFACE_", "MODAL_")
PROC_ROOT = Path("/proc")
# Credential files under a home directory: the Hub token `huggingface-cli login` writes, git's and netrc's stores, and
# the AWS and Modal configurations.
HOME_CREDENTIAL_FILES = (
    ".cache/huggingface/token",
    ".git-credentials",
    ".netrc",
    ".aws/credentials",
    ".modal.toml",
)
# Run as the sandbox user: prints which of its argument paths that user may read.
READ_PROBE = "import json, os, sys; print(json.dumps([p for p in sys.argv[1:] if os.access(p, os.R_OK)]))"
READ_PROBE_SECONDS = 60


def is_credential(name: str) -> bool:
    upper = name.upper()
    if upper in PUBLIC_CREDENTIAL_NAMES:
        return False
    return upper.startswith(CREDENTIAL_PREFIXES) or not CREDENTIAL_WORDS.isdisjoint(upper.split("_"))


def without_credentials(environ: Mapping[str, str]) -> dict[str, str]:
    return {name: value for name, value in environ.items() if not is_credential(name)}


def drop_credentials(environ: MutableMapping[str, str] = os.environ) -> tuple[str, ...]:
    """Remove every credential variable from `environ` in place; return the names removed."""
    names = tuple(name for name in environ if is_credential(name))
    for name in names:
        del environ[name]
    return names


def reject_credentials(environment: Mapping[str, str]) -> None:
    """Refuse an environment meant for model-written code that names a credential or a credential service."""
    refused = sorted(
        name for name in environment if is_credential(name) or name.upper().startswith(UNTRUSTED_REFUSED_PREFIXES)
    )
    if refused:
        raise ValueError(f"the environment of an untrusted child may not carry {', '.join(refused)}")


def build_untrusted_environment(
    fixed: Mapping[str, str], inherited: Iterable[str] = (), parent: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The whole environment of a child that runs model-written code: the `inherited` names the parent has set, then
    `fixed`; nothing else reaches the child. Raises ValueError when either names a credential (`reject_credentials`)."""
    parent = os.environ if parent is None else parent
    environment = {name: parent[name] for name in inherited if name in parent}
    environment.update(fixed)
    reject_credentials(environment)
    return environment


def find_reachable_credentials(proc_root: Path = PROC_ROOT) -> list[tuple[str, str]]:
    """(pid, variable name) of every credential variable this process can read from another process's environment.

    `/proc/<pid>/environ` keeps the environment a process started with, so popping a variable from `os.environ`
    does not hide it; a non-dumpable process's block is unreadable without CAP_SYS_PTRACE and is skipped here.
    """
    found = []
    for entry in sorted(proc_root.iterdir(), key=lambda path: path.name):
        if not entry.name.isdigit():
            continue
        try:
            block = (entry / "environ").read_bytes()
        except OSError:  # the process is gone, or its environment is closed to this process and its children
            continue
        for item in block.split(b"\0"):
            name = item.partition(b"=")[0].decode("utf-8", "replace")
            if name and is_credential(name):
                found.append((entry.name, name))
    return found


def credential_files(home: Path | None = None) -> list[Path]:
    """The credential files a scored child must not read: `HOME_CREDENTIAL_FILES` under `home` (default: this user's)
    and the Hub token under HF_HOME when that is set."""
    home = Path.home() if home is None else home
    files = [home / name for name in HOME_CREDENTIAL_FILES]
    if hf_home := os.environ.get("HF_HOME"):
        files.append(Path(hf_home) / "token")
    return files


def find_readable_files(paths: Iterable[Path], uid: int | None = None) -> list[str]:
    """The `paths` the user `uid` may read (this process's user when None), asked of the kernel by a probe that runs
    as that user; names only."""
    names = [str(path) for path in paths]
    if uid is None:
        return [name for name in names if os.access(name, os.R_OK)]
    probe = subprocess.run(
        [sys.executable, "-I", "-S", "-c", READ_PROBE, *names],
        cwd="/",
        env={},
        user=uid,
        group=uid,
        extra_groups=[],
        capture_output=True,
        text=True,
        timeout=READ_PROBE_SECONDS,
        check=True,
    )
    return json.loads(probe.stdout)


def verify_credentials_unreachable(
    proc_root: Path = PROC_ROOT, *, uid: int | None = None, files: Iterable[Path] | None = None
) -> None:
    """Raise unless no process environment readable from here holds a credential variable and the user `uid` that
    scored children run as (this process's user when None) can read none of `files` (default `credential_files`);
    run it in the process whose children score model-written code, before the first one starts."""
    if not proc_root.is_dir():
        raise RuntimeError(f"{proc_root} is missing, so nothing shows that scored code cannot read a credential")
    found = [f"{name} in /proc/{pid}/environ" for pid, name in find_reachable_credentials(proc_root)]
    found += find_readable_files(credential_files() if files is None else files, uid)
    if found:
        raise RuntimeError(
            f"scored code could read {', '.join(found)}. Start the scoring process tree without credentials, keep "
            "the process that holds them non-dumpable (PR_SET_DUMPABLE 0) in a container without CAP_SYS_PTRACE "
            "and keep credential files out of the sandbox user's reach."
        )
