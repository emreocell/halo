"""Which environment variables untrusted code may see: the credential-name test, the explicit allow-list children of
model-written code are built from, and the check that no credential is readable anywhere in the scoring process tree.

Names only: nothing here reads, prints or returns a credential's value.
"""

import os
from collections.abc import Iterable, Mapping, MutableMapping
from pathlib import Path

# `_`-separated words that make a variable name a credential (`HF_TOKEN`, `OPENAI_API_KEY`, `AWS_SECRET_ACCESS_KEY`).
CREDENTIAL_WORDS = frozenset(
    {"APIKEY", "CREDENTIAL", "CREDENTIALS", "KEY", "KEYS", "PASSWD", "PASSWORD", "PAT", "SECRET", "SECRETS", "TOKEN"}
)
CREDENTIAL_PREFIXES = ("AWS_", "MODAL_")
# Switches whose names hold a credential word but whose values are flags.
CREDENTIAL_NAMED_SWITCHES = frozenset({"HF_HUB_DISABLE_IMPLICIT_TOKEN"})
# Prefixes no child of model-written code starts with, credential or not: the services that hand out credentials.
UNTRUSTED_REFUSED_PREFIXES = ("AWS_", "HF_", "HUGGING_FACE_", "HUGGINGFACE_", "MODAL_")
PROC_ROOT = Path("/proc")


def is_credential(name: str) -> bool:
    upper = name.upper()
    if upper in CREDENTIAL_NAMED_SWITCHES:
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


def verify_credentials_unreachable(proc_root: Path = PROC_ROOT) -> None:
    """Raise unless no process environment readable from here holds a credential variable; run it in the process
    whose children score model-written code, before the first one starts."""
    if not proc_root.is_dir():
        raise RuntimeError(f"{proc_root} is missing, so nothing shows that scored code cannot read a credential")
    found = find_reachable_credentials(proc_root)
    if found:
        listed = ", ".join(f"{name} in /proc/{pid}/environ" for pid, name in found)
        raise RuntimeError(
            f"scored code could read {listed}. Start the scoring process tree without credentials and keep the "
            "process that holds them non-dumpable (PR_SET_DUMPABLE 0) in a container without CAP_SYS_PTRACE."
        )
