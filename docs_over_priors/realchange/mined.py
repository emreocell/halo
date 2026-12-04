"""Mined API changes (CPython NEWS.d and What's New, NumPy release notes): scope, verify-kit runtimes, plain entry text.

A mined row names a changed function, the release that changed it and the changelog entry. In scope are the
standard-library changes of Python 3.7 to 3.11 (3.12 and later belong to the evaluation slice) and every NumPy change
whose release has a verify-kit runtime pair: the last runtime before the release and the first one that has it.
"""

import hashlib
import re
from dataclasses import asdict, dataclass

CPYTHON = "python-stdlib"
NUMPY = "numpy"
# The release of a change -> (OLD, NEW) verify-kit runtimes. A NumPy pair shares one interpreter wherever both releases
# publish a wheel for it; 1.22 -> 1.23 is the one pair that crosses Python versions (1.22.4 has no cp311 wheel).
CPYTHON_RUNTIMES = {
    "3.7": ("py36", "py37"),
    "3.8": ("py37", "py38"),
    "3.9": ("py38", "py39"),
    "3.10": ("py39", "py310"),
    "3.11": ("py310", "py311"),
}
NUMPY_RUNTIMES = {
    "1.17": ("numpy-1.16.6", "numpy-1.17.5"),
    "1.18": ("numpy-1.17.5", "numpy-1.18.5"),
    "1.19": ("numpy-1.18.5", "numpy-1.19.5"),
    "1.20": ("numpy-1.19.5", "numpy-1.20.3"),
    "1.21": ("numpy-1.20.3", "numpy-1.21.6-py37"),
    "1.22": ("numpy-1.21.6", "numpy-1.22.4"),
    "1.23": ("numpy-1.22.4", "numpy-1.23.5"),
    "1.24": ("numpy-1.23.5", "numpy-1.24.4"),
    "1.25": ("numpy-1.24.4", "numpy-1.25.2"),
    "1.26": ("numpy-1.25.2", "numpy-1.26.4"),
    "2.0": ("numpy-1.26.4", "numpy-2.0.2"),
    "2.1": ("numpy-2.0.2", "numpy-2.1.3"),
    "2.2": ("numpy-2.1.3", "numpy-2.2.6"),
}
# The newest runtime of each library: a kept item's reference is also run there, and the result is recorded, not gated.
LATEST_RUNTIMES = {CPYTHON: "py312", NUMPY: "numpy-2.2.6"}
# Modules no deterministic function over plain data can reach (network, processes, threads, terminals, GUIs, the
# platform, profiling); their changes are not sent to the drafter. A dotted entry covers that module and its children.
UNREACHABLE_MODULES = frozenset(
    {
        "asyncio", "atexit", "bdb", "cProfile", "cgi", "cgitb", "code", "compileall", "concurrent", "crypt", "ctypes",
        "curses", "dbm", "distutils", "ensurepip", "faulthandler", "fcntl", "fileinput", "ftplib", "gc", "glob",
        "http", "idlelib", "imaplib", "imp", "importlib", "lib2to3", "locale", "logging", "mailbox", "mmap", "msilib",
        "multiprocessing", "netrc", "nntplib", "os", "pdb", "pkgutil", "platform", "poplib", "posix", "profile",
        "pstats", "pty", "py_compile", "pydoc", "readline", "resource", "rlcompleter", "runpy", "sched", "select",
        "shutil", "signal", "site", "smtpd", "smtplib", "socket", "socketserver", "ssl", "subprocess", "sysconfig",
        "tempfile", "termios", "threading", "time", "timeit", "tkinter", "trace", "tracemalloc", "turtle",
        "unittest", "urllib.request", "venv", "webbrowser", "winreg", "wsgiref", "xmlrpc", "zipapp", "zipimport",
        "numpy.ctypeslib", "numpy.distutils", "numpy.f2py", "numpy.testing",
    }
)  # fmt: skip
# Children of an unreachable module that are pure functions over strings.
REACHABLE_CHILDREN = frozenset({"os.path"})
SCOPE_LIBRARY = "library_out_of_scope"
SCOPE_VERSION = "version_out_of_scope"
SCOPE_RUNTIME = "no_runtime_pair"
SCOPE_MODULE = "module_unreachable"
SCOPE_DUPLICATE = "duplicate_entry"
ROLE = re.compile(r":[\w:.+-]+:`(~?)([^`<]*?)(?:\s*<([^>`]+)>)?`")
LITERAL = re.compile(r"``(.+?)``")


@dataclass(frozen=True)
class MinedChange:
    """One mined row; `id` is stable across runs (a digest of library, function, release and entry text)."""

    id: str
    library: str
    module: str
    function: str
    change_type: str
    version_new: str
    version_old: str
    text: str
    source_file: str
    commit: str
    url: str
    issue_or_pr: int | None

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "MinedChange":
        return cls(**data)

    @property
    def plain_text(self) -> str:
        return plain_rst(self.text)

    @property
    def leaf(self) -> str:
        """The last name of the changed function, the identifier a task that uses it must spell."""
        return self.function.rsplit(".", 1)[-1]

    @property
    def release(self) -> str:
        """The `major.minor` release that introduced the change."""
        return ".".join(self.version_new.split(".")[:2])


def change_id(row: dict) -> str:
    digest = hashlib.sha256(f"{row['library']}|{row['function']}|{row['version_new']}|{row['text']}".encode())
    short = "py" if row["library"] == CPYTHON else "np"
    return f"rm-{short}{row['version_new'].replace('.', '')}-{row['function'].replace('.', '_').lower()}-{digest.hexdigest()[:8]}"


def mined_change(row: dict) -> MinedChange:
    return MinedChange(
        change_id(row),
        row["library"],
        row["module"],
        row["function"],
        row["change_type"],
        row["version_new"],
        row["version_old"],
        row["text"],
        row["source_file"],
        row["commit"],
        row["url"],
        row.get("issue_or_pr"),
    )


def plain_rst(text: str) -> str:
    """The entry as a reader sees it: `:func:`~a.b`` -> `b`, `:class:`x <a.X>`` -> `x`, ``code`` -> `code`."""

    def role(match: re.Match) -> str:
        tilde, shown, target = match.groups()
        shown = shown.strip()
        if target is not None:
            return f"`{shown or target}`"
        return f"`{shown.rsplit('.', 1)[-1] if tilde else shown}`"

    return LITERAL.sub(r"`\1`", ROLE.sub(role, text))


def runtime_pair(change: MinedChange) -> tuple[str, str] | None:
    table = CPYTHON_RUNTIMES if change.library == CPYTHON else NUMPY_RUNTIMES if change.library == NUMPY else {}
    return table.get(change.release)


def _unreachable(module: str) -> bool:
    if module in REACHABLE_CHILDREN or any(module.startswith(f"{child}.") for child in REACHABLE_CHILDREN):
        return False
    parts = module.split(".")
    return any(".".join(parts[:end]) in UNREACHABLE_MODULES for end in range(1, len(parts) + 1))


def scope_reason(change: MinedChange) -> str | None:
    """Why a change is out of scope, or None when it goes to the drafter."""
    if change.library not in (CPYTHON, NUMPY):
        return SCOPE_LIBRARY
    if change.library == CPYTHON and change.release not in CPYTHON_RUNTIMES:
        return SCOPE_VERSION
    if runtime_pair(change) is None:
        return SCOPE_RUNTIME
    if _unreachable(change.module) or _unreachable(change.function.rsplit(".", 1)[0]):
        return SCOPE_MODULE
    return None


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) if part.isdigit() else 0 for part in version.split("."))


def select_scope(rows: list[dict]) -> tuple[list[MinedChange], dict[str, str]]:
    """The in-scope changes, one per (library, function, entry text) at its earliest release, and why the rest left.

    The same NEWS entry recurs in the changelog of every branch it was backported to; the earliest release is where the
    behaviour first differs from its predecessor.
    """
    changes = sorted((mined_change(row) for row in rows), key=lambda c: (_version_key(c.version_new), c.id))
    kept: dict[tuple[str, str, str], MinedChange] = {}
    dropped: dict[str, str] = {}
    for change in changes:
        reason = scope_reason(change)
        key = (change.library, change.function, change.text)
        if reason is None and key in kept:
            reason = SCOPE_DUPLICATE
        if reason is None:
            kept[key] = change
        else:
            dropped[change.id] = reason
    return list(kept.values()), dropped
