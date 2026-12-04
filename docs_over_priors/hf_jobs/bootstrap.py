"""Load the submitted source bundle in the job container and run the worker's phases: `prepare` and `publish` with
HF_TOKEN, `run` (where model-written code is scored) from an environment without any credential."""

import ctypes
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from huggingface_hub import HfApi, hf_hub_download

PR_SET_DUMPABLE = 4
WORKER_MODULE = "docs_over_priors.hf_jobs.worker"
STATUS_FILE = "run_status.json"
SOURCE_FOLDER = "source"


def bundled(source: Path, module: str):
    """`module` of the bundled package (this script runs before the bundle is unpacked, so it imports from it)."""
    sys.path.insert(0, str(source))
    try:
        return import_module(module)
    finally:
        sys.path.remove(str(source))


def credential_free_environment(source: Path) -> dict[str, str]:
    """This process's environment without a credential variable, by the test of the bundled package."""
    return bundled(source, "docs_over_priors.harness.environment").without_credentials(os.environ)


def seal_source(source: Path) -> None:
    """Make the unpacked bundle readable by everyone and writable by its owner only, whatever the umask: the sandbox
    users import their runner from it, and the token-holding publish phase imports it after they ran."""
    source.chmod(0o755)
    for path in source.rglob("*"):  # an unpacked zip holds no symlink
        path.chmod(0o755 if path.is_dir() else 0o644)


def stop_sandbox_users(source: Path) -> None:
    """Kill every process of the sandbox users, so none outlives the run phase into the one that holds the token;
    raises when one survives."""
    users = bundled(source, "docs_over_priors.harness.sandbox_users")
    users.kill_uid_processes(users.pool_uids())


def run_phase(arguments: list[str], source: Path, env: dict[str, str] | None = None) -> int:
    return subprocess.run(
        [sys.executable, "-m", WORKER_MODULE, *arguments], cwd=source, env=env, check=False
    ).returncode


def main() -> None:
    repo_id, prefix, revision = sys.argv[1:]
    api = HfApi()
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise RuntimeError("The job workspace must be a private dataset")
    # A sandboxed candidate must not be able to inspect the process that holds the token.
    if ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise RuntimeError("Could not protect the job transfer process")
    with TemporaryDirectory(prefix="dop-hf-") as directory:
        root = Path(directory)
        source = root / SOURCE_FOLDER
        bundle = hf_hub_download(repo_id, f"{prefix}/source.zip", repo_type="dataset", revision=revision)
        with ZipFile(bundle) as archive:
            archive.extractall(source)
        seal_source(source)
        returncode = run_phase(["prepare", repo_id, prefix, revision, str(root)], source)
        if not returncode:
            returncode = run_phase(["run", str(root)], source, credential_free_environment(source))
            stop_sandbox_users(source)
            # The run phase records its exit code only when it ran to the end; a crash leaves nothing to publish.
            if (root / STATUS_FILE).is_file():
                published = run_phase(["publish", repo_id, prefix, str(root)], source)
                returncode = returncode or published
        if returncode:
            sys.stderr.write(f"Job worker exited with status {returncode}\n")
            raise SystemExit(returncode)


if __name__ == "__main__":
    main()
