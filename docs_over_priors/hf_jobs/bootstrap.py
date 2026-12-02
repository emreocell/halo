"""Load the submitted source bundle in the job container."""

import ctypes
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from huggingface_hub import HfApi, hf_hub_download

PR_SET_DUMPABLE = 4


def main() -> None:
    repo_id, prefix, revision = sys.argv[1:]
    api = HfApi()
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise RuntimeError("The job workspace must be a private dataset")
    # A sandboxed candidate must not be able to inspect the transfer process.
    if ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise RuntimeError("Could not protect the job transfer process")
    with TemporaryDirectory(prefix="dop-hf-") as directory:
        root = Path(directory)
        bundle = hf_hub_download(repo_id, f"{prefix}/source.zip", repo_type="dataset", revision=revision)
        with ZipFile(bundle) as archive:
            archive.extractall(root / "source")
        try:
            subprocess.run(
                [sys.executable, "-m", "docs_over_priors.hf_jobs.worker", repo_id, prefix, revision, str(root)],
                cwd=root / "source",
                check=True,
            )
        except subprocess.CalledProcessError as error:
            sys.stderr.write(f"Job worker exited with status {error.returncode}\n")
            raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
