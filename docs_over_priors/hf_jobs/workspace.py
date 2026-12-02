"""Private Hub workspace transfer and source packaging."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def open_private_dataset(api: HfApi, repo_id: str) -> None:
    try:
        info = api.repo_info(repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        info = api.repo_info(repo_id, repo_type="dataset")
    if not info.private:
        raise ValueError("Use a private Hugging Face dataset for the job workspace")


def bundle_source(archive: Path) -> None:
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        for path in sorted(PACKAGE_ROOT.rglob("*")):
            relative = path.relative_to(PACKAGE_ROOT)
            if (
                path.suffix not in {".py", ".yaml"}
                or relative.parts[0] in {"tests", "modal"}
                or any(part.startswith(".") for part in relative.parts)
                or path.is_symlink()
                or not path.is_file()
            ):
                continue
            bundle.write(path, f"docs_over_priors/{relative.as_posix()}")


def upload_request(api: HfApi, repo_id: str, prefix: str, request: dict, source: Path | None) -> str:
    with TemporaryDirectory(prefix="dop-source-") as directory:
        archive = Path(directory) / "source.zip"
        bundle_source(archive)
        operations = [
            CommitOperationAdd(path_in_repo=f"{prefix}/source.zip", path_or_fileobj=archive),
            CommitOperationAdd(
                path_in_repo=f"{prefix}/request.json", path_or_fileobj=json.dumps(request).encode("utf-8")
            ),
        ]
        if source is not None:
            operations.append(CommitOperationAdd(path_in_repo=f"{prefix}/input.jsonl", path_or_fileobj=source))
        commit = api.create_commit(
            repo_id, repo_type="dataset", operations=operations, commit_message=f"Upload inputs for {prefix}"
        )
    return commit.oid


def download_artifact(api: HfApi, repo_id: str, remote: str, destination: Path, revision: str) -> None:
    cached_at = hf_hub_download(repo_id, remote, repo_type="dataset", revision=revision, token=api.token)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        local = Path(directory) / destination.name
        shutil.copyfile(cached_at, local)
        os.link(local, destination)
