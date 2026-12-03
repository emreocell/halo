"""Paths, manifests and completion markers for experiment workspaces."""

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from docs_over_priors.build.splits import STDLIB
from docs_over_priors.catalog.in_place import MODULE
from docs_over_priors.modal.experiment_errors import ExperimentError

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_NAME_LENGTH = 40
NAME_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MAX_EXTRA_SFT_BYTES = 200 * 1024 * 1024
FORBIDDEN_DIRECTORY = "_keys"
MANIFEST_DEFAULTS = {
    "train_presentation": MODULE,
    "eval_presentation": MODULE,
    "train_pools": STDLIB,
    "eval_pools": STDLIB,
    "external_natural": False,
    "cua_samples": 1,
    "train_overrides": [],
}


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def contains_forbidden_directory(path: Path) -> bool:
    return FORBIDDEN_DIRECTORY in path.resolve().parts


def validate_name(name: str) -> str:
    if len(name) > MAX_NAME_LENGTH or not NAME_PATTERN.fullmatch(name):
        raise ExperimentError(
            f"--name must be lowercase letters, digits and single dashes, at most {MAX_NAME_LENGTH} characters"
        )
    return name


def validate_results_dir(root: Path, name: str) -> Path:
    directory = (root / name).resolve()
    if directory.is_relative_to(REPO_ROOT):
        raise ExperimentError("the results folder must lie outside the repository")
    if contains_forbidden_directory(directory):
        raise ExperimentError(f"the results folder must not lie inside a {FORBIDDEN_DIRECTORY} folder")
    return directory


def validate_extra_sft(paths: Sequence[Path]) -> tuple[Path, ...]:
    resolved = []
    for path in paths:
        path = path.resolve()
        if contains_forbidden_directory(path):
            raise ExperimentError(f"--extra-sft {path.name}: files inside a {FORBIDDEN_DIRECTORY} folder are refused")
        if path.suffix != ".jsonl" or not path.is_file():
            raise ExperimentError(f"--extra-sft {path.name}: must be an existing .jsonl file")
        if path.stat().st_size > MAX_EXTRA_SFT_BYTES:
            raise ExperimentError(f"--extra-sft {path.name}: larger than {MAX_EXTRA_SFT_BYTES >> 20} MiB")
        resolved.append(path)
    return tuple(resolved)


class Workspace:
    """The results folder: logs, markers and the manifest that keeps a re-run consistent."""

    def __init__(self, directory: Path):
        self.directory = directory

    def path(self, *parts: str) -> Path:
        return self.directory.joinpath(*parts)

    def log_path(self, name: str) -> Path:
        return self.path("logs", f"{name}.log")

    def _marker(self, step: str) -> Path:
        return self.path("markers", f"{step}.json")

    def bind(self, manifest: dict) -> None:
        """Create the folder with its manifest, or refuse when an existing manifest differs."""
        file = self.path("experiment.json")
        if file.is_file():
            saved = json.loads(file.read_text(encoding="utf-8"))["manifest"]
            changed = sorted(
                key
                for key in {*manifest, *saved}
                if saved.get(key, MANIFEST_DEFAULTS.get(key)) != manifest.get(key, MANIFEST_DEFAULTS.get(key))
            )
            if changed:
                raise ExperimentError(
                    f"{self.directory.name} was started with different {', '.join(changed)}; "
                    "use a new --name or repeat the original arguments"
                )
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = {"created": datetime.now(UTC).isoformat(), "manifest": manifest}
        file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def is_done(self, step: str, token: str = "") -> bool:
        marker = self._marker(step)
        return marker.is_file() and json.loads(marker.read_text(encoding="utf-8")).get("token", "") == token

    def clear_marker(self, step: str) -> None:
        self._marker(step).unlink(missing_ok=True)

    def mark_done(self, step: str, seconds: float, token: str = "") -> None:
        marker = self._marker(step)
        marker.parent.mkdir(parents=True, exist_ok=True)
        payload = {"finished": datetime.now(UTC).isoformat(), "seconds": round(seconds, 1), "token": token}
        marker.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    def timings(self) -> dict[str, float]:
        markers = sorted(self.path("markers").glob("*.json")) if self.path("markers").is_dir() else []
        return {file.stem: json.loads(file.read_text(encoding="utf-8"))["seconds"] for file in markers}
