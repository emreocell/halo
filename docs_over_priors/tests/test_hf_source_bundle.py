"""The source bundle shipped to HF Jobs holds every file the package reads at run time, and nothing else."""

import subprocess
import sys
from importlib import import_module
from pathlib import Path
from zipfile import ZipFile

import pytest

pytest.importorskip("huggingface_hub")
workspace = import_module("docs_over_priors.hf_jobs.workspace")

PACKAGE = "docs_over_priors"


def bundled_names(tmp_path: Path) -> set[str]:
    archive = tmp_path / "source.zip"
    workspace.bundle_source(archive)
    with ZipFile(archive) as bundle:
        return set(bundle.namelist())


def test_the_bundle_ships_the_general_task_catalog_and_the_training_configs(tmp_path: Path):
    names = bundled_names(tmp_path)
    catalog = sorted(path.name for path in (workspace.PACKAGE_ROOT / "general_tasks").glob("*.json"))
    configs = sorted(path.name for path in (workspace.PACKAGE_ROOT / "configs").glob("*.yaml"))
    assert catalog and configs
    assert {f"{PACKAGE}/general_tasks/{name}" for name in catalog} <= names
    assert {f"{PACKAGE}/configs/{name}" for name in configs} <= names


def test_every_non_python_file_the_package_holds_is_shipped_or_deliberately_withheld(tmp_path: Path):
    names = bundled_names(tmp_path)
    data = [
        path.relative_to(workspace.PACKAGE_ROOT)
        for path in workspace.PACKAGE_ROOT.rglob("*")
        if path.is_file()
        and path.suffix not in {".py", ".pyc"}
        and "__pycache__" not in path.parts
        and not any(part.startswith(".") for part in path.relative_to(workspace.PACKAGE_ROOT).parts)
        and path.relative_to(workspace.PACKAGE_ROOT).parts[0] not in workspace.EXCLUDED_DIRECTORIES
    ]
    unshipped = [relative.as_posix() for relative in data if f"{PACKAGE}/{relative.as_posix()}" not in names]
    # A data file added outside the allow-list fails here: ship it through DATA_SUFFIXES or move it out of the package.
    assert unshipped == []


def test_the_task_catalog_loads_from_the_extracted_bundle(tmp_path: Path):
    archive = tmp_path / "source.zip"
    workspace.bundle_source(archive)
    root = tmp_path / "source"
    with ZipFile(archive) as bundle:
        bundle.extractall(root)
    code = (
        "from docs_over_priors.general_tasks import catalog; print(catalog.DATA_DIR); print(len(catalog.load_tasks()))"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    location, count = done.stdout.split("\n")[:2]
    assert Path(location).is_relative_to(root.resolve())
    assert int(count) > 0


def build_fake_package(root: Path) -> None:
    files = {
        "__init__.py": "",
        "eval/run.py": "",
        "configs/recipe.yaml": "a: 1",
        "configs/notes.txt": "not shipped",
        "configs/secrets.yaml.bak": "not shipped",
        "general_tasks/__init__.py": "",
        "general_tasks/arithmetic.json": "[]",
        "general_tasks/.hidden.json": "[]",
        "general_tasks/readme.md": "not shipped",
        "tests/test_x.py": "",
        "tests/golden/expected.json": "{}",
        "modal/wrapper.py": "",
        "results/run.json": "{}",
        "settings.json": "{}",
        ".env": "TOKEN=1",
        ".git/config": "",
        "cache/__pycache__/module.pyc": "",
        "__pycache__/module.cpython-312.pyc": "",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_the_bundle_holds_only_modules_and_allow_listed_data(tmp_path: Path, monkeypatch):
    package = tmp_path / "package"
    build_fake_package(package)
    monkeypatch.setattr(workspace, "PACKAGE_ROOT", package)
    assert bundled_names(tmp_path) == {
        f"{PACKAGE}/__init__.py",
        f"{PACKAGE}/eval/run.py",
        f"{PACKAGE}/configs/recipe.yaml",
        f"{PACKAGE}/general_tasks/__init__.py",
        f"{PACKAGE}/general_tasks/arithmetic.json",
    }


def test_the_real_bundle_never_reaches_outside_the_package_or_into_tests(tmp_path: Path):
    for name in bundled_names(tmp_path):
        parts = name.split("/")
        assert parts[0] == PACKAGE and len(parts) > 1
        assert ".." not in parts and not any(part.startswith(".") for part in parts)
        assert parts[1] not in workspace.EXCLUDED_DIRECTORIES
        assert "golden" not in parts and "tests" not in parts
        assert Path(name).suffix in {".py", ".yaml", ".json"}


def test_a_data_directory_without_files_stops_the_bundle(tmp_path: Path, monkeypatch):
    package = tmp_path / "package"
    build_fake_package(package)
    (package / "general_tasks" / "arithmetic.json").unlink()
    monkeypatch.setattr(workspace, "PACKAGE_ROOT", package)
    with pytest.raises(FileNotFoundError, match="general_tasks"):
        workspace.bundle_source(tmp_path / "source.zip")
