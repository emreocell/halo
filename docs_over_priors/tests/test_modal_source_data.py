"""The Modal eval and scoring images copy the package data the evaluators read at run time."""

import runpy
import sys
from contextlib import nullcontext
from fnmatch import fnmatch
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
RUN_EVAL = PACKAGE / "modal" / "run_eval.py"
SCORE_BATCH = PACKAGE / "modal" / "score_batch.py"


def copied_directories(monkeypatch, script: Path) -> list[tuple[Path, str, list[str]]]:
    """Run a Modal script against a fake `modal` and return every (local, remote, ignore) its image copies."""
    copies = []
    image = SimpleNamespace(imports=nullcontext)

    def add_local_dir(local, remote_path, ignore=()):
        copies.append((Path(local), remote_path, list(ignore)))
        return image

    image.add_local_dir = add_local_dir
    image.entrypoint = image.env = image.pip_install = lambda *args, **kwargs: image
    modal = ModuleType("modal")
    modal.App = lambda name: SimpleNamespace(
        function=lambda **kwargs: lambda f: f, local_entrypoint=lambda: lambda f: f
    )
    modal.Image = SimpleNamespace(from_registry=lambda name: image, debian_slim=lambda **kwargs: image)
    modal.Volume = SimpleNamespace(from_name=lambda *args, **kwargs: None)
    modal.is_local = lambda: True
    for module in (modal, ModuleType("torch"), ModuleType("transformers"), ModuleType("huggingface_hub")):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    sys.modules["huggingface_hub"].snapshot_download = None
    runpy.run_path(str(script))
    return copies


def is_ignored(relative: Path, patterns: list[str]) -> bool:
    """Modal's `**/name` patterns: a path is skipped when any of its components matches the name."""
    return any(fnmatch(part, pattern.removeprefix("**/")) for pattern in patterns for part in relative.parts)


def runtime_data() -> list[Path]:
    paths = [*(PACKAGE / "general_tasks").glob("*.json"), *(PACKAGE / "configs").glob("*.yaml")]
    assert len(paths) > 1
    return [path.relative_to(PACKAGE) for path in paths]


@pytest.mark.parametrize("script", [RUN_EVAL, SCORE_BATCH], ids=["run_eval", "score_batch"])
def test_the_image_copies_the_package_with_its_general_task_catalog(monkeypatch, script):
    ((local, remote, ignore),) = copied_directories(monkeypatch, script)
    assert local.resolve() == PACKAGE and remote.endswith("/docs_over_priors")
    assert [path for path in runtime_data() if is_ignored(path, ignore)] == []
