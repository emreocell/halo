"""Build the offline scorebox from the Modal evaluator's image recipe."""

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from docs_over_priors.brev import replay
from docs_over_priors.eval import humaneval, libevol
from docs_over_priors.eval.code_update_arena import DATASET_FILE as CUA_FILE
from docs_over_priors.harness.numpy_surface import CONTAINER_MARKER
from docs_over_priors.harness.pandas_surface import NUMPY_VERSION
from docs_over_priors.harness.pandas_surface import VERSION as PANDAS_VERSION

IMAGE = "dop-scorebox:round3"
DATA_FILES = {replay.CUA_DEV: CUA_FILE, humaneval.NAME: humaneval.DATASET_FILE}
PAIR = ('f"numpy=={NUMPY_VERSION}"', 'f"pandas=={PANDAS_VERSION}"')


def _assignment(source: ast.Module, name: str) -> ast.expr:
    for statement in source.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in statement.targets
        ):
            return statement.value
    raise ValueError(f"Modal image recipe has no {name} assignment")


def _image_calls(source: ast.Module) -> list[ast.Call]:
    node = _assignment(source, "image")
    calls = []
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        calls.append(node)
        node = node.func.value
    return calls[::-1]


def read_modal_recipe(package: Path) -> tuple[str, tuple[tuple[str, ...], ...]]:
    """Read the registry base and pins and fail if either Modal image changes its install recipe."""
    runner, batch = (
        ast.parse((package / "modal" / name).read_text(encoding="utf-8"))
        for name in ("run_eval.py", "score_batch.py")
    )
    runner_calls = _image_calls(runner)
    batch_calls = _image_calls(batch)
    expected = (
        ["from_registry", "entrypoint", "pip_install", "pip_install", "env", "add_local_dir"],
        ["debian_slim", "pip_install", "env", "add_local_dir"],
    )
    for calls, methods in zip((runner_calls, batch_calls), expected, strict=True):
        if [call.func.attr for call in calls] != methods:
            raise ValueError("Modal image steps changed. Review the scorebox build recipe.")
    expected_args = (("HALO_IMAGE",), ("[]",), PAIR, ("*libevol.PARSER_REQUIREMENTS",), PAIR)
    for call, args in zip((*runner_calls[:4], batch_calls[1]), expected_args, strict=True):
        expected_call = ast.parse(f"f({', '.join(args)})", mode="eval").body
        if call.keywords or list(map(ast.dump, call.args)) != list(map(ast.dump, expected_call.args)):
            raise ValueError("Modal base, entrypoint or package expressions changed. Review the scorebox build recipe.")
    base = ast.literal_eval(_assignment(runner, "HALO_IMAGE"))
    if not isinstance(base, str) or not base.startswith("public.ecr.aws/whitecircle/halo:"):
        raise ValueError("Modal evaluator must name a public Halo base image")
    return base, ((f"numpy=={NUMPY_VERSION}", f"pandas=={PANDAS_VERSION}"), libevol.PARSER_REQUIREMENTS)


def dockerfile(base: str, installs: tuple[tuple[str, ...], ...]) -> str:
    commands = [
        f"FROM {base}",
        "USER root",
        *("RUN " + json.dumps(["python", "-m", "pip", "install", "--no-cache-dir", *group]) for group in installs),
        f"ENV PYTHONPATH=/opt/dop PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp {CONTAINER_MARKER}=1",
        "COPY --chmod=0555 docs_over_priors /opt/dop/docs_over_priors",
        "COPY --chmod=0555 data /opt/dop/data",
        "USER 65534:65534",
        "WORKDIR /tmp",
        'ENTRYPOINT ["python", "-m", "docs_over_priors.brev.scorebox.score"]',
    ]
    return "\n".join(commands) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cua-source", required=True, type=Path)
    parser.add_argument("--humaneval-source", required=True, type=Path)
    parser.add_argument("--tag", default=IMAGE)
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[2]
    base, installs = read_modal_recipe(package)
    with tempfile.TemporaryDirectory(prefix="dop-scorebox-build-") as directory:
        context = Path(directory)
        sources = context / "data"
        sources.mkdir()
        for gate, source in ((replay.CUA_DEV, args.cua_source), (humaneval.NAME, args.humaneval_source)):
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != replay.SOURCE_SHA256[gate]:
                parser.error(f"{gate} canonical source SHA-256 differs from the pin")
            (sources / DATA_FILES[gate]).write_bytes(data)
        shutil.copytree(
            package, context / package.name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests", ".pytest_cache", ".ruff_cache"),
        )
        (context / "Dockerfile").write_text(dockerfile(base, installs), encoding="utf-8")
        subprocess.run(["docker", "build", "--tag", args.tag, str(context)], check=True)


if __name__ == "__main__":
    main()
