"""Stage contracts and private workspace artifact references."""

import re
from pathlib import PurePosixPath

from docs_over_priors.recipes import RECIPES

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MERGED_MODEL_CONTEXT = 16384
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
CONFIG_NAMES = tuple(RECIPES)
HALO_WORKSPACE = "/workspace"
TERMINAL_STAGES = frozenset({"COMPLETED", "CANCELED", "ERROR", "DELETED"})
ARTIFACT_URI = "hf://datasets/"


def build_artifact_uri(repo_id: str, path: str) -> str:
    return f"{ARTIFACT_URI}{repo_id}/{path}"


def validate_artifact(value: str, repo_id: str, leaf: str) -> str:
    """Return the path of a retained artifact in the selected private workspace."""
    prefix = f"{ARTIFACT_URI}{repo_id}/"
    path = value.removeprefix(prefix)
    parts = PurePosixPath(path).parts
    if (
        len(parts) != 4
        or parts[0] != "runs"
        or parts[2:] != ("outputs", leaf)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*-[0-9a-f]{12}", parts[1])
        or path != "/".join(parts)
    ):
        raise ValueError(f"Expected a {leaf} artifact URI from the selected workspace")
    return path
