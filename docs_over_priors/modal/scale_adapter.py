"""Modal CPU stage: write a scaled copy of a LoRA adapter on the `halo-dop-smoke` Volume (opt-in diagnostic tool).

    modal run docs_over_priors/modal/scale_adapter.py --src checkpoints/queue-rc-big-u/checkpoint-349 \
        --dst checkpoints/fallback-diag/rc-big-u-s085 --scale 0.85

Both paths are relative to the Volume root. The source is only read and an existing destination is refused, so no
adapter is ever overwritten; evaluate the copy with `run_eval.py --adapter vol://<dst>`. The scaling itself is
`docs_over_priors.eval.adapter_scale`, which is plain numpy.
"""

import json
import re
import sys
from pathlib import Path

import modal

VOLUME_MOUNT = "/mnt/halo"  # a plain str: the client may run on Windows, where Path would mangle it
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root")
VOLUME_PATH = r"[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)*"

app = modal.App("halo-dop-scale-adapter")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy")
    .add_local_file(REPO_ROOT / "docs_over_priors/eval/adapter_scale.py", remote_path="/root/adapter_scale.py")
)

with image.imports():
    import adapter_scale

volume = modal.Volume.from_name("halo-dop-smoke", version=2)


def volume_path(path: str) -> str:
    if re.fullmatch(VOLUME_PATH, path) is None:
        raise ValueError("a Volume path must be a plain relative path")
    return path


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=2, memory=8192, timeout=900)
def scale_remote(source: str, destination: str, factor: float) -> dict:
    volume.reload()
    report = adapter_scale.scale_adapter(
        Path(VOLUME_MOUNT) / volume_path(source), Path(VOLUME_MOUNT) / volume_path(destination), factor
    )
    volume.commit()
    return report


@app.local_entrypoint()
def main(src: str, dst: str, scale: float) -> None:
    result = scale_remote.remote(volume_path(src), volume_path(dst), scale)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
