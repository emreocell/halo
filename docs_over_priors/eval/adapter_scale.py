"""Scale a LoRA adapter's weight update: write a copy whose delta-W is `scale` times the original (opt-in tool).

    python -m docs_over_priors.eval.adapter_scale --src ADAPTER_DIR --dst NEW_DIR --scale 0.85

delta-W of a LoRA module is `(alpha / r) * B @ A`, so multiplying every `lora_B` matrix by `scale` multiplies delta-W by
`scale` for any alpha, rank or rank pattern, while every `lora_A` matrix and every other tensor stays byte-identical.
The file is read and written as plain safetensors (header plus raw bytes) so that bfloat16 needs no torch. The source is
never modified, `--dst` must not exist, and `adapter_config.json` is copied unchanged: a scale of 1 reproduces the
adapter's weights exactly.
"""

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

CONFIG_FILE = "adapter_config.json"
WEIGHTS_FILE = "adapter_model.safetensors"
PROVENANCE_FILE = "scale_provenance.json"
B_MARKER = ".lora_B."
HEADER_LIMIT = 100 * 1024 * 1024
MAX_SCALE = 2.0


def read_header(data: bytes) -> tuple[dict, int]:
    """The safetensors header and the offset where the tensor bytes start."""
    if len(data) < 8:
        raise ValueError("not a safetensors file: shorter than its length prefix")
    (length,) = struct.unpack("<Q", data[:8])
    if length > HEADER_LIMIT or 8 + length > len(data):
        raise ValueError("not a safetensors file: bad header length")
    return json.loads(data[8 : 8 + length]), 8 + length


def _to_float32(raw: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "F32":
        return raw.view(np.float32).copy()
    if dtype == "F16":
        return raw.view(np.float16).astype(np.float32)
    if dtype == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"cannot scale a {dtype} tensor")


def _from_float32(values: np.ndarray, dtype: str) -> bytes:
    if dtype == "F32":
        return values.astype(np.float32).tobytes()
    if dtype == "F16":
        return values.astype(np.float16).tobytes()
    bits = values.astype(np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))  # round to nearest even
    return (rounded >> np.uint32(16)).astype(np.uint16).tobytes()


def scale_weights(data: bytes, scale: float) -> tuple[bytes, dict]:
    """The safetensors bytes with every `lora_B` tensor multiplied by `scale`, and a count of what changed."""
    header, start = read_header(data)
    out = bytearray(data)
    scaled = 0
    for name, entry in header.items():
        if name == "__metadata__" or B_MARKER not in name:
            continue
        begin, end = entry["data_offsets"]
        raw = np.frombuffer(data, dtype=np.uint8, count=end - begin, offset=start + begin)
        values = _to_float32(raw, entry["dtype"])
        if not np.isfinite(values).all():
            raise ValueError(f"{name} holds non-finite values")
        out[start + begin : start + end] = _from_float32(values * np.float32(scale), entry["dtype"])
        scaled += 1
    a_matrices = sum(B_MARKER.replace("_B", "_A") in name for name in header)
    if scaled == 0 or scaled != a_matrices:
        raise ValueError(f"expected one lora_B per lora_A, found {scaled} lora_B and {a_matrices} lora_A tensors")
    return bytes(out), {"lora_b_tensors_scaled": scaled, "lora_a_tensors_untouched": a_matrices}


def check_scaled(source: bytes, scaled: bytes, scale: float) -> dict:
    """Verify `scaled` against `source`: same header, lora_A and other tensors identical, lora_B within rounding."""
    header, start = read_header(source)
    if read_header(scaled) != (header, start) or len(scaled) != len(source):
        raise ValueError("the scaled file changed the header or the length")
    worst = 0.0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        begin, end = entry["data_offsets"]
        before = np.frombuffer(source, dtype=np.uint8, count=end - begin, offset=start + begin)
        after = np.frombuffer(scaled, dtype=np.uint8, count=end - begin, offset=start + begin)
        if B_MARKER not in name:
            if not np.array_equal(before, after):
                raise ValueError(f"{name} must be unchanged")
            continue
        want = _to_float32(before, entry["dtype"]) * np.float32(scale)
        got = _to_float32(after, entry["dtype"])
        tolerance = {"F32": 1e-6, "F16": 2e-3, "BF16": 1e-2}[entry["dtype"]]
        if not np.allclose(got, want, rtol=tolerance, atol=0):
            raise ValueError(f"{name} is not {scale} times the original")
        nonzero = want != 0
        error = float(np.max(np.abs(got[nonzero] - want[nonzero]) / np.abs(want[nonzero]))) if nonzero.any() else 0.0
        worst = max(worst, error)
    return {"max_relative_error": worst}


def scale_adapter(source: Path, destination: Path, scale: float) -> dict:
    """Write the scaled copy of the adapter directory `source` to the new directory `destination`."""
    if not 0 < scale <= MAX_SCALE:
        raise ValueError(f"--scale must be in (0, {MAX_SCALE}]")
    for filename in (CONFIG_FILE, WEIGHTS_FILE):
        if not (source / filename).is_file():
            raise FileNotFoundError(f"{source} must hold {CONFIG_FILE} and {WEIGHTS_FILE}")
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; an adapter is never overwritten")
    original = (source / WEIGHTS_FILE).read_bytes()
    scaled, counts = scale_weights(original, scale)
    report = counts | check_scaled(original, scaled, scale) | {"scale": scale}
    destination.mkdir(parents=True)
    (destination / WEIGHTS_FILE).write_bytes(scaled)
    shutil.copyfile(source / CONFIG_FILE, destination / CONFIG_FILE)
    provenance = report | {"source": str(source), "method": "lora_B x scale (delta-W x scale)"}
    (destination / PROVENANCE_FILE).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m docs_over_priors.eval.adapter_scale", description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    args = parser.parse_args(argv)
    sys.stdout.write(json.dumps(scale_adapter(args.src, args.dst, args.scale), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
