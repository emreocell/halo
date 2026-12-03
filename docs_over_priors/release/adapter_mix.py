"""Build scaled or combined PEFT linear LoRA adapters on CPU."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import SafetensorError, TensorSpec, deserialize, safe_open, serialize_file

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
LORA_A = ".lora_A.weight"
LORA_B = ".lora_B.weight"
SAVED_MODULE_LISTS = ("target_modules", "modules_to_save", "exclude_modules")
DTYPES = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "U16": "uint16",
    "I16": "int16",
    "U32": "uint32",
    "I32": "int32",
    "U64": "uint64",
    "I64": "int64",
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
}


@dataclass(frozen=True)
class Tensor:
    dtype: str
    values: np.ndarray

    def as_float(self) -> np.ndarray:
        if self.dtype == "bfloat16":
            return (self.values.astype("uint32") << 16).view("float32")
        return self.values.astype(np.result_type(self.values.dtype, np.float32), copy=False)

    def spec(self) -> TensorSpec:
        return TensorSpec(
            dtype=self.dtype, shape=self.values.shape, data_ptr=self.values.ctypes.data, data_len=self.values.nbytes
        )


@dataclass(frozen=True)
class Adapter:
    config: dict
    config_bytes: bytes
    tensors: dict[str, Tensor]
    modules: set[str]
    metadata: dict[str, str] | None


def _validate_config(config: dict) -> None:
    if config.get("peft_type") != "LORA" or not config.get("base_model_name_or_path"):
        raise ValueError("Expected a LoRA config that names its base model")
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if type(rank) is not int or rank <= 0 or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive and finite")
    for field in (
        "use_dora",
        "use_qalora",
        "use_bdlora",
        "lora_bias",
        "alora_invocation_tokens",
        "target_parameters",
    ):
        if config.get(field):
            raise ValueError(f"Unsupported linear LoRA config field: {field}")
    if config.get("bias", "none") != "none":
        raise ValueError("Only LoRA adapters with bias='none' are supported")


def _load_adapter(folder: Path) -> Adapter:
    config_bytes = (folder / CONFIG).read_bytes()
    config = json.loads(config_bytes)
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object in the LoRA config")
    _validate_config(config)
    weights = folder / WEIGHTS
    with safe_open(weights, framework="np") as handle:
        metadata = handle.metadata()
    tensors = {}
    for name, item in deserialize(weights.read_bytes()):
        if item["dtype"] not in DTYPES:
            raise ValueError(f"Unsupported safetensors dtype for {name}: {item['dtype']}")
        dtype = DTYPES[item["dtype"]]
        storage = "uint16" if dtype == "bfloat16" else dtype
        values = np.frombuffer(item["data"], dtype=storage).reshape(item["shape"])
        tensors[name] = Tensor(dtype, values)

    modules = {name.removesuffix(LORA_A) for name in tensors if name.endswith(LORA_A)}
    b_modules = {name.removesuffix(LORA_B) for name in tensors if name.endswith(LORA_B)}
    if not modules or modules != b_modules:
        raise ValueError("Expected matching LoRA A and B tensors for every module")
    for name in tensors:
        if any(part.startswith("lora_") for part in name.split(".")) and not name.endswith((LORA_A, LORA_B)):
            raise ValueError(f"Unsupported LoRA tensor: {name}")
    for module in modules:
        a, b = (tensors[module + suffix] for suffix in (LORA_A, LORA_B))
        if any(not tensor.dtype.startswith(("float", "bfloat")) or tensor.values.ndim != 2 for tensor in (a, b)):
            raise ValueError(f"Expected floating-point LoRA matrices for {module}")
        if a.values.shape[0] != b.values.shape[1] or a.values.shape[0] <= 0:
            raise ValueError(f"LoRA rank dimensions differ for {module}")
        if not config.get("rank_pattern") and a.values.shape[0] != config["r"]:
            raise ValueError(f"LoRA matrix rank differs from the config for {module}")
    return Adapter(config, config_bytes, tensors, modules, metadata)


def _save_adapter(folder: Path, config: bytes, tensors: dict[str, Tensor], metadata: dict[str, str] | None) -> None:
    if folder.exists():
        raise FileExistsError(f"Output already exists: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as staging:
        artifact = Path(staging) / "adapter"
        artifact.mkdir()
        (artifact / CONFIG).write_bytes(config)
        serialize_file({name: tensor.spec() for name, tensor in tensors.items()}, artifact / WEIGHTS, metadata)
        artifact.rename(folder)


def _scale_matrix(tensor: Tensor, factor: float) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        values = tensor.as_float() * factor
    if not np.isfinite(values).all():
        raise ValueError("LoRA B scaling produced non-finite values")
    return values


def scale(source: Path, output: Path, factor: float) -> None:
    """Multiply every LoRA B matrix by a factor in (0, 2]."""
    if not 0 < factor <= 2:
        raise ValueError("Scale must be in (0, 2]")
    adapter = _load_adapter(source)
    tensors = adapter.tensors.copy()
    for module in adapter.modules:
        key = module + LORA_B
        values = _scale_matrix(tensors[key], factor)
        tensors[key] = Tensor(values.dtype.name, values)
    _save_adapter(output, adapter.config_bytes, tensors, adapter.metadata)


def _combine_config(first: dict, second: dict) -> dict:
    for config in (first, second):
        for field in ("rank_pattern", "alpha_pattern", "use_rslora"):
            if config.get(field):
                raise ValueError(f"Combining adapters with {field} is unsupported")
    compatible_defaults = {"bias": "none", "fan_in_fan_out": False, "ensure_weight_tying": False}
    for field in (
        "base_model_name_or_path",
        "revision",
        "task_type",
        "fan_in_fan_out",
        "layers_to_transform",
        "layers_pattern",
        "layer_replication",
        "ensure_weight_tying",
        *SAVED_MODULE_LISTS,
    ):
        first_value = first.get(field, compatible_defaults.get(field))
        second_value = second.get(field, compatible_defaults.get(field))
        if field in SAVED_MODULE_LISTS and isinstance(first_value, list) and isinstance(second_value, list):
            first_value, second_value = set(first_value), set(second_value)
        if first_value != second_value:
            raise ValueError(f"Adapter configs differ in {field}")
    rank = first["r"] + second["r"]
    return {**first, "r": rank, "lora_alpha": rank}


def combine(first: Path, second: Path, output: Path, weight1: float, weight2: float) -> None:
    """Concatenate two compatible adapters to represent their weighted delta sum."""
    if not math.isfinite(weight1) or not math.isfinite(weight2):
        raise ValueError("Combination weights must be finite")
    left, right = _load_adapter(first), _load_adapter(second)
    config = _combine_config(left.config, right.config)
    if left.modules != right.modules or left.tensors.keys() != right.tensors.keys():
        raise ValueError("Adapters must have the same LoRA targets and saved tensor keys")

    # The output has alpha == rank, so its scaling is one.
    first_factor = weight1 * (left.config["lora_alpha"] / left.config["r"])
    second_factor = weight2 * (right.config["lora_alpha"] / right.config["r"])
    tensors = {}
    for name, first_tensor in left.tensors.items():
        second_tensor = right.tensors[name]
        if name.endswith(LORA_A):
            if first_tensor.values.shape[1] != second_tensor.values.shape[1]:
                raise ValueError(f"LoRA input dimensions differ for {name}")
            if first_tensor.dtype == second_tensor.dtype:
                values = np.concatenate((first_tensor.values, second_tensor.values), axis=0)
                tensors[name] = Tensor(first_tensor.dtype, values)
            else:
                values = np.concatenate((first_tensor.as_float(), second_tensor.as_float()), axis=0)
                tensors[name] = Tensor(values.dtype.name, values)
        elif name.endswith(LORA_B):
            if first_tensor.values.shape[0] != second_tensor.values.shape[0]:
                raise ValueError(f"LoRA output dimensions differ for {name}")
            values = np.concatenate(
                (_scale_matrix(first_tensor, first_factor), _scale_matrix(second_tensor, second_factor)), axis=1
            )
            tensors[name] = Tensor(values.dtype.name, values)
        elif (
            first_tensor.dtype != second_tensor.dtype
            or first_tensor.values.shape != second_tensor.values.shape
            or not np.array_equal(
                first_tensor.values.ravel().view("uint8"), second_tensor.values.ravel().view("uint8")
            )
        ):
            raise ValueError(f"Non-LoRA saved tensor differs: {name}")
        else:
            tensors[name] = first_tensor
    _save_adapter(output, (json.dumps(config, indent=2) + "\n").encode("utf-8"), tensors, left.metadata)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scale_parser = commands.add_parser("scale", help="multiply a single adapter's delta")
    scale_parser.add_argument("source", type=Path)
    scale_parser.add_argument("output", type=Path)
    scale_parser.add_argument("--factor", type=float, required=True)
    combine_parser = commands.add_parser("combine", help="sum two weighted adapter deltas")
    combine_parser.add_argument("first", type=Path)
    combine_parser.add_argument("second", type=Path)
    combine_parser.add_argument("output", type=Path)
    combine_parser.add_argument("--weights", type=float, nargs=2, required=True, metavar=("W1", "W2"))
    args = parser.parse_args(argv)
    try:
        if args.command == "scale":
            scale(args.source, args.output, args.factor)
        else:
            combine(args.first, args.second, args.output, *args.weights)
    except (ValueError, OSError, SafetensorError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
