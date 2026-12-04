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


def _combine_config(configs: list[dict]) -> dict:
    for config in configs:
        for field in ("rank_pattern", "alpha_pattern", "use_rslora"):
            if config.get(field):
                raise ValueError(f"Combining adapters with {field} is unsupported")
    compatible_defaults = {"bias": "none", "fan_in_fan_out": False, "ensure_weight_tying": False}
    first, *others = configs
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
        for other in others:
            other_value = other.get(field, compatible_defaults.get(field))
            if field in SAVED_MODULE_LISTS and isinstance(first_value, list) and isinstance(other_value, list):
                differs = set(first_value) != set(other_value)
            else:
                differs = first_value != other_value
            if differs:
                raise ValueError(f"Adapter configs differ in {field}")
    rank = sum(config["r"] for config in configs)
    return {**first, "r": rank, "lora_alpha": rank}


def _is_same_tensor(first: Tensor, other: Tensor) -> bool:
    return (
        first.dtype == other.dtype
        and first.values.shape == other.values.shape
        and np.array_equal(first.values.ravel().view("uint8"), other.values.ravel().view("uint8"))
    )


def combine(sources: list[Path], output: Path, weights: list[float]) -> None:
    """Concatenate two or more compatible adapters along the rank to represent their weighted delta sum exactly."""
    if len(sources) < 2 or len(sources) != len(weights):
        raise ValueError("Combining needs two or more adapters and one weight per adapter")
    if not all(math.isfinite(weight) for weight in weights):
        raise ValueError("Combination weights must be finite")
    adapters = [_load_adapter(source) for source in sources]
    config = _combine_config([adapter.config for adapter in adapters])
    first = adapters[0]
    if any(a.modules != first.modules or a.tensors.keys() != first.tensors.keys() for a in adapters[1:]):
        raise ValueError("Adapters must have the same LoRA targets and saved tensor keys")

    # The output has alpha == rank, so its scaling is one and each B carries its adapter's weight and scaling.
    factors = [weight * (a.config["lora_alpha"] / a.config["r"]) for weight, a in zip(weights, adapters, strict=True)]
    tensors = {}
    for name, first_tensor in first.tensors.items():
        parts = [adapter.tensors[name] for adapter in adapters]
        if name.endswith(LORA_A):
            if len({part.values.shape[1] for part in parts}) != 1:
                raise ValueError(f"LoRA input dimensions differ for {name}")
            if len({part.dtype for part in parts}) == 1:
                tensors[name] = Tensor(first_tensor.dtype, np.concatenate([part.values for part in parts], axis=0))
            else:
                values = np.concatenate([part.as_float() for part in parts], axis=0)
                tensors[name] = Tensor(values.dtype.name, values)
        elif name.endswith(LORA_B):
            if len({part.values.shape[0] for part in parts}) != 1:
                raise ValueError(f"LoRA output dimensions differ for {name}")
            scaled = [_scale_matrix(part, factor) for part, factor in zip(parts, factors, strict=True)]
            values = np.concatenate(scaled, axis=1)
            tensors[name] = Tensor(values.dtype.name, values)
        elif not all(_is_same_tensor(first_tensor, part) for part in parts[1:]):
            raise ValueError(f"Non-LoRA saved tensor differs: {name}")
        else:
            tensors[name] = first_tensor
    _save_adapter(output, (json.dumps(config, indent=2) + "\n").encode("utf-8"), tensors, first.metadata)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scale_parser = commands.add_parser("scale", help="multiply a single adapter's delta")
    scale_parser.add_argument("source", type=Path)
    scale_parser.add_argument("output", type=Path)
    scale_parser.add_argument("--factor", type=float, required=True)
    combine_parser = commands.add_parser("combine", help="sum two or more weighted adapter deltas")
    combine_parser.add_argument(
        "paths", type=Path, nargs="+", metavar="PATH", help="SOURCE SOURCE [SOURCE ...] OUTPUT"
    )
    combine_parser.add_argument("--weights", type=float, nargs="+", required=True, metavar="W")
    args = parser.parse_args(argv)
    try:
        if args.command == "scale":
            scale(args.source, args.output, args.factor)
        else:
            *sources, output = args.paths
            combine(sources, output, args.weights)
    except (ValueError, OSError, SafetensorError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
