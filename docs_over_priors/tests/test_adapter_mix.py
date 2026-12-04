"""Check the effective delta and file contract of mixed PEFT adapters."""

import json

import numpy as np
import pytest
from safetensors import TensorSpec, deserialize, safe_open, serialize_file
from safetensors.numpy import load_file, save_file

from docs_over_priors.release.adapter_mix import combine, main, scale

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
A = "base_model.model.q_proj.lora_A.weight"
B = "base_model.model.q_proj.lora_B.weight"
HEAD = "base_model.model.lm_head.weight"


def build_adapter(folder, rank, alpha, *, seed=123, **overrides):
    config = {
        "peft_type": "LORA",
        "base_model_name_or_path": "local-test/base",
        "revision": "example-revision",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": ["q_proj", "v_proj"],
        "modules_to_save": ["lm_head"],
        **overrides,
    }
    rng = np.random.default_rng(seed)
    weights = {HEAD: np.ones((3, 2), np.float32)}
    for target in ("q_proj", "v_proj"):
        weights[A.replace("q_proj", target)] = rng.standard_normal((rank, 5), dtype=np.float32)
        weights[B.replace("q_proj", target)] = rng.standard_normal((4, rank), dtype=np.float32)
    folder.mkdir()
    (folder / CONFIG).write_text(json.dumps(config), encoding="utf-8")
    save_file(weights, folder / WEIGHTS, metadata={"format": "pt"})
    return folder


def delta(folder, target):
    config = json.loads((folder / CONFIG).read_bytes())
    weights = load_file(folder / WEIGHTS)
    a, b = (weights[key.replace("q_proj", target)].astype(np.float64) for key in (A, B))
    return b @ a * (config["lora_alpha"] / config["r"])


@pytest.mark.parametrize("factor", [0.5, 0.75, 2.0])
def test_scale_cli_delta_and_config(tmp_path, factor):
    source = build_adapter(tmp_path / "source", 2, 5)
    output = tmp_path / "output"
    main(["scale", str(source), str(output), "--factor", str(factor)])

    original = load_file(source / WEIGHTS)
    scaled = load_file(output / WEIGHTS)
    for target in ("q_proj", "v_proj"):
        np.testing.assert_allclose(delta(output, target), factor * delta(source, target), atol=1e-5, rtol=0)
        np.testing.assert_array_equal(scaled[A.replace("q_proj", target)], original[A.replace("q_proj", target)])
    np.testing.assert_array_equal(scaled[HEAD], original[HEAD])
    assert (output / CONFIG).read_bytes() == (source / CONFIG).read_bytes()
    with safe_open(output / WEIGHTS, framework="np") as handle:
        assert handle.metadata() == {"format": "pt"}


def test_combine_cli_exact_weighted_delta(tmp_path):
    left = build_adapter(tmp_path / "left", 2, 7)
    right = build_adapter(tmp_path / "right", 3, 2, seed=124, target_modules=["v_proj", "q_proj"])
    output = tmp_path / "output"
    main(["combine", str(left), str(right), str(output), "--weights", "0.7", "-0.3"])

    weights = load_file(output / WEIGHTS)
    for target in ("q_proj", "v_proj"):
        expected = 0.7 * delta(left, target) - 0.3 * delta(right, target)
        np.testing.assert_allclose(delta(output, target), expected, atol=1e-5, rtol=0)
    assert weights[A].shape == (5, 5)
    assert weights[B].shape == (4, 5)
    np.testing.assert_array_equal(weights[HEAD], load_file(left / WEIGHTS)[HEAD])
    config = json.loads((left / CONFIG).read_bytes())
    assert json.loads((output / CONFIG).read_bytes()) == {**config, "r": 5, "lora_alpha": 5}


def test_combine_three_adapters_is_the_exact_average_of_their_deltas(tmp_path):
    sources = [build_adapter(tmp_path / f"s{n}", 2, 4, seed=200 + n) for n in range(3)]
    output = tmp_path / "soup"
    main(["combine", *map(str, sources), str(output), "--weights", *[repr(1 / 3)] * 3])

    weights = load_file(output / WEIGHTS)
    for target in ("q_proj", "v_proj"):
        expected = sum(delta(source, target) for source in sources) / 3
        np.testing.assert_allclose(delta(output, target), expected, atol=1e-6, rtol=0)
        a_key = A.replace("q_proj", target)
        concatenated = np.concatenate([load_file(source / WEIGHTS)[a_key] for source in sources], axis=0)
        np.testing.assert_array_equal(weights[a_key], concatenated)
    assert weights[A].shape == (6, 5) and weights[B].shape == (4, 6)
    assert (
        json.loads((output / CONFIG).read_bytes())["r"]
        == json.loads((output / CONFIG).read_bytes())["lora_alpha"]
        == 6
    )
    with pytest.raises(ValueError, match="one weight per adapter"):
        combine(sources, tmp_path / "other", [0.5, 0.5])
    with pytest.raises(ValueError, match="two or more"):
        combine(sources[:1], tmp_path / "other", [1.0])
    assert not (tmp_path / "other").exists()


def test_combine_refuses_a_third_adapter_that_differs(tmp_path):
    first, second = build_adapter(tmp_path / "first", 2, 4), build_adapter(tmp_path / "second", 2, 4, seed=7)
    third = build_adapter(tmp_path / "third", 2, 4, revision="other-revision")
    with pytest.raises(ValueError, match="revision"):
        combine([first, second, third], tmp_path / "output", [1 / 3] * 3)
    weights = load_file(third / WEIGHTS)
    weights[HEAD] = weights[HEAD] + 1
    (third / CONFIG).write_text((first / CONFIG).read_text(encoding="utf-8"), encoding="utf-8")
    save_file(weights, third / WEIGHTS)
    with pytest.raises(ValueError, match="Non-LoRA saved tensor differs"):
        combine([first, second, third], tmp_path / "output", [1 / 3] * 3)
    assert not (tmp_path / "output").exists()


def test_bfloat16_source_preserves_a_and_writes_precise_b(tmp_path):
    source = build_adapter(tmp_path / "source", 2, 5)
    weights = load_file(source / WEIGHTS)
    raw = {key: (values.view("uint32") >> 16).astype("uint16") for key, values in weights.items()}
    serialize_file(
        {
            key: TensorSpec(dtype="bfloat16", shape=bits.shape, data_ptr=bits.ctypes.data, data_len=bits.nbytes)
            for key, bits in raw.items()
        },
        source / WEIGHTS,
    )
    output = tmp_path / "output"
    scale(source, output, 0.75)

    stored = dict(deserialize((output / WEIGHTS).read_bytes()))
    assert stored[A]["dtype"] == "BF16"
    assert stored[A]["data"] == raw[A].tobytes()
    assert stored[HEAD]["data"] == raw[HEAD].tobytes()
    assert stored[B]["dtype"] == "F32"
    a = (raw[A].astype("uint32") << 16).view("float32").astype(np.float64)
    b = (raw[B].astype("uint32") << 16).view("float32").astype(np.float64)
    scaled_b = np.frombuffer(stored[B]["data"], dtype="float32").reshape(b.shape).astype(np.float64)
    np.testing.assert_allclose(scaled_b @ a * 2.5, (b @ a) * 2.5 * 0.75, atol=1e-5, rtol=0)


@pytest.mark.parametrize("factor", [0.0, -0.5, 2.001, float("nan"), float("inf")])
def test_scale_rejects_out_of_range_factor(tmp_path, factor):
    with pytest.raises(ValueError, match="Scale must be"):
        scale(tmp_path / "source", tmp_path / "output", factor)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"base_model_name_or_path": "other/base"}, "base_model_name_or_path"),
        ({"revision": "other-revision"}, "revision"),
        ({"target_modules": ["v_proj"]}, "target_modules"),
        ({"use_rslora": True}, "use_rslora"),
        ({"alpha_pattern": {"q_proj": 3}}, "alpha_pattern"),
        ({"use_dora": True}, "use_dora"),
    ],
)
def test_combine_rejects_incompatible_configs(tmp_path, overrides, message):
    first = build_adapter(tmp_path / "first", 2, 4)
    second = build_adapter(tmp_path / "second", 2, 4, **overrides)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=message):
        combine([first, second], output, [0.5, 0.5])
    assert not output.exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("head", "Non-LoRA saved tensor differs"),
        ("missing", "matching LoRA A and B"),
        ("rank", "matrix rank differs"),
        ("target", "same LoRA targets"),
        ("shape", "LoRA input dimensions differ"),
    ],
)
def test_combine_rejects_incompatible_tensors(tmp_path, change, message):
    first = build_adapter(tmp_path / "first", 2, 4)
    second = build_adapter(tmp_path / "second", 2, 4)
    weights = load_file(second / WEIGHTS)
    match change:
        case "head":
            weights[HEAD] = weights[HEAD] + 1
        case "missing":
            del weights[B]
        case "rank":
            weights[A], weights[B] = weights[A][:1].copy(), weights[B][:, :1].copy()
        case "target":
            weights[A.replace("q_proj", "k_proj")] = weights.pop(A)
            weights[B.replace("q_proj", "k_proj")] = weights.pop(B)
        case "shape":
            weights[A] = weights[A][:, :4].copy()
    save_file(weights, second / WEIGHTS)
    with pytest.raises(ValueError, match=message):
        combine([first, second], tmp_path / "output", [0.5, 0.5])


def test_refuses_to_overwrite_local_artifact(tmp_path):
    source = build_adapter(tmp_path / "source", 2, 4)
    before = (source / WEIGHTS).read_bytes()
    with pytest.raises(FileExistsError, match="Output already exists"):
        scale(source, source, 0.5)
    assert (source / WEIGHTS).read_bytes() == before


def test_combine_rejects_nonfinite_weight(tmp_path):
    with pytest.raises(ValueError, match="weights must be finite"):
        combine([tmp_path / "first", tmp_path / "second"], tmp_path / "output", [float("nan"), 0.5])
