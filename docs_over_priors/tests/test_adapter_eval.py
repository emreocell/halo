"""Check how the evaluator loads a LoRA adapter, with fake model libraries (no download, no GPU)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from docs_over_priors.eval import hf_generation


class FakeModel:
    def __init__(self, name: str):
        self.name = name
        self.evaluating = False
        self.generation_config = SimpleNamespace(eos_token_id=2)

    def eval(self):
        self.evaluating = True


class FakeLibraries:
    """Stands in for `import_module`: serves fake torch, transformers and Halo adapter modules and records requests."""

    def __init__(self, tied=None, text_only_class=False):
        self.requested: list[str] = []
        self.loaded: list[tuple] = []
        self.applied: list[tuple] = []
        self.merged = FakeModel("merged")
        self.tied = tied or {}
        self.text_only_class = text_only_class

    def __call__(self, name: str):
        self.requested.append(name)
        modules = {
            "torch": SimpleNamespace(
                bfloat16="bfloat16", cuda=SimpleNamespace(is_available=lambda: False), __version__="0"
            ),
            "transformers": SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=self._tokenizer),
                AutoModelForImageTextToText=SimpleNamespace(from_pretrained=self._model),
                __version__="0",
            ),
            "halo.checkpoint.tools.adapter_merge": SimpleNamespace(
                load_base_for_adapter=self._load_base_for_adapter, apply_adapter=self._apply_adapter
            ),
            "halo.models.peft_adapters": SimpleNamespace(adapted_tied_embeddings=lambda model: self.tied),
        }
        return modules[name]

    def _tokenizer(self, name):
        return SimpleNamespace(padding_side="right", pad_token=None, eos_token="</s>", pad_token_id=0)

    def _model(self, name, **kwargs):
        self.loaded.append((name, kwargs))
        return FakeModel(name)

    def _load_base_for_adapter(self, adapter_dir, base_model_path, load_base_model, *, excuse_task_head, log):
        base = load_base_model(base_model_path, excuse_task_head=excuse_task_head)
        if self.text_only_class:
            load_base_model(base_model_path, excuse_task_head=excuse_task_head, text_only=True)
        return SimpleNamespace(model=base, text_only=False)

    def _apply_adapter(self, adapter_dir, model, *, adapter_processor, base_processor, log):
        self.applied.append((adapter_dir, model, adapter_processor, base_processor))
        return SimpleNamespace(merge_and_unload=lambda: self.merged)


@pytest.fixture
def libraries(monkeypatch):
    fake = FakeLibraries()
    monkeypatch.setattr(hf_generation, "import_module", fake)
    return fake


def test_without_an_adapter_neither_halo_nor_peft_is_imported(libraries):
    generator = hf_generation.HfGenerator("base/model", 0.7, 16, 4)
    assert libraries.requested == ["torch", "transformers"]
    assert generator._model.name == "base/model" and generator._model.evaluating


def test_an_adapter_is_merged_into_the_base_loaded_with_the_ordinary_settings(libraries, tmp_path: Path):
    generator = hf_generation.HfGenerator("base/model", 0.7, 16, 4, tmp_path)
    assert libraries.loaded == [
        ("base/model", {"dtype": "bfloat16", "device_map": "cpu", "attn_implementation": "sdpa"})
    ]
    assert libraries.requested[:2] == ["torch", "transformers"]
    adapter_dir, adapted, adapter_processor, base_processor = libraries.applied[0]
    assert adapter_dir == str(tmp_path) and adapted.name == "base/model"
    assert adapter_processor is None and base_processor is None
    assert generator._model is libraries.merged and libraries.merged.evaluating


def test_an_adapter_that_addresses_another_model_class_is_refused_not_applied(monkeypatch, tmp_path: Path):
    fake = FakeLibraries(text_only_class=True)
    monkeypatch.setattr(hf_generation, "import_module", fake)
    with pytest.raises(ValueError, match="does not address the loaded FakeModel"):
        hf_generation.HfGenerator("base/model", 0.7, 16, 4, tmp_path)
    assert fake.applied == []


def test_an_adapter_over_a_tied_embedding_pair_is_refused_before_merging(monkeypatch, tmp_path: Path):
    fake = FakeLibraries(tied={"embed_tokens": "input embedding"})
    monkeypatch.setattr(hf_generation, "import_module", fake)
    with pytest.raises(ValueError, match="tied embedding pair"):
        hf_generation.HfGenerator("base/model", 0.7, 16, 4, tmp_path)
