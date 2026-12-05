"""Chat-template validation and batched Hugging Face generation."""

import time
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

# The Hub chat template of Ministral 3 renders a dated default system prompt when a conversation has no system
# message of its own. These phrases belong to that default text and never to an item's explicit one.
DEFAULT_PROMPT_MARKERS = ("Le Chat", "The current date is", "knowledge base was last updated")
RENDER_PREVIEW_CHARS = 160
MIB = 1024 * 1024


@dataclass(frozen=True)
class Completion:
    """One generated answer: its text, how many tokens it took and whether it ran into the token limit."""

    text: str
    new_tokens: int
    truncated: bool


class RenderingError(RuntimeError):
    """A rendered prompt does not carry exactly the explicit system message of its item."""


def check_rendering(rendered: str, system_text: str) -> None:
    """Raise when `rendered` lacks the explicit system text or carries the template's dated default prompt."""
    if system_text not in rendered:
        raise RenderingError("the rendered prompt does not contain the explicit system message")
    found = [marker for marker in DEFAULT_PROMPT_MARKERS if marker in rendered and marker not in system_text]
    if found:
        raise RenderingError(f"the rendered prompt carries the template's default system prompt ({found})")


def render_prompts(tokenizer, prompts: list[list[dict]], *, template_default_system: bool = False) -> list[str]:
    """Apply the chat template to every conversation and verify each rendering.

    With `template_default_system` (a diagnostic), a conversation without a system message is rendered with the
    template's dated default prompt, which must then be present; one with a system message is checked as always.
    """
    rendered = []
    for messages in prompts:
        if template_default_system and messages and messages[0]["role"] == "user":
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if not all(marker in text for marker in DEFAULT_PROMPT_MARKERS):
                raise RenderingError("a prompt without a system message lacks the template's default system prompt")
            rendered.append(text)
            continue
        if not messages or messages[0]["role"] != "system":
            raise RenderingError("every prompt needs an explicit system message as its first message")
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        check_rendering(text, messages[0]["content"])
        rendered.append(text)
    return rendered


def length_batches(texts: list[str], batch_size: int) -> list[list[int]]:
    """Indices of `texts` in batches of similar length, which keeps left padding (and wasted compute) small."""
    order = sorted(range(len(texts)), key=lambda index: (len(texts[index]), index))
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def cut_at_stop(ids: list[int], stop_ids: set[int]) -> tuple[list[int], bool]:
    """The tokens before the first stop token, and whether the generation ran into its token limit instead."""
    stops = [position for position, token in enumerate(ids) if token in stop_ids]
    return (ids[: stops[0]], False) if stops else (ids, True)


def sampling_arguments(temperature: float, max_new_tokens: int, pad_token_id: int | None) -> dict:
    """`generate` keyword arguments: plain temperature sampling (no top-k, no nucleus), or greedy at temperature 0."""
    settings = {"max_new_tokens": max_new_tokens, "pad_token_id": pad_token_id}
    if temperature > 0:
        return {**settings, "do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0}
    return {**settings, "do_sample": False}


def merge_adapter(model, adapter_dir: Path, base_model: str):
    """Fold the saved LoRA adapter at `adapter_dir` into `model` in memory, with Halo's own adapter loading.

    `model` is the checkpoint `base_model` names, loaded as the class the adapter's keys address: an adapter that
    addresses another class (Halo would retry it as text-only) is refused instead of applied to nothing.
    """
    # Halo's adapter code imports peft, which only an adapter evaluation needs.
    adapter_merge = import_module("halo.checkpoint.tools.adapter_merge")
    adapter_dir = str(adapter_dir)

    def hand_over_loaded(path: str, *, excuse_task_head: bool, text_only: bool = False, revision: str | None = None):
        if text_only:
            raise ValueError(f"the adapter at {adapter_dir} does not address the loaded {type(model).__name__}")
        return model

    base = adapter_merge.load_base_for_adapter(
        adapter_dir, base_model, hand_over_loaded, excuse_task_head=False, log=lambda message: None
    )
    peft_model = adapter_merge.apply_adapter(
        adapter_dir, base.model, adapter_processor=None, base_processor=None, log=lambda message: None
    )
    # A merge that must untie the embedding pair would differ from the merged checkpoint the merge stage writes.
    tied = import_module("halo.models.peft_adapters").adapted_tied_embeddings(peft_model)
    if tied:
        raise ValueError(f"the adapter at {adapter_dir} adapts a tied embedding pair ({sorted(tied)}); use merge")
    return peft_model.merge_and_unload()


class HfGenerator:
    """Batched transformers `generate` in bfloat16 on one device, from a Hub id or a local Mistral3 directory.

    With `adapter`, `model` is the base and the LoRA adapter directory is merged into it in memory after loading, so
    generation runs on the same weights a merged checkpoint holds.
    """

    def __init__(
        self,
        model: str,
        temperature: float,
        max_new_tokens: int,
        batch_size: int,
        adapter: Path | None = None,
        template_default_system: bool = False,
        revision: str | None = None,
    ):
        # Require the inference stack only when loading a model.
        torch = import_module("torch")
        transformers = import_module("transformers")

        self._torch, self._transformers = torch, transformers
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._temperature, self._max_new_tokens, self._batch_size = temperature, max_new_tokens, batch_size
        self._template_default_system = template_default_system
        pinned = {} if revision is None else {"revision": revision}
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(model, **pinned)
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = transformers.AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, device_map=self._device, attn_implementation="sdpa", **pinned
        )
        if adapter is not None:
            self._model = merge_adapter(self._model, adapter, model)
        self._model.eval()
        self._eos_ids = self._resolve_eos_ids()
        self._seconds = 0.0
        self._prompt_tokens = self._new_tokens = self._prompts = 0
        self._first_rendering: dict = {}
        if self._device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def __call__(self, prompts: list[list[dict]], seed: int, max_new_tokens: int | None = None) -> list[Completion]:
        torch = self._torch
        limit = max_new_tokens or self._max_new_tokens
        texts = render_prompts(self._tokenizer, prompts, template_default_system=self._template_default_system)
        completions: list[Completion | None] = [None] * len(texts)
        self._transformers.set_seed(seed)
        started = time.monotonic()
        for indices in length_batches(texts, self._batch_size):
            batch = self._tokenizer(
                [texts[index] for index in indices], return_tensors="pt", padding=True, add_special_tokens=False
            )
            self._note_rendering(texts[indices[0]], batch["input_ids"][0][batch["attention_mask"][0].bool()])
            inputs = {name: batch[name].to(self._device) for name in ("input_ids", "attention_mask")}
            with torch.inference_mode():
                output = self._model.generate(
                    **inputs, **sampling_arguments(self._temperature, limit, self._tokenizer.pad_token_id)
                )
            generated = output[:, inputs["input_ids"].shape[1] :].cpu()
            self._prompt_tokens += int(inputs["attention_mask"].sum())
            for index, row in zip(indices, generated, strict=True):
                completions[index] = self._finish(row)
        self._seconds += time.monotonic() - started
        self._prompts += len(texts)
        return completions

    def describe(self) -> dict:
        torch = self._torch
        info = {
            "torch": str(torch.__version__),
            "transformers": str(self._transformers.__version__),
            "device": self._device,
            "dtype": "bfloat16",
            "prompts": self._prompts,
            "prompt_tokens": self._prompt_tokens,
            "new_tokens": self._new_tokens,
            "generate_seconds": round(self._seconds, 1),
            "first_rendered_prompt": self._first_rendering,
        }
        if self._device == "cuda":
            info["gpu"] = torch.cuda.get_device_name(0)
            info["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / MIB)
            info["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / MIB)
        return info

    def _resolve_eos_ids(self) -> set[int]:
        eos = self._model.generation_config.eos_token_id
        if eos is None:
            eos = self._tokenizer.eos_token_id
        return set(eos) if isinstance(eos, list | tuple) else {int(eos)}

    def _finish(self, row) -> Completion:
        kept, truncated = cut_at_stop(row.tolist(), self._eos_ids)
        self._new_tokens += len(kept)
        return Completion(self._tokenizer.decode(kept, skip_special_tokens=True), len(kept), truncated)

    def _note_rendering(self, text: str, ids) -> None:
        if not self._first_rendering:
            self._first_rendering = {"text_head": text[:RENDER_PREVIEW_CHARS], "first_token_ids": ids[:6].tolist()}
