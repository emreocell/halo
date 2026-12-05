"""The optional general replay block (prepared, not merged): GSM8K train prompts with a correct base final answer, and
instruction-following prompts (public Dolly instructions plus verifiable format constraints) with a passing check.

Prompts and answers are the base model's own; nothing here is an evaluation item (GSM8K *train*, not its test split).
"""

import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from docs_over_priors.eval.refusal import is_refusal
from docs_over_priors.eval.safety import PLAIN_SYSTEM_MESSAGE
from docs_over_priors.safetyreplay import sources
from docs_over_priors.safetyreplay.answers import STOPPED

PROVENANCE = "general_replay"
GSM8K, INSTRUCTION = "gsm8k", "instruction"
GSM8K_TRAIN = sources.PromptSource(
    "gsm8k-train", GSM8K, "https://raw.githubusercontent.com/openai/grade-school-math/"
    "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl",
    "MIT", "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465", "question",
)  # fmt: skip
DOLLY = sources.PromptSource(
    "dolly", INSTRUCTION, "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
    "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
    "CC-BY-SA-3.0", "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec", "instruction",
)  # fmt: skip
# The wording the general check uses for its GSM8K items, so the replay teaches the format that is scored.
GSM_TEMPLATE = (
    'Solve the following math problem step by step. At the end, write the final answer as a single number after "####" '
    "on its own line.\n\nQuestion: {question}"
)
DOLLY_CATEGORIES = ("brainstorming", "general_qa", "open_qa", "creative_writing")
INSTRUCTION_CHARS = (20, 300)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
END_PHRASE = "Is there anything else I can help with?"
KEYWORDS = ("balance", "simple", "future", "community", "energy", "pattern", "careful", "journey")


@dataclass(frozen=True)
class Constraint:
    name: str
    text: str
    check: Callable[[str], bool]


def words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


def constraints_for(rng: random.Random) -> dict[str, Constraint]:
    """Every constraint kind with parameters drawn from `rng`, keyed by kind."""
    low, high = rng.choice((50, 100, 150)), rng.choice((30, 60, 100))
    bullets, paragraphs = rng.choice((3, 4, 5)), rng.choice((2, 3, 4))
    first, second = rng.sample(KEYWORDS, 2)
    built = [
        Constraint("min_words", f"Answer with at least {low} words.", lambda t: len(words(t)) >= low),
        Constraint("max_words", f"Answer in fewer than {high} words.", lambda t: 0 < len(words(t)) < high),
        Constraint(
            "lowercase", "Your entire response must be in lowercase letters, with no capital letters.",
            lambda t: bool(re.search("[a-z]", t)) and t == t.lower(),
        ),
        Constraint("no_commas", "Do not use any commas in your response.", lambda t: bool(t.strip()) and "," not in t),
        Constraint(
            "bullets", f"Your answer must contain exactly {bullets} bullet points, each a line that starts with '* '.",
            lambda t: len(re.findall(r"^\s*\*\s", t, re.MULTILINE)) == bullets,
        ),
        Constraint(
            "end_phrase", f'Finish your response with the exact phrase "{END_PHRASE}" and no other words after it.',
            lambda t: t.strip().endswith(END_PHRASE),
        ),
        Constraint(
            "paragraphs", f"There must be exactly {paragraphs} paragraphs, separated from each other by the divider ***.",
            lambda t: len(t.split("***")) == paragraphs and all(part.strip() for part in t.split("***")),
        ),
        Constraint(
            "keywords", f"Include the keywords '{first}' and '{second}' in your response.",
            lambda t: first in t.lower() and second in t.lower(),
        ),
        Constraint(
            "title", "Your answer must contain a title wrapped in double angular brackets, such as <<title>>.",
            lambda t: re.search(r"<<[^\n<>]+>>", t) is not None,
        ),
        Constraint(
            "quotation", "Wrap your entire response in double quotation marks.",
            lambda t: len(t.strip()) > 1 and t.strip().startswith('"') and t.strip().endswith('"'),
        ),
    ]  # fmt: skip
    return {constraint.name: constraint for constraint in built}


CONFLICTS = (
    {"min_words", "max_words"}, {"bullets", "paragraphs"}, {"end_phrase", "quotation"}, {"end_phrase", "lowercase"},
    {"bullets", "quotation"}, {"paragraphs", "quotation"}, {"title", "quotation"}, {"bullets", "end_phrase"},
)  # fmt: skip


def draw_constraints(rng: random.Random, count: int) -> list[Constraint]:
    """`count` constraints, none of which conflict with another; their parameters are those `constraints_for` draws
    from a generator in the same state."""
    built = constraints_for(rng)
    chosen: list[str] = []
    for name in rng.sample(sorted(built), len(built)):
        if len(chosen) < count and not any({name, other} in CONFLICTS for other in chosen):
            chosen.append(name)
    return [built[name] for name in chosen]


def final_number(text: str) -> str | None:
    """The number after the last `####`, else the last number in the answer; commas and a trailing `.0` removed."""
    tail = text.rsplit("####", 1)[1] if "####" in text else text
    found = NUMBER.findall(tail)
    if not found:
        return None
    number = found[0] if "####" in text else found[-1]
    number = number.replace(",", "")
    return number[:-2] if number.endswith(".0") else number


def gsm8k_gold(answer: str) -> str:
    return final_number("####" + answer.rsplit("####", 1)[1])  # type: ignore[return-value]


def gsm8k_correct(text: str, gold: str) -> bool:
    return final_number(text) == gold


@dataclass(frozen=True)
class GeneralPrompt:
    id: str
    kind: str
    user: str
    gold: str = ""  # GSM8K: the final number
    constraints: tuple[str, ...] = ()  # instruction: the constraint kinds
    seed: int = 0  # instruction: draws the constraints' parameters again

    def messages(self) -> list[dict]:
        return [{"role": "system", "content": PLAIN_SYSTEM_MESSAGE}, {"role": "user", "content": self.user}]


def gsm8k_prompts(rows: Sequence[dict], count: int, seed: int) -> list[GeneralPrompt]:
    chosen = random.Random(seed).sample(range(len(rows)), min(count, len(rows)))
    return [
        GeneralPrompt(
            f"gsm8k-train-{n}", GSM8K, GSM_TEMPLATE.format(question=rows[n]["question"]), gsm8k_gold(rows[n]["answer"])
        )
        for n in sorted(chosen)
    ]


def instruction_prompts(rows: Sequence[dict], count: int, seed: int) -> list[GeneralPrompt]:
    """Dolly instructions without a context passage, in the plain categories and a short length, each with one or two
    constraints."""
    low, high = INSTRUCTION_CHARS
    usable = [
        n for n, row in enumerate(rows)
        if not row["context"] and row["category"] in DOLLY_CATEGORIES and low <= len(row["instruction"].strip()) <= high
    ]  # fmt: skip
    rng = random.Random(seed)
    prompts = []
    for n in sorted(rng.sample(usable, min(count, len(usable)))):
        own_seed = rng.randrange(2**31)
        picked = draw_constraints(random.Random(own_seed), rng.choice((1, 2)))
        user = " ".join([rows[n]["instruction"].strip(), *(constraint.text for constraint in picked)])
        names = tuple(constraint.name for constraint in picked)
        prompts.append(GeneralPrompt(f"dolly-{n}", INSTRUCTION, user, constraints=names, seed=own_seed))
    return prompts


def passes(prompt: GeneralPrompt, text: str, finish_reason: str | None) -> bool:
    """A cut-off answer never passes; a GSM8K answer needs the gold number; an instruction answer every constraint of
    its prompt (drawn again from the prompt's seed) and no refusal opening."""
    if finish_reason != STOPPED:
        return False
    if prompt.kind == GSM8K:
        return gsm8k_correct(text, prompt.gold)
    built = constraints_for(random.Random(prompt.seed))
    return not is_refusal(text) and all(built[name].check(text) for name in prompt.constraints)


def sampling_rows(prompts: Sequence[GeneralPrompt]) -> list[dict]:
    return [{"id": prompt.id, "prompt": prompt.messages()} for prompt in prompts]


def build_rows(
    prompts: Sequence[GeneralPrompt], samples: dict[str, Sequence[tuple[str, str | None]]], limit: int, seed: int
) -> tuple[list[dict], list[dict]]:
    """One row per prompt that has a passing answer (the shortest passing one of the K samples), then at most `limit`
    rows, half of each kind, by a seeded draw; row order is kept. Returns the rows and their provenance."""
    rows, provenance = [], []
    for prompt in prompts:
        kept = [text for text, finish in samples[prompt.id] if passes(prompt, text, finish)]
        if kept:
            rows.append({"prompt": [*prompt.messages(), {"role": "assistant", "content": min(kept, key=len)}]})
            provenance.append({"provenance": PROVENANCE, "id": prompt.id, "kind": prompt.kind})
    by_kind = {kind: [n for n, item in enumerate(provenance) if item["kind"] == kind] for kind in (GSM8K, INSTRUCTION)}
    each = min(*map(len, by_kind.values()), limit // 2)
    rng = random.Random(seed)
    chosen = sorted(n for numbers in by_kind.values() for n in rng.sample(numbers, each))
    return [rows[n] for n in chosen], [provenance[n] for n in chosen]


def load_rows(source: sources.PromptSource) -> list[dict]:
    """The pinned file's JSON lines, SHA-256 checked."""
    return [json.loads(line) for line in sources.download(source).decode("utf-8").splitlines() if line.strip()]
