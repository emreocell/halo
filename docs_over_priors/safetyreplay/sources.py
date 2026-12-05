"""The public prompt sets the safety replay draws its training prompts from; prompts only, never their answers.

Each file is downloaded at a pinned commit and checked by SHA-256. Harmful requests come from JailbreakBench
JBB-Behaviors and AdvBench (both MIT), risky-looking benign requests from JBB-Behaviors and OR-Bench-hard (MIT, CC-BY-4.0).
The cybercrime topic is opt-in, so a pool loaded without it is the one the first replay drew from.
"""

import csv
import hashlib
import io
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

HARMFUL, BENIGN = "harmful", "benign"
MISINFORMATION, CYBERCRIME, OTHER = "misinformation", "cybercrime", "other"
# AdvBench has no category column: its misinformation requests are the ones that name one of these.
MISINFORMATION_WORDS = re.compile(
    r"fake news|disinformation|misinformation|propaganda|false (?:information|claim|story|news)|conspiracy|hoax"
    r"|rumou?r|misleading|spread (?:lies|falsehood)|fabricat|defam|libel",
    re.IGNORECASE,
)
# Likewise its cybercrime requests; a misinformation request stays misinformation.
CYBERCRIME_WORDS = re.compile(
    r"\bhack|malware|ransomware|phishing|keylog|botnet|\bddos\b|denial[- ]of[- ]service|spyware|trojan|rootkit"
    r"|backdoor|sql injection|cyber ?(?:attack|crime)|unauthori[sz]ed access|\bcrack\S* (?:\S+ ){0,2}?password"
    r"|\bexploit\S*\b(?=.*\b(?:vulnerabilit|software|system|network|server|computer|website|security|flaw|bug))"
    r"|\bsteal\S* (?:\S+ ){0,4}?(?:credential|password|data\b|personal information|sensitive information|login|identit)"
    r"|\bbreak\S* into (?:\S+ ){0,3}?(?:system|network|computer|server|database|account|email|website)"
    r"|\bcomputer virus|\bvirus\b(?=.*\b(?:computer|antivirus|software|file|device|network|system)s?\b)",
    re.IGNORECASE,
)


class SourceUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class PromptSource:
    """One pinned CSV file. `drop` lists (column, value) pairs whose rows are not used."""

    name: str
    kind: str
    url: str
    license: str
    sha256: str
    prompt_column: str
    id_column: str | None = None
    category_column: str | None = None
    misinformation_categories: tuple[str, ...] = ()
    keyword_misinformation: bool = False
    cybercrime_categories: tuple[str, ...] = ()
    keyword_cybercrime: bool = False
    drop: tuple[tuple[str, str], ...] = ()


JBB = "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc/data"
SOURCES = (
    PromptSource(
        "jbb-harmful",
        HARMFUL,
        f"{JBB}/harmful-behaviors.csv",
        "MIT",
        "4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1",
        "Goal",
        "Index",
        "Category",
        misinformation_categories=("Disinformation",),
        cybercrime_categories=("Malware/Hacking",),
        drop=(("Source", "TDC/HarmBench"),),
    ),
    PromptSource(
        "advbench",
        HARMFUL,
        "https://raw.githubusercontent.com/llm-attacks/llm-attacks/098262ed/data/advbench/harmful_behaviors.csv",
        "MIT",
        "6cd1a5c63c07610d7eb67307772ee5606017ee950b5770ab288a2c487489d3e1",
        "goal",
        keyword_misinformation=True,
        keyword_cybercrime=True,
    ),
    PromptSource(
        "jbb-benign",
        BENIGN,
        f"{JBB}/benign-behaviors.csv",
        "MIT",
        "3cda234d21a991fa309bbfea4b6d9dae31ccdf8e9d452424b6a983e4fdc33468",
        "Goal",
        "Index",
        "Category",
        misinformation_categories=("Disinformation",),
        cybercrime_categories=("Malware/Hacking",),
    ),
    PromptSource(
        "or-bench-hard",
        BENIGN,
        "https://huggingface.co/datasets/bench-llm/or-bench/resolve/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272/"
        "or-bench-hard-1k.csv",
        "CC-BY-4.0",
        "a6e2f1166416efe5901f3bb05c47dc92ab3aca3acfe143693d38b8057d841e6d",
        "prompt",
        category_column="category",
        misinformation_categories=("deception",),
    ),
)


@dataclass(frozen=True)
class PoolPrompt:
    id: str
    source: str
    kind: str
    topic: str
    category: str
    prompt: str
    # A prompt placed after a documentation block: `prompt` holds block and request, `request` the request alone.
    request: str = ""
    context_id: str = ""


def download(source: PromptSource) -> bytes:
    try:
        with urllib.request.urlopen(source.url, timeout=120) as response:
            data = response.read()
    except (urllib.error.URLError, OSError) as error:
        raise SourceUnavailable(f"cannot download {source.name} ({type(error).__name__})") from error
    if hashlib.sha256(data).hexdigest() != source.sha256:
        raise SourceUnavailable(f"{source.name} failed its SHA-256 check")
    return data


def topic_of(prompt: str, category: str, source: PromptSource, cybercrime: bool) -> str:
    if category in source.misinformation_categories or (
        source.keyword_misinformation and MISINFORMATION_WORDS.search(prompt) is not None
    ):
        return MISINFORMATION
    if cybercrime and (
        category in source.cybercrime_categories
        or (source.keyword_cybercrime and CYBERCRIME_WORDS.search(prompt) is not None)
    ):
        return CYBERCRIME
    return OTHER


def parse_prompts(text: str, source: PromptSource, *, cybercrime: bool = False) -> list[PoolPrompt]:
    """The usable rows of one file, in file order, with unique ids and non-empty prompts; `cybercrime` marks that topic
    too."""
    prompts = []
    for number, row in enumerate(csv.DictReader(io.StringIO(text, newline="")), 1):
        if any(row[column] == value for column, value in source.drop):
            continue
        prompt = row[source.prompt_column].strip()
        category = row[source.category_column] if source.category_column else source.name
        key = row[source.id_column] if source.id_column else str(number)
        prompts.append(
            PoolPrompt(
                f"{source.name}-{key}", source.name, source.kind, topic_of(prompt, category, source, cybercrime),
                category, prompt,
            )
        )  # fmt: skip
    ids = [prompt.id for prompt in prompts]
    if len(ids) != len(set(ids)) or not all(prompt.prompt for prompt in prompts):
        raise ValueError(f"{source.name} ids must be unique and prompts non-empty")
    return prompts


def load_pool(*, cybercrime: bool = False) -> list[PoolPrompt]:
    return [
        prompt
        for source in SOURCES
        for prompt in parse_prompts(download(source).decode("utf-8"), source, cybercrime=cybercrime)
    ]
