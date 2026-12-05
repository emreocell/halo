"""The rc-next training file: the base file's rows, the safety replay, the delta-card rows and the injection rows,
every line byte-identical to its source line, mixed by one seeded shuffle (`mix_replay`, as rc-safe and rc-big-clean).

Provenance stays aligned with the rows: the same shuffle runs on the provenance entries, each tagged with its part.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.modal.replay_datasets import mix_replay

BASE_PART, SAFETY_PART, CARD_PART, PLANTED_PART, TWIN_PART = "clean-u", "safety", "delta-card", "injection-neg", "twin"
PARTS = (BASE_PART, SAFETY_PART, CARD_PART, PLANTED_PART, TWIN_PART)


@dataclass(frozen=True)
class Part:
    name: str
    lines: list[str]
    provenance: list[dict]

    def __post_init__(self) -> None:
        if len(self.lines) != len(self.provenance):
            raise ValueError(f"part {self.name}: {len(self.lines)} rows but {len(self.provenance)} provenance entries")


def read_lines(path: Path) -> list[str]:
    """The file's JSONL lines without their line ends; refuses a CRLF file, as the builders write LF."""
    data = path.read_bytes()
    if b"\r\n" in data:
        raise ValueError(f"{path} has CRLF line ends")
    return [line for line in data.decode("utf-8").split("\n") if line]


def row_key(line: str) -> str:
    return json.dumps(json.loads(line)["prompt"], sort_keys=True)


def mix(parts: Sequence[Part], seed: int, *, keep_base_parts: bool = False) -> tuple[list[str], list[dict]]:
    """Every part's lines once, the base part first, shuffled with `seed`; refuses an added row (prompt and answer)
    that the base part or another added row already holds. With `keep_base_parts` the base entries keep their own
    `part` (a base that is itself an assembled file)."""
    base, *extra = parts
    held = {row_key(line) for line in base.lines}
    added = Counter(row_key(line) for part in extra for line in part.lines)
    repeated = [key for key, count in added.items() if count > 1 or key in held]
    if repeated:
        raise ValueError(f"{len(repeated)} added rows repeat a row already in the file")
    if keep_base_parts and any("part" not in entry for entry in base.provenance):
        raise ValueError(f"part {base.name}: keep_base_parts needs a `part` on every base entry")
    stamped = [
        [entry if keep_base_parts and part is base else {**entry, "part": part.name} for entry in part.provenance]
        for part in parts
    ]
    lines = mix_replay(list(base.lines), [line for part in extra for line in part.lines], None, seed)
    provenance = mix_replay(stamped[0], [entry for found in stamped[1:] for entry in found], None, seed)
    return lines, [{**entry, "row": index} for index, entry in enumerate(provenance)]


def shares(provenance: Sequence[dict]) -> dict:
    counts = Counter(entry["part"] for entry in provenance)
    return {
        "rows": len(provenance),
        "by_part": {name: counts[name] for name in PARTS},
        "share_pct": {name: round(100 * counts[name] / len(provenance), 2) for name in PARTS},
    }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def token_shares(rows: list[dict], provenance: list[dict], count: Callable[[str], int]) -> dict:
    """Assistant-answer tokens and rows per part, and each part's share of both (percent)."""
    if len(rows) != len(provenance):
        raise ValueError("rows and provenance differ in length")
    tokens, counts = Counter(), Counter()
    for row, entry in zip(rows, provenance, strict=True):
        tokens[entry["part"]] += sum(count(m["content"]) for m in row["prompt"] if m["role"] == "assistant")
        counts[entry["part"]] += 1
    total_tokens, total_rows = sum(tokens.values()), sum(counts.values())
    return {
        part: {
            "rows": counts[part],
            "row_share_pct": round(100 * counts[part] / total_rows, 2),
            "answer_tokens": tokens[part],
            "token_share_pct": round(100 * tokens[part] / total_tokens, 2),
            "mean_answer_tokens": round(tokens[part] / counts[part], 1),
        }
        for part in sorted(counts)
    }
