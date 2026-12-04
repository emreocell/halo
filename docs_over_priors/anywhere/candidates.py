"""The candidate manifest of the pre-registered plan: which training files exist, their hashes and where their results go.

A candidate is a training file with a name, an optional training seed and a role: `candidate` (selectable), `control`
(trained and evaluated, never selected) or `reference` (already trained; its completions are listed in `results`).
An adapter candidate names a LoRA adapter folder (`adapter`) instead: it is evaluated as it is, never trained.
`verify_manifest` refuses a file that is missing, changed, not JSON Lines of prompt rows, or of another length.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from docs_over_priors.modal.experiment_workspace import MAX_NAME_LENGTH, NAME_PATTERN, file_digest

MANIFEST_VERSION = 1
CANDIDATE, CONTROL, REFERENCE = "candidate", "control", "reference"
ROLES = (CANDIDATE, CONTROL, REFERENCE)
BASE_NAME = "base"
ADAPTER_CONFIG, ADAPTER_WEIGHTS = "adapter_config.json", "adapter_model.safetensors"
TRAINING_FIELDS = ("path", "rows", "teacher_share")


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class Completions:
    """Evaluator completion files of one model: the final-flags pass and the side-effect pass (each may span files)."""

    final: tuple[Path, ...]
    side_effects: tuple[Path, ...]


@dataclass(frozen=True)
class Candidate:
    name: str
    label: str
    role: str
    path: Path | None
    sha256: str
    rows: int | None
    teacher_share: float | None
    description: str
    seed: int | None
    results: Completions | None
    adapter: Path | None = None

    @property
    def overrides(self) -> tuple[str, ...]:
        return () if self.seed is None else (f"seed={self.seed}",)

    @property
    def needs_training(self) -> bool:
        return self.role != REFERENCE


@dataclass(frozen=True)
class Manifest:
    path: Path
    base: Completions
    candidates: tuple[Candidate, ...]

    def select(self, names: list[str] | None) -> list[Candidate]:
        """The trainable candidates, in manifest order, or only those named by slug or label (case-insensitive)."""
        trainable = [candidate for candidate in self.candidates if candidate.needs_training]
        if not names:
            return trainable
        wanted = {name.casefold() for name in names}
        known = {key.casefold() for candidate in self.candidates for key in (candidate.name, candidate.label)}
        if unknown := sorted(wanted - known):
            raise ManifestError(f"--only names no candidate: {unknown}")
        chosen = [c for c in trainable if {c.name.casefold(), c.label.casefold()} & wanted]
        if not chosen:
            raise ManifestError(f"--only names only already-trained references: {sorted(wanted)}")
        return chosen

    def reference(self, name: str | None = None) -> Candidate:
        """The submitted model (role `reference`), or the candidate named by slug or label that a round compares to."""
        if name is None:
            return next(candidate for candidate in self.candidates if candidate.role == REFERENCE)
        for candidate in self.candidates:
            if name.casefold() in (candidate.name.casefold(), candidate.label.casefold()):
                return candidate
        raise ManifestError(f"--reference names no candidate: {name!r}")


def _paths(value: object, where: str) -> tuple[Path, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise ManifestError(f"{where} must be a non-empty list of paths")
    return tuple(Path(item) for item in value)


def _completions(value: object, where: str) -> Completions:
    if not isinstance(value, dict) or set(value) != {"eval", "side_effects"}:
        raise ManifestError(f"{where} needs exactly `eval` and `side_effects` lists")
    return Completions(_paths(value["eval"], f"{where}.eval"), _paths(value["side_effects"], f"{where}.side_effects"))


def _candidate(entry: object) -> Candidate:
    if not isinstance(entry, dict):
        raise ManifestError("every candidate must be an object")
    adapter = "adapter" in entry
    required = ("name", "label", "role", "sha256", "description", *(("adapter",) if adapter else TRAINING_FIELDS))
    if missing := [key for key in required if key not in entry]:
        raise ManifestError(f"candidate {entry.get('name', '?')!r} lacks {missing}")
    name = entry["name"]
    if adapter and (
        extra := [key for key in TRAINING_FIELDS if key in entry] + ["seed"] * (entry.get("seed") is not None)
    ):
        raise ManifestError(f"{name}: an adapter candidate is evaluated, not trained; drop {extra}")
    if adapter and entry["role"] == REFERENCE:
        raise ManifestError(f"{name}: a reference lists its stored results, not an adapter")
    if len(name) > MAX_NAME_LENGTH or not NAME_PATTERN.fullmatch(name) or name == BASE_NAME:
        raise ManifestError(f"candidate name {name!r} must be a lowercase slug (not {BASE_NAME!r})")
    if entry["role"] not in ROLES:
        raise ManifestError(f"{name}: role must be one of {ROLES}")
    seed = entry.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0):
        raise ManifestError(f"{name}: seed must be a non-negative integer or null")
    reference = entry["role"] == REFERENCE
    if reference != ("results" in entry):
        raise ManifestError(f"{name}: only a reference lists `results`, and a reference must")
    share = entry.get("teacher_share")
    if not adapter and (
        not isinstance(share, int | float) or not 0 <= share <= 1 or not isinstance(entry["rows"], int)
    ):
        raise ManifestError(f"{name}: rows must be an integer and teacher_share a fraction")
    return Candidate(
        name=name,
        label=entry["label"],
        role=entry["role"],
        path=None if adapter else Path(entry["path"]),
        sha256=entry["sha256"],
        rows=entry.get("rows"),
        teacher_share=None if adapter else float(share),
        description=entry["description"],
        seed=seed,
        results=_completions(entry["results"], f"{name}.results") if reference else None,
        adapter=Path(entry["adapter"]) if adapter else None,
    )


def load_manifest(path: Path) -> Manifest:
    """Parse the manifest file; raises ManifestError for a malformed one. Files are checked by `verify_manifest`."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(f"cannot read manifest {path}: {error}") from None
    if (
        not isinstance(raw, dict)
        or raw.get("version") != MANIFEST_VERSION
        or not isinstance(raw.get("candidates"), list)
    ):
        raise ManifestError(f"{path} is not a version {MANIFEST_VERSION} candidate manifest")
    candidates = tuple(_candidate(entry) for entry in raw["candidates"])
    for field in ("name", "label"):
        values = [getattr(candidate, field).casefold() for candidate in candidates]
        if len(set(values)) != len(values):
            raise ManifestError(f"candidate {field}s must be distinct")
    if sum(candidate.role == REFERENCE for candidate in candidates) != 1:
        raise ManifestError("the manifest needs exactly one reference candidate (the submitted model)")
    return Manifest(path, _completions(raw.get("base"), "base"), candidates)


def parse_training_file(path: Path) -> int:
    """Row count of a JSON Lines file whose every row has a `prompt` message list; raises ManifestError otherwise."""
    rows = 0
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ManifestError(f"{path.name} line {number} is not JSON") from None
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), list):
                raise ManifestError(f"{path.name} line {number} has no `prompt` message list")
            rows += 1
    return rows


def verify_manifest(manifest: Manifest, candidates: list[Candidate] | None = None) -> None:
    """Check each training file (all trainable candidates by default) against the hash and row count it was listed with,
    and each adapter folder's weights against their hash."""
    for candidate in manifest.candidates if candidates is None else candidates:
        if candidate.adapter is not None:
            _verify_adapter(candidate)
            continue
        if not candidate.path.is_file():
            raise ManifestError(f"{candidate.name}: training file {candidate.path} does not exist")
        if (actual := file_digest(candidate.path)) != candidate.sha256:
            raise ManifestError(
                f"{candidate.name}: {candidate.path.name} has sha256 {actual}, the manifest says {candidate.sha256}"
            )
        if (rows := parse_training_file(candidate.path)) != candidate.rows:
            raise ManifestError(
                f"{candidate.name}: {candidate.path.name} has {rows} rows, the manifest says {candidate.rows}"
            )


def _verify_adapter(candidate: Candidate) -> None:
    missing = [name for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS) if not (candidate.adapter / name).is_file()]
    if missing:
        raise ManifestError(f"{candidate.name}: adapter folder {candidate.adapter} lacks {missing}")
    if (actual := file_digest(candidate.adapter / ADAPTER_WEIGHTS)) != candidate.sha256:
        raise ManifestError(
            f"{candidate.name}: {ADAPTER_WEIGHTS} has sha256 {actual}, the manifest says {candidate.sha256}"
        )


def result_files(manifest: Manifest) -> list[Path]:
    """Every already-existing completions file the manifest points at (base and references)."""
    files = [*manifest.base.final, *manifest.base.side_effects]
    for candidate in manifest.candidates:
        if candidate.results is not None:
            files += [*candidate.results.final, *candidate.results.side_effects]
    return files
