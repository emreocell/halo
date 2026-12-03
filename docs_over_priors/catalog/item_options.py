"""Opt-in item features: distractor changes, the release-notes documentation and multi-step tasks.

The default options leave every generated item exactly as it was before the features existed.
"""

from dataclasses import dataclass

RELEASE_NOTES = "release_notes"
DOC_STYLE_CHOICES = (RELEASE_NOTES,)
MAX_DISTRACTOR_CHANGES = 3


@dataclass(frozen=True)
class ItemOptions:
    """`distractor_changes` documented changes the task never exercises, `doc_style` an empty string (the seeded
    per-entry style) or `release_notes`, and `multi_step` wraps the documented call in ordinary follow-up steps."""

    distractor_changes: int = 0
    doc_style: str = ""
    multi_step: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.distractor_changes <= MAX_DISTRACTOR_CHANGES:
            raise ValueError(f"distractor_changes must be between 0 and {MAX_DISTRACTOR_CHANGES}")
        if self.doc_style not in ("", *DOC_STYLE_CHOICES):
            raise ValueError(f"unknown doc style {self.doc_style!r}; expected one of {DOC_STYLE_CHOICES}")

    @property
    def is_default(self) -> bool:
        return self == DEFAULT_OPTIONS

    def id_suffix(self) -> str:
        """The row-id suffix that keeps featured items apart from default ones built from the same seeds."""
        parts = [f"x{self.distractor_changes}"] if self.distractor_changes else []
        parts += ["rn"] if self.doc_style == RELEASE_NOTES else []
        parts += ["ms"] if self.multi_step else []
        return "".join(f"-{part}" for part in parts)

    def meta(self) -> dict:
        return {
            "distractor_changes": self.distractor_changes,
            "doc_style": self.doc_style or "seeded",
            "multi_step": self.multi_step,
        }


DEFAULT_OPTIONS = ItemOptions()
