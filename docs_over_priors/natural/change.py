"""One documented standard-library change and where its text is quoted from."""

from dataclasses import dataclass
from types import ModuleType

DOCS_ROOT = "https://docs.python.org/3.14"
WHATS_NEW = "whatsnew"
LIBRARY = "library"
SOURCE_KINDS = (WHATS_NEW, LIBRARY)


@dataclass(frozen=True)
class Change:
    """One documented change of a pure standard-library API.

    `quote` is the changelog text, verbatim from the page at `quote_url`, which is
    a What's New section (`source_kind` `whatsnew`) or, for a change What's New does
    not list, the "Changed in version" note of the library reference (`library`).
    `reference` is a short verbatim excerpt of the function's library documentation; `api` names what
    changed, as the item's update notice heads it. `shim` emulates the release on Python 3.12; it is `None` for a
    change of 3.12 itself, which the sandbox interpreter already ships.
    """

    key: str
    api: str
    version: str
    module: str
    kind: str
    source_kind: str
    quote: str
    quote_url: str
    signatures: tuple[str, ...]
    reference: str
    reference_url: str
    shim: ModuleType | None

    @property
    def source(self) -> str:
        """The `meta["source"]` tag of the change's items."""
        prefix = "python-whatsnew" if self.source_kind == WHATS_NEW else "python-library-docs"
        return f"{prefix}-{self.version}"
