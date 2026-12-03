"""Pinned public Parquet data for evaluation-only benchmarks."""

import hashlib
import io
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from importlib import import_module

from docs_over_priors.eval.code_update_arena import ExternalEvalUnavailable


@dataclass(frozen=True)
class TestSplit:
    name: str
    config: str
    revision: str
    license: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return (
            f"https://huggingface.co/datasets/{self.name}/resolve/{self.revision}/"
            f"{self.config}/test-00000-of-00001.parquet"
        )

    def describe(self) -> dict:
        return {**asdict(self), "split": "test", "url": self.url}

    def load(self) -> list[dict]:
        try:
            with urllib.request.urlopen(self.url, timeout=60) as response:
                data = response.read()
        except (urllib.error.URLError, OSError) as error:
            raise ExternalEvalUnavailable(f"cannot download {self.name} test ({type(error).__name__})") from error
        if hashlib.sha256(data).hexdigest() != self.sha256:
            raise ExternalEvalUnavailable(f"{self.name} test at {self.revision} failed its SHA-256 check")
        rows = import_module("pyarrow.parquet").read_table(io.BytesIO(data)).to_pylist()
        if len(rows) != self.size:
            raise ValueError(f"expected {self.size} {self.name} test rows, got {len(rows)}")
        return rows
