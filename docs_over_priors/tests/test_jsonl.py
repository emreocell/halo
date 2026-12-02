import hashlib
import json

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.eval import code_update_arena


def test_writer_preserves_ascii_escaping_key_order_and_lf(tmp_path):
    path = tmp_path / "artifacts" / "rows.jsonl"
    rows = [{"z": "\N{LATIN SMALL LETTER E WITH ACUTE}", "a": "\n"}, {"a": 2}]
    write_jsonl(path, iter(rows))
    assert path.read_bytes() == b'{"z": "\\u00e9", "a": "\\n"}\n{"a": 2}\n'
    assert read_jsonl(path) == rows


def test_reader_preserves_legacy_line_boundaries(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'\r\n{"id": 1}\r{"id": 2}\r\n')
    assert read_jsonl(path) == read_jsonl(path, splitlines=True) == [{"id": 1}, {"id": 2}]

    path.write_bytes('{"id": 1}\u2028{"id": 2}'.encode())
    assert read_jsonl(path, splitlines=True) == [{"id": 1}, {"id": 2}]
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(path)

    path.write_bytes('{"text": "a\u2028b"}'.encode())
    assert read_jsonl(path) == [{"text": "a\u2028b"}]
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(path, splitlines=True)


def test_arena_hash_covers_original_dataset_bytes(tmp_path):
    row = dict.fromkeys(code_update_arena.REQUIRED_ROW_FIELDS, "")
    row["update"] = dict.fromkeys(code_update_arena.REQUIRED_UPDATE_FIELDS, "")
    raw = b"\r\n" + json.dumps(row).encode() + b"\r\n\r\n"
    path = tmp_path / "arena.jsonl"
    path.write_bytes(raw)

    options = code_update_arena.Options(path, tmp_path, 0, 1)
    assert code_update_arena.load_rows(options) == ([row], hashlib.sha256(raw).hexdigest())
