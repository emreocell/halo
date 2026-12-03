import json
from dataclasses import replace

import pytest

from docs_over_priors.natural import cua_overlap
from docs_over_priors.natural.changes import CHANGES


def write_arena(path, api_paths):
    rows = [{"update": {"api_path": api_path, "description": f"update of {api_path}"}} for api_path in api_paths]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_function_paths_come_from_signature_lines():
    assert cua_overlap.function_paths(CHANGES["math.fma"]) == ("math.fma",)
    paths = cua_overlap.function_paths(CHANGES["functools.Placeholder"])
    assert paths == ("functools.partial", "functools.Placeholder")


def test_a_syntax_change_has_no_function_path():
    change = replace(CHANGES["math.fma"], signatures=(r"regular expression syntax: z",))
    assert cua_overlap.function_paths(change) == ()


def test_an_arena_update_of_the_same_function_is_an_overlap(tmp_path):
    updates = cua_overlap.load_updates(write_arena(tmp_path / "arena.jsonl", ["math.fma", "math.fma", "math.sqrt"]))
    overlaps = cua_overlap.find_overlaps(CHANGES, updates)
    assert [(overlap.change, overlap.path, overlap.rows) for overlap in overlaps] == [("math.fma", "math.fma", 2)]
    assert overlaps[0].descriptions == ("update of math.fma",)


def test_the_command_exits_nonzero_on_an_overlap_and_zero_when_clear(tmp_path, capsys):
    clear = write_arena(tmp_path / "clear.jsonl", ["math.sqrt", "numpy.max"])
    assert cua_overlap.main(["--arena", str(clear)]) == 0
    assert "OVERLAP" not in capsys.readouterr().out
    clash = write_arena(tmp_path / "clash.jsonl", ["math.sqrt", "heapq.heappop_max"])
    assert cua_overlap.main(["--arena", str(clash)]) == 1
    assert "OVERLAP" in capsys.readouterr().out
    assert cua_overlap.main(["--arena", str(tmp_path / "missing.jsonl")]) == 2


def test_no_change_reproduces_a_cached_codeupdatearena_update():
    arena = cua_overlap.default_arena_path()
    if not arena.is_file():
        pytest.skip(f"{arena} is not cached")
    assert cua_overlap.find_overlaps(CHANGES, cua_overlap.load_updates(arena)) == []
