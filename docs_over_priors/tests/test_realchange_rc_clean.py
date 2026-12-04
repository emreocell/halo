"""rc-big-clean: drop lists, byte-identical rows, rc-safe's safety mix and the manifest snippet (local files only)."""

import json
import random
from pathlib import Path

import pytest

from docs_over_priors.anywhere.candidates import load_manifest
from docs_over_priors.realchange import rc_clean
from docs_over_priors.safetyreplay.prompts import SELECTION_SEED


def line(user: str, answer: str = "x = 1", *, raw_unicode: bool = False) -> str:
    row = {
        "prompt": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]
    }
    return json.dumps(row, ensure_ascii=not raw_unicode)


def entry(row: int, source: str, item: str | None = None, library: str | None = None) -> dict:
    return {"source": source, "library": library, "teacher": "t", "item": item, "comment": "short", "row": row}


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(text + "\n" for text in lines), encoding="utf-8", newline="\n")


def test_drop_reasons_joins_row_and_item_lists_in_reason_order():
    provenance = [
        entry(0, "b-rft"),
        entry(1, "mass", "deg"),
        entry(2, "mass", "deg"),
        entry(3, "mass", "sniff"),
        entry(4, "scale-stdlib", "ok"),
    ]
    reasons = rc_clean.drop_reasons(
        provenance, cua_rows=[0], degenerate_items=["deg", "absent"], sniff_items=["sniff"], hedged_rows=[2, 4]
    )
    assert reasons == {
        0: [rc_clean.CUA_FUNCTION],
        1: [rc_clean.DEGENERATE_ITEM],
        2: [rc_clean.DEGENERATE_ITEM, rc_clean.HEDGED],
        3: [rc_clean.VERSION_SNIFF_ITEM],
        4: [rc_clean.HEDGED],
    }
    summary = rc_clean.drop_summary(reasons, provenance)
    assert summary["dropped_rows"] == 5
    assert summary["flagged"] == {"cua_function": 1, "degenerate_item": 2, "version_sniff_item": 1, "hedged": 2}
    assert summary["only_this_reason"]["degenerate_item"] == 1
    assert summary["overlaps"] == {"degenerate_item+hedged": 1}


def test_drop_reasons_never_matches_rows_without_an_item_and_refuses_rows_outside_the_file():
    provenance = [entry(0, "b-rft"), entry(1, "replay")]
    assert rc_clean.drop_reasons(provenance, cua_rows=[], degenerate_items=[None], sniff_items=[]) == {}
    with pytest.raises(ValueError, match="outside the file"):
        rc_clean.drop_reasons(provenance, cua_rows=[2], degenerate_items=[], sniff_items=[])


def test_keep_rows_keeps_order_and_maps_each_row_to_its_source_index():
    lines = ["a", "b", "c", "d"]
    provenance = [entry(n, "b-rft") for n in range(4)]
    kept, kept_provenance = rc_clean.keep_rows(lines, provenance, {1, 2})
    assert kept == ["a", "d"]
    assert [(p["row"], p["rc_big_row"]) for p in kept_provenance] == [(0, 0), (1, 3)]
    with pytest.raises(ValueError, match="provenance entries"):
        rc_clean.keep_rows(lines, provenance[:3], ())


def test_mix_safety_is_rc_safes_shuffle_and_keeps_provenance_aligned():
    base = [line(f"task {n}") for n in range(30)]
    base_provenance = [{**entry(n, "b-rft"), "rc_big_row": n} for n in range(30)]
    safety = [line(f"request {n}", "no") for n in range(7)]
    safety_entries = [
        {"id": f"s{n}", "source": "advbench", "kind": "harmful", "topic": "other", "variant": "dop"} for n in range(7)
    ]
    mixed, provenance = rc_clean.mix_safety(base, base_provenance, safety, safety_entries)
    expected = [*base, *safety]
    random.Random(SELECTION_SEED).shuffle(expected)
    assert mixed == expected
    for number, (text, stamp) in enumerate(zip(mixed, provenance, strict=True)):
        assert stamp["row"] == number
        source = (
            safety[stamp["safety_row"]] if stamp["source"] == rc_clean.SAFETY_SOURCE else base[stamp["rc_big_row"]]
        )
        assert text == source


def test_mix_safety_refuses_a_replay_row_the_base_already_holds():
    base = [line("task")]
    with pytest.raises(ValueError, match="already one of the base rows"):
        rc_clean.mix_safety(
            base,
            [entry(0, "b-rft")],
            [line("task")],
            [{"id": "s", "source": "a", "kind": "k", "topic": "t", "variant": "v"}],
        )


@pytest.mark.parametrize("text", ["a\r\n", "a", "a\n\nb\n"])
def test_read_lines_refuses_files_it_could_not_copy_byte_for_byte(tmp_path, text):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(text.encode())
    with pytest.raises(ValueError):
        rc_clean.read_lines(path)


def test_summarize_counts_teacher_plus_real_and_safety_shares():
    provenance = [
        entry(0, "b-rft"),
        entry(1, "b-teacher"),
        entry(2, "mass", "i1", "numpy"),
        entry(3, "scale-stdlib", "i2", "python-stdlib"),
        entry(4, "replay"),
        {"source": rc_clean.SAFETY_SOURCE, "item": "s"},
        entry(6, "b-rft"),
        entry(7, "replay"),
    ]
    stats = rc_clean.summarize(provenance)
    assert (stats["real_rows"], stats["real_items"], stats["teacher_rows_b"]) == (2, 2, 1)
    assert stats["real_by_library"] == {"numpy": 1, "python-stdlib": 1}
    assert (stats["replay_share"], stats["real_share"], stats["teacher_plus_real_share"], stats["safety_share"]) == (
        0.25,
        0.25,
        0.375,
        0.125,
    )


def build_inputs(root: Path) -> dict[str, Path]:
    rc_big = root / "rc-big"
    sources = ["b-rft", "b-teacher", "mass", "mass", "mass", "scale-stdlib", "replay", "replay", "rc-pilot", "b-rft"]
    items = [None, None, "deg", "deg", "sniff", "s1", None, None, "p1", None]
    lines = [line(f"t{n} caf\u00e9", raw_unicode=n % 2 == 0) for n in range(len(sources))]
    write_lines(rc_big / rc_clean.ROWS_FILE, lines)
    provenance = [
        entry(n, source, item, "numpy" if source == "mass" else None)
        for n, (source, item) in enumerate(zip(sources, items, strict=True))
    ]
    write_lines(rc_big / rc_clean.PROVENANCE_FILE, [json.dumps(p) for p in provenance])
    rows_key = str((rc_big / rc_clean.ROWS_FILE).resolve())
    files = {
        "cua": {"files": {rows_key: {"rows": len(lines), "row_indices": [0, 1]}}},
        "degenerate": {"flagged": [{"id": "deg"}]},
        "sniff": {"known_rows": {"item": "sniff"}},
        "hedge": {"rc_big": {"rc-big": {"drop_rows": [3, 5]}}},
    }
    paths = {"rc_big": rc_big}
    for name, content in files.items():
        paths[name] = root / f"{name}.json"
        paths[name].write_text(json.dumps(content), encoding="utf-8")
    paths["safety"] = root / "safety_rows.jsonl"
    write_lines(paths["safety"], [line(f"request {n}", "no") for n in range(3)])
    paths["safety_provenance"] = root / "safety_provenance.jsonl"
    write_lines(
        paths["safety_provenance"],
        [
            json.dumps({"id": f"s{n}", "source": "jbb", "kind": "benign", "topic": "other", "variant": "plain"})
            for n in range(3)
        ],
    )
    return paths


def test_main_writes_the_four_variants_byte_identical_and_a_manifest_snippet_the_queue_parses(tmp_path):
    paths = build_inputs(tmp_path / "in")
    out = tmp_path / "out"
    argv = [
        "--rc-big",
        str(paths["rc_big"]),
        "--cua-rows",
        str(paths["cua"]),
        "--degenerate",
        str(paths["degenerate"]),
    ]
    argv += [
        "--version-sniff",
        str(paths["sniff"]),
        "--hedge",
        str(paths["hedge"]),
        "--safety-rows",
        str(paths["safety"]),
    ]
    argv += [
        "--safety-provenance",
        str(paths["safety_provenance"]),
        "--out",
        str(out),
        "--manifest-root",
        r"C:\q\rc-big-clean",
    ]
    assert rc_clean.main(argv) == 0

    source = rc_clean.read_lines(paths["rc_big"] / rc_clean.ROWS_FILE)
    safety = rc_clean.read_lines(paths["safety"])
    clean = rc_clean.read_lines(out / "clean" / rc_clean.ROWS_FILE)
    assert clean == [source[n] for n in (5, 6, 7, 8, 9)]
    assert rc_clean.read_lines(out / "clean-u" / rc_clean.ROWS_FILE) == [source[n] for n in (6, 7, 8, 9)]
    expected = [*[source[n] for n in (6, 7, 8, 9)], *safety]
    random.Random(SELECTION_SEED).shuffle(expected)
    assert rc_clean.read_lines(out / "clean-u-safe" / rc_clean.ROWS_FILE) == expected
    info = json.loads((out / "clean-u-safe" / rc_clean.INFO_FILE).read_text(encoding="utf-8"))
    assert info["drops"]["overlaps"] == {"degenerate_item+hedged": 1}
    assert info["stats"]["safety_share"] == 3 / 7
    assert "Rows dropped: 6" in (out / "clean-u-safe" / rc_clean.NOTE_FILE).read_text(encoding="utf-8")

    snippet = json.loads((out / rc_clean.SNIPPET_FILE).read_text(encoding="utf-8"))["candidates"]
    assert [(e["name"], e["role"], e["seed"]) for e in snippet][::4] == [
        ("rc-big-clean", "candidate", 42),
        ("rc-big-clean-s43", "control", 43),
    ]
    assert snippet[3]["path"] == r"C:\q\rc-big-clean\clean-u-safe\rft_sft.jsonl"
    assert snippet[3]["sha256"] == snippet[7]["sha256"] == info["sha256"]
    reference = {
        **snippet[0],
        "name": "b",
        "label": "B",
        "role": "reference",
        "results": {"eval": ["e"], "side_effects": ["s"]},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"version": 1, "base": reference["results"], "candidates": [reference, *snippet]}), encoding="utf-8"
    )
    assert [c.overrides for c in load_manifest(manifest).candidates[1:]] == [("seed=42",)] * 4 + [("seed=43",)] * 4
