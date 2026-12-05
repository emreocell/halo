import itertools
import json

import pytest

from docs_over_priors.eval import libevol
from docs_over_priors.eval import libevol_sensitivity as sensitivity
from docs_over_priors.tests.test_libevol import ParserFixture, options  # noqa: F401  (pytest fixture)


def brute_force_signflip_p(differences):
    observed = abs(sum(differences))
    patterns = list(itertools.product((1, -1), repeat=len(differences)))
    hits = sum(
        abs(sum(sign * value for sign, value in zip(pattern, differences, strict=False))) >= observed
        for pattern in patterns
    )
    return hits / len(patterns)


@pytest.mark.parametrize(
    "differences",
    [[3, -7, 2, 5, -1, 4], [1, 1, 1, 1], [0, 0], [10, -10], [5, 0, -2, 2, 9, 9, -4], [100, 1, 1, 1, 1, 1]],
)
def test_the_exact_signflip_p_matches_enumeration(differences):
    assert sensitivity.signflip_p(differences) == pytest.approx(brute_force_signflip_p(differences), abs=1e-15)


def test_the_exact_signflip_p_resolves_what_sampling_cannot():
    assert sensitivity.signflip_p([1] * 60) == pytest.approx(2.0**-59)


def test_compare_paired_reports_second_minus_first_with_both_tests():
    result = sensitivity.compare_paired([10, 20, 30, 40], [20, 20, 25, 70], scale=1)
    assert result["difference"] == pytest.approx(8.75)
    assert (result["second_better"], result["first_better"], result["ties"]) == (2, 1, 1)
    assert result["sign_p"] == pytest.approx(1.0)
    assert result["signflip_p"] == pytest.approx(brute_force_signflip_p([10, 0, -5, 30]))
    assert result["ci95_bootstrap"][0] <= result["difference"] <= result["ci95_bootstrap"][1]
    assert sensitivity.compare_paired([0, 1], [1, 1], scale=100)["difference"] == 50


def stored_rows(items, text):
    return [
        {"benchmark": libevol.NAME, "id": item_id, "condition": condition, "slice": "final", "text": text}
        for item_id in items
        for condition in libevol.CONDITIONS
    ]


def scored_rows(items, text):
    """Rows as a sliced run stores them: the text and its answer-v1 scores."""
    rows = stored_rows(items, text)
    for row in rows:
        item = items[row["id"]]
        row |= libevol.score_completion(ParserFixture(), item.prefix, text, item.target, libevol.ANSWER_V1)
    return rows


def test_answers_must_cover_every_item_and_condition_once(tmp_path):
    items = {"a": None, "b": None}
    path = tmp_path / "rows.jsonl"
    rows = stored_rows(items, "x")
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    assert len(sensitivity.load_answers(path, items)) == 4
    path.write_text("\n".join(json.dumps(row) for row in rows[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cover"):
        sensitivity.load_answers(path, items)
    path.write_text("\n".join(json.dumps(row) for row in [*rows, rows[0]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        sensitivity.load_answers(path, items)
    path.write_text("\n".join(json.dumps({**row, "slice": "dev"}) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unusable"):
        sensitivity.load_answers(path, items)


def test_the_report_rescores_every_option_and_counts_the_answers_that_differ(options, tmp_path):  # noqa: F811
    items, _ = libevol.select_items(options)
    final = {item.id: item for item in items if libevol.in_slice(item.id, "final")}
    base_text, tuned_text = "```\n.op(x)\n```", "```python\n.op(x)\n```"
    runs = {}
    for name, text in (("base", base_text), ("tuned", tuned_text)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in scored_rows(final, text)) + "\n", encoding="utf-8")
        runs[name] = sensitivity.load_answers(path, final)
    report = sensitivity.build_report(ParserFixture(), final, runs)
    assert set(report["extractions"]) == set(libevol.EXTRACTIONS)
    assert report["answer_v1_rows_differing_from_stored"] == {"base": 0, "tuned": 0}
    gain = report["extractions"]["upstream"]["paired_tuned_minus_base"]["with_docs"]["em"]
    assert gain["difference"] == 100  # only the tuned run's tagged block is read by the released rule
    assert report["extractions"]["answer-v1"]["paired_tuned_minus_base"]["with_docs"]["em"]["difference"] == 0
    assert report["disagreement"]["answer-v1 vs upstream"]["all"]["em_only_first"] == 2 * len(final)
    assert report["answer_shapes"]["tuned"]["with_docs"]["single_python_block"] == len(final)
    assert report["answer_shapes"]["base"]["with_docs"]["single_python_block"] == 0
    assert "| upstream | with_docs | em |" in sensitivity.render_tables(report)
