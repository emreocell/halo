import pytest

from docs_over_priors.data_pipeline.groups import load_scores
from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.data_pipeline.records import load_items, load_samples, validate_scoring_record
from docs_over_priors.data_pipeline.stage_inputs import scoring_rows


@pytest.mark.parametrize(
    ("row", "diagnostic"),
    [
        ([], "JSON object"),
        ({"id": 1, "control": False}, "id must be a string"),
        ({"id": "a", "control": 0}, "control must be a boolean"),
        ({"id": "a", "control": False, "prompt": [{"role": "user", "content": 1}]}, "prompt must be a list"),
    ],
)
def test_item_loader_rejects_malformed_records(tmp_path, row, diagnostic):
    path = tmp_path / "items.jsonl"
    write_jsonl(path, [row])
    with pytest.raises(ValueError, match=diagnostic):
        load_items([path])


@pytest.mark.parametrize("completions", ["answer", ["answer", None], None])
def test_sample_loader_requires_a_list_of_texts(tmp_path, completions):
    path = tmp_path / "samples.jsonl"
    write_jsonl(path, [{"id": "a", "completions": completions}])
    with pytest.raises(ValueError, match="completions must be a list of strings"):
        load_samples(path)


@pytest.mark.parametrize(
    ("field", "value", "diagnostic"),
    [
        ("index", True, "index must be a nonnegative integer"),
        ("index", 1.0, "index must be a nonnegative integer"),
        ("index", -1, "index must be a nonnegative integer"),
        ("passed", 1, "passed must be a boolean"),
        ("status", None, "status must be a string"),
    ],
)
def test_score_loader_requires_typed_verdict_fields(tmp_path, field, value, diagnostic):
    path = tmp_path / "scores.jsonl"
    row = {"id": "a", "index": 1, "passed": True, "status": "passed"}
    write_jsonl(path, [{**row, field: value}])
    with pytest.raises(ValueError, match=diagnostic):
        load_scores(path)


@pytest.mark.parametrize(
    ("field", "value", "diagnostic"),
    [
        ("completions", "answer", "completions must be a list of strings"),
        ("shim_source", [], "shim_source must be a string"),
        ("tests", None, "tests must be a JSON object"),
    ],
)
def test_scoring_ingestion_rejects_malformed_fields(tmp_path, field, value, diagnostic):
    row = {"id": "a", "shim_source": "", "tests": {}, "completions": ["answer"]}
    with pytest.raises(ValueError, match=diagnostic):
        validate_scoring_record({**row, field: value}, tmp_path / "score_input.jsonl")


def test_scoring_stage_can_select_a_subset_of_sampled_items():
    item = {"id": "a", "shim_source": "", "tests": {}}
    samples = {"a": ["answer"], "b": ["another answer"]}
    assert scoring_rows([item], samples) == [{**item, "completions": ["answer"]}]
