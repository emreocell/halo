"""Write the pipeline's training datasets and their selection report."""

import json
from pathlib import Path

from docs_over_priors.data_pipeline.groups import ScoredGroup
from docs_over_priors.data_pipeline.jsonl import write_jsonl
from docs_over_priors.data_pipeline.offline_grpo import select_mixed_groups
from docs_over_priors.data_pipeline.pass_statistics import format_summary, summarize
from docs_over_priors.data_pipeline.reference_sft import build_reference_rows
from docs_over_priors.data_pipeline.rejection_sft import select_passing

OFFLINE_GRPO_FILE = "offline_grpo.jsonl"
REJECTION_SFT_FILE = "rft_sft.jsonl"
REFERENCE_SFT_FILE = "reference_sft.jsonl"
REPORT_FILE = "report.json"


def write_dataset_artifacts(
    items: list[dict],
    groups: list[ScoredGroup],
    out_dir: Path,
    *,
    eval_item_count: int | None,
    max_per_prompt: int,
    easy_max_per_prompt: int | None,
) -> str:
    """Write training artifacts and return the selection summary for the CLI."""
    grpo_rows, filter_report = select_mixed_groups(groups)
    rft_rows = select_passing(groups, max_per_prompt, easy_max_per_prompt)
    reference_rows = build_reference_rows(items)
    summary = summarize(groups)

    files = {OFFLINE_GRPO_FILE: grpo_rows, REJECTION_SFT_FILE: rft_rows, REFERENCE_SFT_FILE: reference_rows}
    for name, rows in files.items():
        write_jsonl(out_dir / name, rows)
    report = {
        "items": len(items),
        "leakage_checked_against_eval_items": eval_item_count,
        "offline_grpo_filter": vars(filter_report),
        "rows": {name: len(rows) for name, rows in files.items()},
        "max_per_prompt": max_per_prompt,
        "easy_max_per_prompt": easy_max_per_prompt,
        **summary,
    }
    # LF on every platform so the artifact is byte-identical on Windows and in Linux containers.
    (out_dir / REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return (
        f"{format_summary(summary)}\n"
        f"offline GRPO groups: kept {filter_report.kept} of {filter_report.total} "
        f"(dropped {filter_report.all_failed} all-failed, {filter_report.all_passed} all-passed)\n"
        f"rows written: {', '.join(f'{name}={count}' for name, count in report['rows'].items())}\n"
        f"out={out_dir}\n"
    )
