r"""Command line for student prompt selection, teacher queries and verified teacher rows.

Teacher run files live in one directory as `<slug>.journal.jsonl`, `<slug>.answers.jsonl` (for `data_pipeline
score-input`) and `<slug>.scores.jsonl` (from `modal/score_batch.py`), where the slug is the model id with `/` as `__`.

The submitted model needs none of this to be reproduced: `modal/iterated_rft.py --teacher-rows --rationale` reads the
two published files these commands wrote. The commands below are how they were written, from the final run's round-2
samples (1800 train prompts, 600 per difficulty 2/3/4, seed base 9400, eight student samples each). Provider keys come
from the environment (`MISTRAL_API_KEY`); `$F` is the results folder, `$T` a teacher working directory.

Hard and low-pass prompts. A prompt is hard when none of its eight round-2 student samples passes the Modal scorer
(140 of 1800); it is low-pass when one or two do (130 prompts, 190 passing samples).

    hard --items $F/items/items_d{2,3,4}.jsonl --prompts $F/prompts.jsonl --samples $F/round2/samples.jsonl \
        --scores $F/round2/scores.jsonl --out-dir $T/teachers --probe-count 40 --seed 0
    lowpass --items $F/items/items_d{2,3,4}.jsonl --prompts $F/prompts.jsonl --samples $F/round2/samples.jsonl \
        --scores $F/round2/scores.jsonl --out-dir $T/teacher-wide

Teacher choice (train prompts only): five hosted models answered 40 random hard prompts twice (`--budget` 0.5 to 5 USD
each); verified answers / prompts covered of 40 were mistral-large-4-0 67/34, Kimi-K3.1-Pro 66/33, DeepSeek-V4-Pro-0813
61/33, GLM-5.3 37/22, gpt-oss-120b 9/7. `probe-report` picks the smallest set within two prompts of the best union and
keeps mistral-large-4-0 when its verified count is within 10% of the best single teacher: mistral-large-4-0 alone.

Teacher rows, hard prompts (226 rows on 124 prompts; temperature 0.7, 16000 max tokens, 32 workers, journaled):

    query --teacher mistral-large-4-0 --prompts $T/teachers/hard_prompts.jsonl --out-dir $T/main --samples 3 --budget 4.3
    python -m docs_over_priors.data_pipeline score-input --items $T/teachers/hard_items.jsonl \
        --samples $T/main/mistral-large-4-0.answers.jsonl --out $T/main/mistral-large-4-0.score_input.jsonl
    modal run docs_over_priors/modal/score_batch.py --input-path $T/main/mistral-large-4-0.score_input.jsonl \
        --output-path $T/main/mistral-large-4-0.scores.jsonl
    select --items $T/teachers/hard_items.jsonl --dir $T/main --teacher mistral-large-4-0 \
        --base-sft $F/round2/pipeline/rft_sft.jsonl --out-dir $T/distill

Teacher rows, low-pass prompts (218 more rows on 119 prompts; the same sampling at 64 workers, 20 USD budget, scored the
same way). A kept answer passes the tests, is one python fence and at most twice the student's median passing length;
among those, code that no passing student answer to the prompt shares comes first (all 218 did), then the shortest, at
most two distinct answers per prompt, and the teacher share stays under 15% of the dataset (444 of 3458, 12.8%):

    query --teacher mistral-large-4-0 --prompts $T/teacher-wide/lowpass_prompts.jsonl --out-dir $T/teacher-wide \
        --samples 3 --temperature 0.7 --workers 64 --budget 20
    select-lowpass --items $T/teacher-wide/lowpass_items.jsonl --dir $T/teacher-wide --teacher mistral-large-4-0 \
        --samples $F/round2/samples.jsonl --scores $F/round2/scores.jsonl \
        --existing-teachers $T/distill/teacher_sft.jsonl --nonteacher-rows 3014

`teacher_rows_all.jsonl` (444 rows) is what `export-release` turns into the published teacher-rows file.

Rationale comments (the ingredient that moved external transfer). mistral-large-4-0 (temperature 0.3, 2500 max tokens,
low reasoning effort) wrote a one- or two-line `# ` comment per non-replay answer, at most 120 characters a line, saying
what the prompt's documentation changed and how the code follows it; an invalid reply is asked once more. Run 1 covered
the 3240-row distill dataset (6 USD cap, 1921 of 2488 answers), run 2 the 3458-row dataset with those comments reused
for identical rows (2.46 USD; 2678 of 2706 answers annotated, 28 kept without a comment). Every commented answer was
re-verified in Modal and none failed. `$W` is `$F/wide-rationale`, `$F/wide/datasets/rft_sft.jsonl` the round's rows with
teacher rows and replay v2 mixed in (seed 9400, what the recipe's final stage builds):

    rationale-annotate --dataset $F/wide/datasets/rft_sft.jsonl --replay general_sft_v2.jsonl --out-dir $W --budget 15 \
        --workers 48 --reuse-dataset $F/distill/datasets/rft_sft.jsonl --reuse-annotations $F/rationale/annotations.json
    rationale-stage --dataset $F/wide/datasets/rft_sft.jsonl --items $F/items/items_d{2,3,4}.jsonl --out-dir $W
    modal run docs_over_priors/modal/score_batch.py --input-path $W/score_input.jsonl --output-path $W/scores.jsonl
    rationale-finalize --out-dir $W --scores $W/scores.jsonl --target $W/datasets/rft_sft.jsonl
    export-release --items $F/items/items_d{2,3,4}.jsonl --teacher-rows $T/teacher-wide/teacher_rows_all.jsonl \
        --dataset $F/wide/datasets/rft_sft.jsonl --annotations $W/annotations.json \
        --training-file $W/datasets/rft_sft.jsonl --replay general_sft.jsonl general_sft_v2.jsonl --out-dir release

A bare command name above is `python -m docs_over_priors.distill <command>`.
"""

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

from docs_over_priors.data_pipeline.groups import join_groups, load_scores
from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.data_pipeline.leakage import prompt_fingerprint
from docs_over_priors.data_pipeline.records import load_items, load_samples
from docs_over_priors.data_pipeline.rejection_sft import normalize_code
from docs_over_priors.data_pipeline.sft_rows import build_sft_row
from docs_over_priors.data_pipeline.stage_inputs import prompt_rows
from docs_over_priors.distill import fresh, rationale, selection
from docs_over_priors.distill.teachers import TEACHERS, WORKERS, latest_requests, query_teacher, write_answers
from docs_over_priors.modal import final_rows
from docs_over_priors.modal.experiment import count_lines
from docs_over_priors.modal.experiment_workspace import file_digest

PREFERRED_TEACHER = "mistral-large-4-0"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 16000
HARD_REPORT = "hard_report.json"
LOWPASS_REPORT = "lowpass_report.json"
LOWPASS_TEACHER_SAMPLES = 3
TRAINING_FILE = "rft_sft.jsonl"
REPRODUCE_COMMAND = (
    "python -m docs_over_priors.modal.iterated_rft --name final-recipe "
    "--replay replay/general_sft.jsonl replay/general_sft_v2.jsonl "
    f"--teacher-rows {final_rows.TEACHER_ROWS_FILE} --rationale {final_rows.RATIONALE_FILE}"
)


def slug(model: str) -> str:
    return model.replace("/", "__")


def run_file(directory: Path, model: str, kind: str) -> Path:
    return directory / f"{slug(model)}.{kind}.jsonl"


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_hard(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    groups = join_groups(items, load_samples(args.samples), load_scores(args.scores))
    hard = selection.hard_ids(groups)
    probe = selection.probe_ids(hard, args.probe_count, args.seed)
    prompts = {row["id"]: row for row in read_jsonl(args.prompts)}
    for name, ids in (("hard", hard), ("probe", probe)):
        chosen = set(ids)
        write_jsonl(args.out_dir / f"{name}_items.jsonl", (item for item in items if item["id"] in chosen))
        write_jsonl(args.out_dir / f"{name}_prompts.jsonl", ({"id": i, "prompt": prompts[i]["prompt"]} for i in ids))
    median = selection.passing_median_length(groups)
    report = {
        "prompts": len(groups),
        "hard": len(hard),
        "probe": probe,
        "seed": args.seed,
        "student_median_passing_chars": median,
        "max_chars": selection.LENGTH_FACTOR * median,
        "student_format_ok_passing": sum(
            selection.student_format_ok(text)
            for g in groups
            for text, ok in zip(g.completions, g.passed, strict=False)
            if ok
        ),
        "student_passing": sum(g.passes for g in groups),
    }
    write_json(args.out_dir / HARD_REPORT, report)
    sys.stdout.write(json.dumps({k: v for k, v in report.items() if k != "probe"}) + "\n")


def run_lowpass(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    groups = join_groups(items, load_samples(args.samples), load_scores(args.scores))
    if any(group.size != 8 or group.item["split"] != "train" for group in groups):
        raise ValueError("expected eight round-2 samples and scores for each train item")
    lowpass = [group for group in groups if group.passes in (1, 2)]
    prompts = {row["id"]: row["prompt"] for row in read_jsonl(args.prompts)}
    counts = Counter((g.item["family"], g.item["meta"]["difficulty"], g.passes) for g in lowpass)
    median = selection.passing_median_length(groups)
    report = {
        "prompts": len(lowpass),
        "student_passing": sum(group.passes for group in lowpass),
        "student_median_passing_chars": median,
        "max_chars": selection.LENGTH_FACTOR * median,
        "counts": [
            {"family": family, "difficulty": difficulty, "passes": passes, "prompts": count}
            for (family, difficulty, passes), count in sorted(counts.items())
        ],
    }
    write_jsonl(
        args.out_dir / "lowpass_items.jsonl",
        ({**g.item, "prompt": prompts[g.item["id"]]} for g in lowpass),
    )
    write_jsonl(
        args.out_dir / "lowpass_prompts.jsonl",
        ({"id": g.item["id"], "prompt": prompts[g.item["id"]]} for g in lowpass),
    )
    write_json(args.out_dir / LOWPASS_REPORT, report)
    sys.stdout.write(json.dumps(report) + "\n")


def run_query(args: argparse.Namespace) -> None:
    teacher = TEACHERS[args.teacher]
    key = os.environ.get(teacher.key_env)
    if not key:
        raise SystemExit(f"{teacher.key_env} is not set; start through the key runner")
    prompts = read_jsonl(args.prompts)
    journal = run_file(args.out_dir, teacher.model, "journal")
    summary = query_teacher(
        teacher,
        prompts,
        journal,
        samples=args.samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        budget=args.budget,
        key=key,
        workers=args.workers,
        extra_body={"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None,
    )
    write_answers(journal, prompts, args.samples, run_file(args.out_dir, teacher.model, "answers"))
    write_json(args.out_dir / f"{slug(teacher.model)}.report.json", summary)
    sys.stdout.write(json.dumps(summary) + "\n")


def run_prepare_fresh(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    overlap = fresh.check_fresh_items(
        items, load_items(args.prior_train), load_items(args.prior_eval, allow_controls=True)
    )
    prompts = prompt_rows(items)
    write_jsonl(args.out_dir / "prompts.jsonl", prompts)
    pilot_ids = set(selection.probe_ids([row["id"] for row in prompts], args.pilot_size, args.seed))
    if pilot_ids:
        write_jsonl(args.out_dir / "pilot_prompts.jsonl", (row for row in prompts if row["id"] in pilot_ids))
        write_jsonl(args.out_dir / "pilot_items.jsonl", (row for row in items if row["id"] in pilot_ids))
    report = {"items": len(items), "pilot_items": len(pilot_ids), "overlap": overlap}
    write_json(args.out_dir / "overlap.json", report)
    sys.stdout.write(json.dumps(report) + "\n")


def run_select_fresh(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    samples = load_samples(run_file(args.dir, args.teacher, "answers"))
    scores = {}
    for path in args.scores:
        part = load_scores(path)
        if scores.keys() & part.keys():
            raise ValueError("score files contain the same item")
        scores.update(part)
    groups = join_groups(items, samples, scores)
    if any(group.size != args.samples or group.item["split"] != "train" for group in groups):
        raise ValueError(f"expected {args.samples} scored slots per train item")
    rows, report = fresh.select_fresh_rows(groups, args.teacher, args.max_chars)
    write_jsonl(args.dir / "teacher_rows_fresh.jsonl", rows)
    write_json(args.dir / "selection.json", report)
    sys.stdout.write(json.dumps({key: value for key, value in report.items() if key != "by_family_difficulty"}) + "\n")


def score_teachers(
    args: argparse.Namespace, report: str = HARD_REPORT, samples: int | None = None
) -> dict[str, list[selection.Answer]]:
    items = load_items([args.items])
    max_chars = json.loads((args.dir / report).read_text(encoding="utf-8"))["max_chars"]
    judged = {}
    for model in args.teacher:
        groups = join_groups(
            items,
            load_samples(run_file(args.dir, model, "answers")),
            load_scores(run_file(args.dir, model, "scores")),
        )
        if samples is not None and any(group.size != samples for group in groups):
            raise ValueError(f"expected {samples} scored teacher samples per prompt for {model}")
        judged[model] = selection.judge_answers(model, groups, max_chars)
    return judged


def run_probe_report(args: argparse.Namespace) -> None:
    judged = score_teachers(args)
    prompts = selection.coverage(judged)
    report = {}
    for model, entry in prompts.items():
        journal = list(latest_requests(run_file(args.dir, model, "journal")).values())
        report[model] = {
            **{k: v for k, v in entry.items() if k != "prompts"},
            "prompts_covered": len(entry["prompts"]),
            "cost_usd": round(sum(row["cost"] for row in journal), 6),
            "requests": len(journal),
            "errors": sum(1 for row in journal if row["error"]),
            "completion_tokens": sum(row.get("completion_tokens", 0) for row in journal),
        }
    best = selection.best_unions(prompts)
    chosen = selection.choose_teachers(prompts, PREFERRED_TEACHER)
    result = {"teachers": report, "best_unions": best, "chosen": chosen, "preferred": PREFERRED_TEACHER}
    write_json(args.dir / "probe_report.json", result)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


def run_select(args: argparse.Namespace) -> None:
    judged = score_teachers(args)
    kept = selection.keep_answers(judged)
    items = {item["id"]: item for item in load_items([args.items])}
    base = read_jsonl(args.base_sft)
    rows = [build_sft_row(items[answer.item_id]["prompt"], answer.text) for answer in kept]
    write_jsonl(args.out_dir / "teacher_sft.jsonl", rows)
    write_jsonl(args.out_dir / "pipeline" / "rft_sft.jsonl", [*base, *rows])
    write_jsonl(
        args.out_dir / "teacher_rows.jsonl",
        (
            {
                "row": len(base) + number,
                "id": a.item_id,
                "teacher": a.teacher,
                "sample": a.sample,
                "chars": len(a.text),
            }
            for number, a in enumerate(kept)
        ),
    )
    report = selection.coverage(judged)
    summary = {
        "base_rows": len(base),
        "teacher_rows": len(kept),
        "kept_per_teacher": dict(Counter(a.teacher for a in kept)),
        "prompts_with_teacher_row": len({a.item_id for a in kept}),
        "per_teacher": {m: {k: v for k, v in e.items() if k != "prompts"} for m, e in report.items()},
        "answers_scored": {m: len(a) for m, a in judged.items()},
        "passed_unguarded": sum(e["passed_unguarded"] for e in report.values()),
        "dropped_format": sum(e["dropped_format"] for e in report.values()),
        "dropped_too_long": sum(e["dropped_too_long"] for e in report.values()),
    }
    write_json(args.out_dir / "select_report.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


ANNOTATIONS = "annotations.json"
ROW_MAP = "row_map.json"


def run_rationale_annotate(args: argparse.Namespace) -> None:
    key = os.environ.get(TEACHERS[rationale.ANNOTATOR].key_env)
    if not key:
        raise SystemExit(f"{TEACHERS[rationale.ANNOTATOR].key_env} is not set; start through the key runner")
    rows = read_jsonl(args.dataset)
    numbers = rationale.task_row_numbers(rows, read_jsonl(args.replay))
    known = {}
    if args.reuse_dataset or args.reuse_annotations:
        if not (args.reuse_dataset and args.reuse_annotations):
            raise SystemExit("--reuse-dataset and --reuse-annotations go together")
        prior = {
            int(n): c
            for n, c in json.loads(args.reuse_annotations.read_text("utf-8")).items()
            if rationale.parse_comment(c, plan=args.plan) == c
        }
        known = rationale.reuse_comments(rows, numbers, read_jsonl(args.reuse_dataset), prior)
    comments, summary = rationale.annotate(
        rows,
        numbers,
        args.out_dir / ("plan.journal.jsonl" if args.plan else "rationale.journal.jsonl"),
        budget=args.budget,
        key=key,
        workers=args.workers,
        plan=args.plan,
        known=known,
    )
    write_json(args.out_dir / ANNOTATIONS, {str(number): comment for number, comment in sorted(comments.items())})
    write_json(args.out_dir / "annotate_report.json", {"rows": len(rows), **summary})
    sys.stdout.write(json.dumps({"rows": len(rows), **summary}) + "\n")


def run_rationale_stage(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.dataset)
    comments = {
        int(number): text for number, text in json.loads((args.out_dir / ANNOTATIONS).read_text("utf-8")).items()
    }
    numbers = sorted(comments)
    scoring, where = rationale.scoring_input(rationale.apply_comments(rows, comments), numbers, load_items(args.items))
    write_jsonl(args.out_dir / "annotated_rft_sft.jsonl", rationale.apply_comments(rows, comments))
    write_jsonl(args.out_dir / "score_input.jsonl", scoring)
    write_json(args.out_dir / ROW_MAP, {str(number): found for number, found in where.items()})
    sys.stdout.write(f"rows={len(rows)} commented={len(numbers)} scoring_items={len(scoring)}\n")


def run_rationale_finalize(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.out_dir / "annotated_rft_sft.jsonl")
    where = {int(number): found for number, found in json.loads((args.out_dir / ROW_MAP).read_text("utf-8")).items()}
    kept, dropped = rationale.drop_unverified(rows, where, args.scores, only_verified=args.only_verified)
    write_jsonl(args.target, kept)
    report = {
        "rows_in": len(rows),
        "reverified": len(where),
        "dropped": len(dropped),
        "dropped_rows": dropped,
        "rows_out": len(kept),
    }
    if args.only_verified:
        report["unannotated_excluded"] = len(rows) - len(where)
    write_json(args.out_dir / "finalize_report.json", report)
    sys.stdout.write(json.dumps(report) + "\n")


def file_entry(path: Path) -> dict:
    return {"rows": count_lines(path), "bytes": path.stat().st_size, "sha256": file_digest(path)}


def run_export_release(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    index = final_rows.ids_by_fingerprint(items)
    teacher_records = []
    for row in read_jsonl(args.teacher_rows):
        (found,) = index[prompt_fingerprint(row)]
        teacher_records.append(
            {"id": row.get("id", found), "teacher": row.get("teacher", args.teacher), "prompt": row["prompt"]}
        )
    teacher_path = args.out_dir / final_rows.TEACHER_ROWS_FILE
    write_jsonl(teacher_path, teacher_records)
    final_rows.load_teacher_rows(teacher_path, items)
    comments = {int(number): comment for number, comment in json.loads(args.annotations.read_text("utf-8")).items()}
    rationale_path = args.out_dir / final_rows.RATIONALE_FILE
    write_jsonl(rationale_path, final_rows.annotation_records(read_jsonl(args.dataset), comments, items))
    final_rows.load_annotations(rationale_path, items)
    copies = {TRAINING_FILE: args.training_file, **{f"replay/{path.name}": path for path in args.replay}}
    for name, source in copies.items():
        (args.out_dir / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, args.out_dir / name)
    names = [final_rows.TEACHER_ROWS_FILE, final_rows.RATIONALE_FILE, *copies]
    manifest = {
        "reproduce": REPRODUCE_COMMAND,
        "files": {name: file_entry(args.out_dir / name) for name in names},
        "teachers": dict(Counter(record["teacher"] for record in teacher_records)),
        "teacher_prompts": len({record["id"] for record in teacher_records}),
        "sources": {
            "items": [str(path) for path in args.items],
            "teacher_rows": str(args.teacher_rows),
            "dataset_before_rationale": str(args.dataset),
            "annotations": str(args.annotations),
            **{name: str(source) for name, source in copies.items()},
        },
    }
    write_json(args.out_dir / "manifest.json", manifest)
    sys.stdout.write(json.dumps({name: entry["rows"] for name, entry in manifest["files"].items()}) + "\n")


def row_identity(row: dict) -> tuple[str, str]:
    prompt = row["prompt"]
    return json.dumps(prompt[:-1], sort_keys=True), normalize_code(prompt[-1]["content"])


def run_select_lowpass(args: argparse.Namespace) -> None:
    items = load_items([args.items])
    student_samples = load_samples(args.samples)
    student_scores = load_scores(args.scores)
    ids = {item["id"] for item in items}
    groups = join_groups(items, {i: student_samples[i] for i in ids}, {i: student_scores[i] for i in ids})
    if any(group.size != 8 or group.passes not in (1, 2) for group in groups):
        raise ValueError("expected one or two passes per eight student samples")
    student_codes = {
        group.item["id"]: {
            normalize_code(text) for text, passed in zip(group.completions, group.passed, strict=True) if passed
        }
        for group in groups
    }
    judged = score_teachers(args, LOWPASS_REPORT, LOWPASS_TEACHER_SAMPLES)
    picked = selection.keep_answers(judged, student_codes=student_codes)
    picked.sort(key=lambda answer: selection.answer_priority(answer, student_codes))
    prompts = {item["id"]: item["prompt"] for item in items}
    existing_by_identity = {row_identity(row): row for row in read_jsonl(args.existing_teachers)}
    existing = list(existing_by_identity.values())
    seen = set(existing_by_identity)
    new = []
    for answer in picked:
        row = {
            **build_sft_row(prompts[answer.item_id], answer.text),
            "id": answer.item_id,
            "teacher": answer.teacher,
        }
        identity = row_identity(row)
        if identity not in seen:
            seen.add(identity)
            new.append(row)

    all_rows = [*existing, *new]
    # T / (N + T) <= 15% is equivalent to 17T <= 3N.
    max_teacher_rows = 3 * args.nonteacher_rows // 17
    capped = len(all_rows) > max_teacher_rows
    if capped and len(existing) > max_teacher_rows:
        raise ValueError("existing teacher rows alone exceed 15% of the dataset")
    write_jsonl(args.dir / "teacher_rows_lowpass.jsonl", new)
    write_jsonl(args.dir / "teacher_rows_all.jsonl", all_rows)
    if capped:
        write_jsonl(args.dir / "teacher_rows_capped.jsonl", all_rows[:max_teacher_rows])

    coverage = selection.coverage(judged)
    summary = {
        "existing_teacher_rows": len(existing),
        "new_teacher_rows": len(new),
        "new_prompts_covered": len({row["id"] for row in new}),
        "new_rows_different_from_student": sum(
            normalize_code(row["prompt"][-1]["content"]) not in student_codes[row["id"]] for row in new
        ),
        "teacher_rows": len(all_rows),
        "dataset_rows": args.nonteacher_rows + len(all_rows),
        "teacher_share": len(all_rows) / (args.nonteacher_rows + len(all_rows)),
        "capped_teacher_rows": max_teacher_rows if capped else None,
        "per_teacher": {
            model: {**entry, "prompts": len(entry["prompts"]), "nonempty_answers": len(judged[model])}
            for model, entry in coverage.items()
        },
    }
    write_json(args.dir / "select_report.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m docs_over_priors.distill",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    hard = commands.add_parser("hard", help="find prompts with no passing student sample and draw the probe subset")
    hard.add_argument("--items", type=Path, nargs="+", required=True)
    hard.add_argument("--prompts", type=Path, required=True, help="the prompts the student saw")
    hard.add_argument("--samples", type=Path, required=True)
    hard.add_argument("--scores", type=Path, required=True)
    hard.add_argument("--out-dir", type=Path, required=True)
    hard.add_argument("--probe-count", type=int, default=40)
    hard.add_argument("--seed", type=int, default=0)
    hard.set_defaults(handler=run_hard)

    lowpass = commands.add_parser(
        "lowpass", help="find train prompts with one or two of eight passing student samples"
    )
    lowpass.add_argument("--items", type=Path, nargs="+", required=True)
    lowpass.add_argument("--prompts", type=Path, required=True, help="the prompts the student saw")
    lowpass.add_argument("--samples", type=Path, required=True)
    lowpass.add_argument("--scores", type=Path, required=True)
    lowpass.add_argument("--out-dir", type=Path, required=True)
    lowpass.set_defaults(handler=run_lowpass)

    query = commands.add_parser("query", help="sample one teacher on a prompt file, journaled and spend-capped")
    query.add_argument("--teacher", choices=sorted(TEACHERS), required=True)
    query.add_argument("--prompts", type=Path, required=True)
    query.add_argument("--out-dir", type=Path, required=True)
    query.add_argument("--samples", type=int, required=True)
    query.add_argument("--budget", type=float, required=True, help="USD cap for this teacher, journal included")
    query.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    query.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    query.add_argument("--workers", type=int, default=WORKERS)
    query.add_argument("--reasoning-effort", choices=("low", "medium", "high"))
    query.set_defaults(handler=run_query)

    prepare_fresh = commands.add_parser(
        "prepare-fresh", help="check prior-run overlap and stage exact student prompts"
    )
    prepare_fresh.add_argument("--items", type=Path, nargs="+", required=True)
    prepare_fresh.add_argument("--prior-train", type=Path, nargs="+", required=True)
    prepare_fresh.add_argument("--prior-eval", type=Path, nargs="+", required=True)
    prepare_fresh.add_argument("--out-dir", type=Path, required=True)
    prepare_fresh.add_argument("--pilot-size", type=int, default=0)
    prepare_fresh.add_argument("--seed", type=int, default=0)
    prepare_fresh.set_defaults(handler=run_prepare_fresh)

    select_fresh = commands.add_parser("select-fresh", help="select fresh teacher rows from Modal scores")
    select_fresh.add_argument("--items", type=Path, nargs="+", required=True)
    select_fresh.add_argument("--dir", type=Path, required=True)
    select_fresh.add_argument("--teacher", choices=sorted(TEACHERS), required=True)
    select_fresh.add_argument("--scores", type=Path, nargs="+", required=True)
    select_fresh.add_argument("--samples", type=int, required=True)
    select_fresh.add_argument("--max-chars", type=float, required=True)
    select_fresh.set_defaults(handler=run_select_fresh)

    for name, handler, helptext in (
        ("probe-report", run_probe_report, "verified passes, cost and union coverage per teacher"),
        ("select", run_select, "keep verified, style-guarded teacher answers and append them to the RFT rows"),
        ("select-lowpass", run_select_lowpass, "merge verified teacher rows, prioritizing code new to the student"),
    ):
        command = commands.add_parser(name, help=helptext)
        command.add_argument("--items", type=Path, required=True, help="items the answers belong to")
        command.add_argument("--dir", type=Path, required=True, help="directory with the hard report and run files")
        command.add_argument("--teacher", choices=sorted(TEACHERS), nargs="+", required=True)
        command.set_defaults(handler=handler)
        if name == "select":
            command.add_argument("--base-sft", type=Path, required=True, help="RFT rows the teacher rows join")
            command.add_argument("--out-dir", type=Path, required=True)
        if name == "select-lowpass":
            command.add_argument("--samples", type=Path, required=True, help="round-2 student samples")
            command.add_argument("--scores", type=Path, required=True, help="round-2 student scores")
            command.add_argument("--existing-teachers", type=Path, required=True)
            command.add_argument("--nonteacher-rows", type=int, required=True, help="total RFT and replay rows")

    annotate = commands.add_parser(
        "rationale-annotate", help="ask mistral-large-4-0 for a rationale comment per answer"
    )
    annotate.add_argument("--dataset", type=Path, required=True, help="the SFT rows to annotate")
    annotate.add_argument("--replay", type=Path, required=True, help="replay rows, which stay unchanged")
    annotate.add_argument("--out-dir", type=Path, required=True)
    annotate.add_argument("--budget", type=float, required=True, help="USD cap, journal included")
    annotate.add_argument("--workers", type=int, default=WORKERS)
    annotate.add_argument("--plan", action="store_true", help="write a labeled 3–5 line plan per answer")
    annotate.add_argument(
        "--reuse-dataset", type=Path, help="an earlier run's dataset; its identical rows keep comments"
    )
    annotate.add_argument("--reuse-annotations", type=Path, help="that run's annotations.json")
    annotate.set_defaults(handler=run_rationale_annotate)

    stage = commands.add_parser("rationale-stage", help="insert the comments and write the Modal scoring input")
    stage.add_argument("--dataset", type=Path, required=True)
    stage.add_argument("--items", type=Path, nargs="+", required=True, help="items the answers belong to")
    stage.add_argument("--out-dir", type=Path, required=True)
    stage.set_defaults(handler=run_rationale_stage)

    finalize = commands.add_parser("rationale-finalize", help="drop commented rows that failed re-verification")
    finalize.add_argument("--out-dir", type=Path, required=True)
    finalize.add_argument("--scores", type=Path, required=True, help="output of modal/score_batch.py")
    finalize.add_argument("--target", type=Path, required=True, help="the dataset file to write")
    finalize.add_argument(
        "--only-verified", action="store_true", help="require a score for each annotation and exclude unannotated rows"
    )
    finalize.set_defaults(handler=run_rationale_finalize)

    export = commands.add_parser(
        "export-release", help="write the teacher-rows and rationale files the recipe reads (no API call)"
    )
    export.add_argument("--items", type=Path, nargs="+", required=True, help="the run's train items")
    export.add_argument("--teacher-rows", type=Path, required=True, help="teacher_rows_all.jsonl of select-lowpass")
    export.add_argument("--teacher", choices=sorted(TEACHERS), default=PREFERRED_TEACHER, help="for rows without one")
    export.add_argument(
        "--dataset", type=Path, required=True, help="the SFT rows annotations.json numbers, unannotated"
    )
    export.add_argument("--annotations", type=Path, required=True, help="annotations.json of rationale-annotate")
    export.add_argument("--training-file", type=Path, required=True, help="the annotated dataset the model trained on")
    export.add_argument("--replay", type=Path, nargs="+", required=True, help="the recipe's replay files")
    export.add_argument("--out-dir", type=Path, required=True)
    export.set_defaults(handler=run_export_release)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "query" and (args.samples < 1 or args.workers < 1):
        raise SystemExit("--samples and --workers must be at least 1")
    if args.command == "select-lowpass" and args.nonteacher_rows < 1:
        raise SystemExit("--nonteacher-rows must be at least 1")
    if args.command == "prepare-fresh" and args.pilot_size < 0:
        raise SystemExit("--pilot-size cannot be negative")
    if args.command == "select-fresh" and (args.samples < 1 or args.max_chars <= 0):
        raise SystemExit("--samples and --max-chars must be positive")
    args.handler(args)
    return 0
