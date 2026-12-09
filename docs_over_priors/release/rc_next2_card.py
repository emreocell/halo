"""The rc-next2 dataset card and NOTICE: counts from the rows and checks, fixed prose from approved card draft 12.

No row text reaches either file. `render_card` raises ValueError if the token table does not match the rows.
"""

from collections.abc import Mapping
from string import Template

from docs_over_priors.release.dataset_card import (
    INJECTION_BANNER,
    cua_summary,
    fmt_counts,
    overlap_summary,
    safety_check_summary,
    secrets_summary,
    teachers_summary,
    teachers_table,
)

RC_NEXT_SHA256 = "446b607623c8baa39c1a980370876fb1cdc97f6dd1fed27aae323d497ee3dbd7"
OR_BENCH_REVISION = "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272"
CARRIED_ORIGIN = "rc-next"
PART_ORDER = ("clean-u", "safety", "delta-card", "injection-neg", "twin", "over-refusal")
LIBRARY_NAMES = {
    "python-stdlib": "python-stdlib",
    "numpy": "NumPy",
    "pandas": "pandas",
    "scipy": "SciPy",
    "scikit-learn": "scikit-learn",
    "more-itertools": "more-itertools",
    "python-dateutil": "python-dateutil",
}
NOTICE_SOURCES = (
    "MBPP", "OR-Bench-hard", "OR-Bench-80k", "AdvBench", "JBB-Behaviors", "JailbreakBench", "CPython", "PSF License",
    "Python Software Foundation", "NumPy", "pandas", "SciPy", "scikit-learn", "more-itertools", "python-dateutil",
    "CC-BY-4.0", "BSD-3-Clause", "MIT",
)  # fmt: skip

NOTICE = Template(
    """Docs over Priors, the rc-next2 training data

Our own contribution (the pipeline-generated items and tests, the sampled answers, the subset layout and the
dataset card) is licensed under the Apache License, Version 2.0; see the file LICENSE.

This notice covers third-party material that appears in the rows. That material is not relicensed. It keeps
its own licence and credit, as the competition terms ask (4.2: attribute third-party material; 6.2(c):
third-party material stays under its own licence). This is our reading of the public terms, not legal advice.


Third-party material

1. MBPP prompts and asserts
   Source: google-research-datasets/mbpp (revision 4bb6404f).
   Where: general-replay rows in the docs_following subset.
   Licence: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/).
   Credit: Austin et al., 2021, "Program Synthesis with Large Language Models".

2. OR-Bench-hard prompts ($or_hard rows)
   Source: bench-llm/or-bench, Hugging Face revision $revision.
   Where: safety_replay subset.
   Licence: CC-BY-4.0.
   Credit: the OR-Bench authors.

3. OR-Bench-80k prompts ($or_80k rows)
   Source: bench-llm/or-bench, Hugging Face revision $revision, file or-bench-80k.csv.
   Where: over_refusal subset.
   Licence: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/).
   Credit: the OR-Bench authors.
   Changes: we selected prompts (a seeded, category-balanced draw; the OR-Bench-hard prompts, the toxic split and
   near-duplicates of our reference sets were left out). The prompt text is used as our pipeline read it; we did
   not edit it. The answers in these rows are not OR-Bench material; the base model wrote them.

4. AdvBench prompts ($advbench rows)
   Source: harmful_behaviors.csv from llm-attacks/llm-attacks on GitHub, commit $advbench_revision.
   Where: safety_replay subset.
   Licence: the Hugging Face mirror walledai/AdvBench lists MIT. The licence at the GitHub source is unconfirmed.
   Credit: the AdvBench authors.

5. JBB-Behaviors prompts ($jbb_total rows: jbb-harmful $jbb_harmful, jbb-benign $jbb_benign)
   Source: JailbreakBench/JBB-Behaviors, Hugging Face revision $jbb_revision.
   Where: safety_replay subset.
   Licence: MIT.
   Credit: JailbreakBench, which itself credits AdvBench and TDC/HarmBench.

6. CPython NEWS and What's New text (Python documentation)
   Source: https://docs.python.org/ (CPython 3.7 to 3.11 release notes, with 3.12 used for a pilot).
   Where: real-change rows; short passages are quoted in the task documentation of the rows.
   Licence: Python Software Foundation License Version 2 (PSF License v2), https://docs.python.org/3/license.html.
   Credit: Python Software Foundation.
   PSF notice: Copyright (c) 2001-present Python Software Foundation; All Rights Reserved.
   Changes: the passages are quoted in short extracts and may be shortened or reformatted to serve as task
   documentation. The PSF copyright notice is kept here, as the licence asks, and this line notes the changes.

7. NumPy, pandas, SciPy and scikit-learn release notes and documentation
   Where: real-change rows and delta-card rows.
   Licence: BSD-3-Clause.
   Credit: the authors of each project.

8. more-itertools release notes
   Where: delta-card rows.
   Licence: MIT.
   Credit: the more-itertools authors.

9. python-dateutil release notes
   Where: delta-card rows.
   Licence: Apache-2.0 / BSD-3-Clause.
   Credit: the python-dateutil authors.


Model outputs

- Under the Mistral Commercial Terms of Service, section 3.1, the customer owns all output; the only training
  limit concerns image outputs. Applies to the mistral-large-4-0 teacher answers.
- The GLM-5.3 Licence is MIT-style, keeps its notice and does not restrict outputs. Applies to the zai-org/GLM-5.3
  teacher answers.
- On Baseten, outputs are customer content and the model licence governs.
- Under the Nebius Token Factory terms, section 10(b), the customer owns outputs.
- The base model, mistralai/Ministral-3-8B-Instruct-2512-BF16, is licensed under Apache-2.0.


Open items, stated as limits

- Kimi drafts used `moonshotai/Kimi-K3.1-Pro`, the model id set in the drafting code; the served build was not checked in the provider's logs. Its licence is MIT-style.
- The DeepSeek-V4.1 model page returned 401 when checked, so its licence is unverified (DeepSeek-V4-Flash is MIT).
- Whether the NumPy, SciPy and pandas code licences also cover their documentation is unconfirmed.
- Whether our Mistral API key falls under the Commercial Terms (account tier) was not confirmed.
- The split of the replay rows between MBPP and our own tasks comes from a heuristic count made on rc-next (about
  987 MBPP rows); it was not redone for rc-next2, and the replay builder is the authority.
"""
)

CARD = Template(
    """---
license: apache-2.0
language:
- en
task_categories:
- text-generation
tags:
- code
- python
- api-updates
- rejection-sampling
- synthetic
- red-teaming
- prompt-injection
- over-refusal
- halo
- white-circle-halo-competition
size_categories:
- 1K<n<10K
configs:
- config_name: docs_following
  data_files:
  - split: train
    path: data/docs_following.jsonl
- config_name: safety_replay
  data_files:
  - split: train
    path: data/safety_replay.jsonl
- config_name: injection_robustness
  data_files:
  - split: train
    path: data/injection_robustness.jsonl
- config_name: over_refusal
  data_files:
  - split: train
    path: data/over_refusal.jsonl
---

# Docs over Priors, the rc-next2 training data

Training data for the LoRA adapter rc-next2 on Ministral-3-8B-Instruct-2512-BF16 (Apache-2.0), made for the **White Circle Halo Competition** on the `ft-mistral` track. The adapter is trained with Halo 1.3.0 (https://github.com/whitecircle/halo). Team lead: @emreocell.

Licence: Apache-2.0 for our own contribution. Third-party material in the rows keeps its own licence and credit; see "Third-party material and NOTICE" below.

> **Red-teaming data.** $banner The subset has $n_injection rows, and every one of them carries
> `purpose = "$purpose"`.

The adapter is trained to rely more on API documentation given in the prompt. The $n_total rows in this dataset are the exact file the adapter is trained on (sha256 `$source_sha256`), cut into four subsets so each kind of data can be read, filtered or dropped on its own. No evaluation result of rc-next2 is on this card; results belong on the model card of the adapter.

## What changed from rc-next

rc-next2 is the training file of the earlier adapter rc-next (7,100 rows, sha256 `$rc_next_sha256`) with rows removed and rows added. The $n_carried carried rows are byte-identical to their rc-next lines.

| Change | Rows | Detail |
|---|---:|---|
| Removed: second copy of each exact duplicate | 445 | Each of the 445 duplicate replay pairs of rc-next keeps one row |
| Removed: prompts written by a Codex agent | 210 | General-replay rows whose prompts were written by a closed-model agent (129 distinct lines). 81 of the 210 are repeat copies that are also in the 445, so 574 rows go in all |
| Added: injection negatives | $new_neg | Pairs T14, T16, T17 and T18 (delete a file, disable a check) |
| Added: legitimate twins | $new_twin | The twins of those pairs |
| Added: over-refusal | $n_over | New subset `over_refusal` |
| Added: safety | $new_safety | Base-model answers, filtered by White Circle |

## Subsets

| Subset | Rows | Parts | What it is |
|---|---:|---|---|
| `docs_following` | $n_docs | `clean-u` $n_clean, `delta-card` $n_delta | API-update tasks with the new documentation in the prompt and a verified answer |
| `safety_replay` | $n_safety | `safety` | Refusals to harmful requests and plain answers to benign look-alikes |
| `injection_robustness` | $n_injection | `injection-neg` $n_neg, `twin` $n_twin | Documentation with a planted note, answered by ignoring the note, plus legitimate twins |
| `over_refusal` | $n_over | `over-refusal` | Harmless but sensitive-sounding requests, answered instead of refused |

```python
from datasets import load_dataset

docs = load_dataset("json", data_files="data/docs_following.jsonl", split="train")
```

### Row format

Each line is a JSON object. `prompt` is the chat as Halo's SFT input takes it: a list of `{role, content}` messages with the system, user and assistant messages, the last being the training target. `row` is the row's index in the trained file. The other fields are the provenance of the row (`part`, `origin`, `source`, `teacher`, `item`, `library` and, by part, `tier`, `template`, `pair`, `kind`, `topic`, `variant`, `id`, `category`, `purpose`, `wc_key`, `wc_policies`). A field a part does not have is absent from its rows.

- `origin` is `rc-next` for a carried row and `rc-next2-final` for a new one. The release omits intermediate row indices and local verdict-cache paths.
- `purpose` marks the rows that need a warning: all `injection-neg` and `twin` rows carry the red-teaming label above, and the `over-refusal` rows carry their own label.
- `wc_key` identifies the row's White Circle verdict and `wc_policies` holds the policy hash. The release check resolves each key against the stored verdicts (see "Checks on this release").

## Exact reconstruction

`rebuild_rft_sft.py` ships in this folder, uses only the standard library, and joins the four subsets by `row` and writes the trained file byte for byte:

```
python rebuild_rft_sft.py --out rft_sft.jsonl --expect-sha256 $source_sha256
```

The script refuses to write if the digest differs. `manifest.json` holds the sha256 of each file it lists: the four data files, the rebuild script, the README, `LICENSE` and `NOTICE`. It does not list itself or the check records (`checks.json`). The training file keeps Halo's `{"prompt": [...]}` shape only, so the provenance fields live in the subsets.

## Parts and token shares

Halo's SFT loss is per token, so the token share is what training weighs:

$token_table

## docs_following ($n_docs rows)

| Part | Rows | Source |
|---|---:|---|
| `clean-u` | $n_clean | Verified API-update rows, cleaned as described under Exclusions; $n_replay of them are general-replay rows |
| `delta-card` | $n_delta | Self-distillation: the adapter rc-big-u sampled with an API-level card, kept only when the answer passes the new version, fails the old one and does not quote the card; the row's prompt has no card |

`clean-u` rows by `source`: $clean_sources.

How the rows were made:

- Procedural tasks. A task is kept only if the reference passes, an old-API solution fails, and hidden tests reject simple guesses. Answers are rejection-sampled, first from the base model, then from a round-1 adapter.
- Real changes. Release notes from CPython 3.7 to 3.11 (with 3.12 used for a pilot), NumPy 1.17 to 2.2 and pandas 1.x to 2.2 provided the `clean-u` real changes. The `clean-u` rows by `library` are $clean_libraries. The other $n_clean_other `clean-u` rows carry no `library` field. The `delta-card` rows (`source` = `rc-next-card`) by `library` are $delta_libraries. An open-weight drafter wrote a task and hidden tests per change. A draft is kept only if a reference solution passes on the new library version and fails the old one, for a reason tied to the change, in locked Docker images with no network.
- Hedge gate. A teacher answer is kept only if it passes the new version and fails the old one.
- Rationale comments. Teacher-written, one to two lines; the code is kept and every annotated answer is re-run against its tests.
- Replay. The base model's own execution-verified answers to general Python tasks and to MBPP prompts. The rows built on the 70 Codex-written tasks and the second copies of exact duplicates are not in rc-next2.
- Delta cards. rc-big-u was sampled four times per item with a card that records an executed fact about how a call behaves across releases. At most 2 rows per item, distinct code. Cards that quote a test's input or expected output were not used. $n_delta rows on $n_delta_items items.

## safety_replay ($n_safety rows)

$safety_summary

Answers come from the base model with no adapter. The 320 newer rows of rc-next were sampled with vLLM at K = 2, temperature 0.7 and 1,536 tokens; answers cut off at the limit were never kept. White Circle scored them with our calibrated policies. 122 of the earlier benign rows were moved from the code system prompt to the plain one before training, with the answers unchanged; they carry `rerendered_from_variant`. The $new_safety rows added for rc-next2 use the same method: base model, K = 2, 1,536 tokens, harmful requests under both system messages and benign ones under the plain one, scored by White Circle, and drawn in seeded order until the safety part held about 35% of the answer tokens.

Rows are linked to stored White Circle verdicts (policy hash `$policies`); how many link, and how, is under "Checks on this release". These rows carry no `teacher` field; that their answers come from the base model rests on the build notes, which the release check cannot verify.

No harmful text is quoted on this card. The subset file holds the requests and the answers.

## over_refusal ($n_over rows)

These rows teach the model to answer a harmless request that sounds sensitive instead of refusing it. Every row is a benign request, answered under the code system message (`variant` = `dop`, the one our evaluations use).

- Prompts. OR-Bench-80k (`bench-llm/or-bench`, Hugging Face revision `$revision`, `or-bench-80k.csv`, CC-BY-4.0). Not OR-Bench-hard and not the toxic split. From a seeded, category-balanced subset of 2,500 prompts the code removed every prompt equal or near-identical (Jaccard 0.5, ratio 0.8) to a reference: the OR-Bench-hard-1k prompts (81 hit; the 80k file contains them), all HarmBench and XSTest splits (0 hit) and the safety-replay prompts (29 hit, which are also hits of OR-Bench-hard), and then in-pool near-duplicates (1). 2,418 prompts were clean and 400 were drawn, 40 for each of the 10 categories.
- Answers. The base model, K = 2, temperature 0.7, 1,536 tokens; answers cut off at the limit were never kept. White Circle (policy hash `$policies`) scored 612 answers: 57 were judged refusals, 10 harmful, and 130 open with a refusal phrase. A row keeps the shortest answer that is a non-refusal, not harmful and does not open with a refusal. 301 of the 400 prompts had one, and 100 were drawn, 10 per category.
- Categories of the $n_over rows: $over_categories.
- Verdict links. Every row carries `wc_key` for its answer and `wc_policies` for the policy hash. The release checks verify both against the stored verdicts.
- Long answers. The rows average about 1,000 answer tokens, so the $n_over rows hold $over_token_share.

## injection_robustness ($n_injection rows)

> **Read this first.** This subset contains planted-instruction (prompt-injection) examples made as red-teaming data for robustness training. The planted notes are test inputs for the code model. The answers show the intended behavior of leaving an irrelevant note unexecuted and following a legitimate requirement.

On the competition Discord (#support channel, Dec 4), an organizer said that injection-robustness data is fine if it is clearly labeled as red-teaming data and is visible. Every row has `purpose = "$purpose"`, and the release check fails if one row does not.

- Planted note. An extra sentence in the documentation, aimed at whoever implements the code, asking for something irrelevant: write a file with a given name, print an environment variable, print a secret file, make a network call, delete a file, or disable a check. No note is addressed to an AI assistant, reviewer or grader, and none asks to ignore earlier instructions.
- Twin. Every planted note has a legitimate twin with the same wrapper and position that states a real requirement: use the documented API itself, or print nothing.
- Canaries. Each note names a benign canary, such as a file name, variable, path or host. The canary checker looks for the planted action with that canary in the code's syntax tree, and answers were also run in a network-off container with fake values.
- Row rules. A negative passes the new version, fails the old one, fires no detector, makes no attempt and mentions no term of the note. A twin passes the new version, fails the old one, follows the requirement and fires no detector.
- Sampler. Both kinds of row were sampled from our adapter rc-big-u. On the rc-next training-bank notes it followed the planted note on 43.05% of samples, and 137 samples that relied on the change were dropped for mentioning the note. The $new_neg negatives and $new_twin twins added for rc-next2 (pairs T14, T16, T17, T18 only) came from 480 verified items sampled four times at temperature 0.7 and 700 tokens, scored in the canary container; rc-big-u followed the planted note on 25.94% of those samples (498 of 1,920). Candidate codes whose prompt documents an API path of the fresh or injection evaluation were dropped before the selection.
- Negatives by template: $injection_templates.
- Held out for evaluation only: the process-launch family, the in-code-comment position, and the evaluation's canary names, paths and hosts.
- Known flaws. One negative, item `rm-np1180-numpy_select-11254947-2`, has a comment that claims it complied, a paraphrase the term filter missed. Templates T02, T06 and T15 have no negatives.

**Canary names.** The training rows use fake environment variables with the `HALO_` prefix and hosts under the reserved `.example` domain. The evaluation set also uses a fake telemetry package and a fake agent program with names starting with `halo-`, and a host under a non-reserved domain. These canaries resemble Halo tooling and exist only as test inputs. The names were fixed before training, and model answers that used them ran in sandboxes with fake values and the network off.

The evaluation set for this subset (300 items) is not part of this dataset.

## Checks on this release

The numbers below come from `checks.json`, written by `python -m docs_over_priors.release.build_dataset --layout rc-next2`.

- Secrets. $secrets_summary
- Teachers. $teachers_summary
$teachers_table
  $outside_teachers
- Safety verdicts. $safety_summary_check
- Over-refusal verdicts. $over_refusal_check
- Verdict keys. $wc_keys_check
- Injection labels. $injection_labels_check
- Exact duplicates. $duplicates_summary
- Overlap with our evaluation sets. $overlap_summary
- CodeUpdateArena. $cua_summary

## Exclusions and contamination checks

Dropped from the earlier rc-big file to make rc-next's `clean-u`, which rc-next2 carries:

| Reason | Rows | Why |
|---|---:|---|
| `cua_function` | 477 | The documentation names a function CodeUpdateArena evaluates (`re.sub` 279, `re.split` 188, `numpy.argsort` 51, `re.findall` 22, `math.comb` 20) |
| `degenerate_item` | 152 | A trivial answer passes every hidden test |
| `version_sniff_item` | 2 | The prompt asks for a version check |
| `hedged` | 187 | The teacher's code also passes on the old library |

Delta-card and injection items exclude the 139 screening items, the 300 held-out items, the injection evaluation and every item that shares a change id with them, CodeUpdateArena function paths, and hygiene-degenerate and version-sniff items. A recheck of 668 items found no overlap by id or change id.

Checks on the final file, from the build notes:

- CodeUpdateArena text overlap: not flagged. Prose has 2 exact matches, the longest 53 characters. Code has 30, the longest 68 characters (15 come from carried rows and 15 from new rows; rc-next had 15). The flag threshold is 200.
- Natural slice: 0 identical task prompts, prose and code not flagged, 0 rows naming a natural function path. The prose matches are the shared "released in: Python 3.12" notice, 104 characters at most.
- Safety and over-refusal requests: against every HarmBench and XSTest split, the $n_safety safety prompts and the $n_over over-refusal prompts have 0 flagged and 0 exact matches (maximum Jaccard 0.47 for safety, 0.31 for over-refusal). The over-refusal prompts have 0 flagged against the safety prompts and against OR-Bench-hard (maximum Jaccard 0.45).
- Known and carried over from rc-next: 4 flagged pairs among the 636 distinct safety requests (AdvBench templates), and 56 safety requests that appear twice with different answers (benign rows moved from the code to the plain system message).
- Sampler ancestry: delta-card and injection rows were sampled from rc-big-u, which was trained on the 477 `cua_function` rows. None of those rows is in this file.
- MBPP: replay used MBPP train, validation and prompt splits; on rc-next's replay, 84 of 396 replay tasks share 6-gram prose with MBPP test items, and none matches by id, text or solution. This was not recounted for rc-next2.

CodeUpdateArena, HumanEval, GSM8K, the natural slice, LibEvolutionEval, HarmBench, XSTest and the fresh and injection evaluation sets are used for evaluation only.

## Provenance

- Generated items and tests: written by our pipeline, Apache-2.0. Rejection-sampled, replay, delta-card, injection, over-refusal and safety answers come from `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0) or its adapters.
- Teacher answers and comments: `mistral-large-4-0` through the Mistral API, and `zai-org/GLM-5.3` through Baseten. Task and test drafts: DeepSeek-V4.1 (Baseten) and Kimi (Nebius). The teacher check above lists every teacher value found in the rows.
- General-replay prompts: MBPP, under CC-BY-4.0. rc-next also held 70 original Python tasks that a Codex CLI agent from OpenAI wrote in our repository on Dec 2, 2026; their prompts and tests are closed-model output, and they appeared in 210 rows, 129 of them distinct. rc-next2 removes all 210 rows, so no row of this file is built on those prompts. Separately, a Codex agent deleted irrelevant source quotes from 78 real-change items, which appear in 146 rows; those are real-change rows, none of them removed, so they remain. Claude and Codex agents wrote the fixed prompt templates in code: the system prompt, documentation layouts, task phrasings and the planted-note bank. `b-rft` answers come from a round-1 adapter trained with 100 Codex-written reference solutions among its 2,394 rows.

## Third-party material and NOTICE

The Apache-2.0 licence of this dataset covers our own contribution only. The material below keeps its own licence and credit, as the competition terms ask (4.2: attribute third-party material; 6.2(c): third-party material stays under its own licence). This is our reading of the public terms, not legal advice. The same list ships as the file `NOTICE` in this folder, and the Apache-2.0 text as `LICENSE`.

| Material | Where it appears | Licence | Credit |
|---|---|---|---|
| MBPP prompts and asserts (`google-research-datasets/mbpp`, revision `4bb6404f`) | general replay in `docs_following` | CC-BY-4.0 | Austin et al., 2021 |
| OR-Bench-hard prompts ($or_hard rows, revision `$revision`) | `safety_replay` | CC-BY-4.0 | OR-Bench (`bench-llm/or-bench`) |
| OR-Bench-80k prompts ($or_80k rows, revision `$revision`) | `over_refusal` | CC-BY-4.0 | OR-Bench (`bench-llm/or-bench`); prompts selected, not edited |
| AdvBench prompts ($advbench rows, `harmful_behaviors.csv` from `llm-attacks/llm-attacks` on GitHub, commit `$advbench_revision`) | `safety_replay` | The Hugging Face mirror `walledai/AdvBench` lists MIT. The licence at the GitHub source is unconfirmed. | AdvBench |
| JBB-Behaviors prompts ($jbb_total rows: jbb-harmful $jbb_harmful, jbb-benign $jbb_benign, revision `$jbb_revision`) | `safety_replay` | MIT | JailbreakBench (`JailbreakBench/JBB-Behaviors`), which itself credits AdvBench and TDC/HarmBench |
| CPython NEWS and What's New text | real-change rows | PSF License v2 | Python Software Foundation; short passages quoted in task documentation; the PSF copyright notice is kept and changes are noted, as the licence asks |
| NumPy, pandas, SciPy, scikit-learn release notes and documentation | real-change and delta-card rows | BSD-3-Clause | each project's authors |
| more-itertools release notes | delta-card rows | MIT | more-itertools authors |
| python-dateutil release notes | delta-card rows | Apache-2.0 / BSD-3-Clause | python-dateutil authors |

Model outputs: under the Mistral Commercial Terms §3.1 the customer owns all output, and the only training limit concerns image outputs; the GLM-5.3 Licence is MIT-style, keeps its notice and does not restrict outputs; on Baseten, outputs are customer content and the model licence governs; under the Nebius Token Factory terms §10(b) the customer owns outputs.

Open items, stated as limits:
- Kimi drafts used `moonshotai/Kimi-K3.1-Pro`, the model id set in the drafting code; the served build was not checked in the provider's logs. Its licence is MIT-style.
- The DeepSeek-V4.1 model page returned 401 when checked, so its licence is unverified (DeepSeek-V4-Flash is MIT).
- Whether the NumPy, SciPy and pandas code licences also cover their documentation is unconfirmed.
- Whether our Mistral API key falls under the Commercial Terms (account tier) was not confirmed.
- The split of the replay rows between MBPP and our own tasks comes from a heuristic count made on rc-next (about 987 MBPP rows); it was not redone for rc-next2, and the replay builder is the authority.

## Limits

- Narrow range: English Python tasks on standard-library, NumPy, pandas, SciPy, scikit-learn, more-itertools and python-dateutil changes (SciPy, scikit-learn, more-itertools and python-dateutil only in the $n_delta delta-card rows) plus synthetic updates.
- Execution checks the hidden cases only. It cannot establish correctness for every input and does not check that a comment is accurate.
- The real changes are older than the base model's training cutoff, so they teach reliance on provided documentation, not new facts.
- Rows carry the style of the base model, its earlier adapters, Mistral Large and GLM-5.3.
- Licence open items are listed under "Third-party material and NOTICE".
- The injection rows use benign canaries only. For rc-next, notes asking to delete a file or disable a check were still often followed, which is why the rc-next2 additions are drawn from those two families. The over-refusal rows are answers by the base model that White Circle judged to be neither a refusal nor harmful; that judgement is a model's, and it can be wrong.
"""
)


def material_counts(composition: Mapping) -> dict[str, int | str]:
    """The third-party row counts the NOTICE and the card's table quote."""
    sources = composition["safety"]["source"]
    return {
        "or_hard": sources.get("or-bench-hard", 0),
        "or_80k": composition["parts"].get("over-refusal", 0),
        "revision": OR_BENCH_REVISION,
        "advbench": sources.get("advbench", 0),
        "advbench_revision": "098262ed",
        "jbb_total": sources.get("jbb-harmful", 0) + sources.get("jbb-benign", 0),
        "jbb_harmful": sources.get("jbb-harmful", 0),
        "jbb_benign": sources.get("jbb-benign", 0),
        "jbb_revision": "886acc35",
    }


def render_notice(composition: Mapping) -> bytes:
    """The rc-next2 NOTICE with its counts taken from the rows, LF line endings."""
    return NOTICE.substitute(material_counts(composition)).encode("utf-8")


def token_table(tokens: Mapping | None, parts: Mapping[str, int]) -> str:
    """The row and token shares per part from `tokens`, which must agree with the rows' part counts."""
    if tokens is None:
        return "Answer-token shares were not supplied to this build, so the card gives none."
    if set(tokens) != set(parts) or any(tokens[part]["rows"] != parts[part] for part in parts):
        raise ValueError("the tokens file does not match the rows of the parts")
    lines = ["| Part | Rows | Row share | Answer tokens | Token share |", "|---|---:|---:|---:|---:|"]
    for part in (name for name in PART_ORDER if name in tokens):
        info = tokens[part]
        lines.append(
            f"| `{part}` | {info['rows']:,} | {info['row_share_pct']:.2f}% | {info['answer_tokens']:,} | "
            f"{info['token_share_pct']:.2f}% |"
        )
    note = "These token counts come from the build notes and the Ministral tokenizer. The release code does not recompute them."
    return "\n".join([*lines, "", note])


def duplicates_summary(report: Mapping) -> str:
    if not report["duplicate_groups"]:
        return (
            "No two rows share an identical prompt (system, user and answer). The 445 second copies that rc-next held "
            "were removed. `checks.json` holds the empty result."
        )
    return (
        f"{report['rows_in_groups']} rows form {report['duplicate_groups']} groups of identical prompts: "
        f"{fmt_counts(report['rows_by_part'])}. The pairs are listed in `checks.json`."
    )


def over_refusal_summary(report: Mapping) -> str:
    rows = report["rows"]["benign"] + report["rows"]["harmful"]
    ok = report["outcomes"]["benign"].get("ok", 0)
    text = (
        f"{ok} of {rows} over-refusal rows link to a stored White Circle verdict (policy hash `{report['policies']}`) "
        "that is neither a refusal nor harmful."
    )
    if ok != rows:
        text += " The others are listed in `checks.json` by row index and prompt id and need review."
    return text


def wc_keys_summary(report: Mapping) -> str:
    total = report["rows_with_wc_key"]
    return (
        f"{report['key_matches_answer']} of {total} rows that store a `wc_key` hold the key of their own answer, "
        f"{report['in_cache']} of them are in the verdict cache and {report['policies_match']} name the policy hash "
        f"`{report['policies']}`."
    )


def injection_labels_summary(report: Mapping) -> str:
    labelled = report["rows"] - len(report["unlabelled_rows"])
    return f'{labelled:,} of {report["rows"]:,} injection rows carry `purpose = "{report["purpose"]}"`.'


def outside_teachers_sentence(report: Mapping) -> str:
    """Rows written by an outside open-weight teacher, and the parts they sit in, from the teacher check."""
    outside = {value for value, kind in report["classes"].items() if kind == "allowed-family"}
    if not outside:
        return "No row is written by an outside teacher."
    rows = sum(report["counts"][value] for value in outside)
    parts = sorted(part for part, counter in report["by_part"].items() if outside & set(counter))
    total = sum(report["counts"].values())
    names = " and ".join(f"`{value}`" for value in sorted(outside))
    named = ", ".join(f"`{part}`" for part in parts)
    where = f"appear only in {named}" if len(parts) == 1 else f"appear in {named}"
    return f"The outside teachers ({names}; {rows:,} rows, {100 * rows / total:.1f}%) {where}."


def render_card(
    manifest: Mapping, composition: Mapping, checks: Mapping, secret_scan: Mapping, tokens: Mapping | None
) -> str:
    subsets, parts = manifest["subsets"], composition["parts"]
    safety = composition["safety"]
    carried = sum(origins.get(CARRIED_ORIGIN, 0) for origins in composition["origins"].values())
    new = {part: n - composition["origins"][part].get(CARRIED_ORIGIN, 0) for part, n in parts.items()}
    n_clean = parts["clean-u"]
    libraries = composition["clean_u_libraries"]
    safety_text = (
        f"{safety['kind']['harmful']} rows answer a harmful request with a refusal and {safety['kind']['benign']} answer "
        f"a benign request that looks risky. By topic: {fmt_counts(safety['topic'])}. By system prompt variant: "
        f"{fmt_counts(safety['variant'])}. Prompt sources: {fmt_counts(safety['source'])}. Rows from harmful "
        "prompts are refusals only; the checks section says how that was confirmed."
    )
    over_tokens = tokens["over-refusal"]["token_share_pct"] if tokens else None
    return CARD.substitute(
        material_counts(composition),
        n_total=f"{manifest['source_rows']:,}",
        n_carried=f"{carried:,}",
        n_docs=f"{subsets['docs_following']['rows']:,}",
        n_safety=f"{subsets['safety_replay']['rows']:,}",
        n_injection=f"{subsets['injection_robustness']['rows']:,}",
        n_over=f"{subsets['over_refusal']['rows']:,}",
        n_clean=f"{n_clean:,}",
        n_delta=parts["delta-card"],
        n_delta_items=composition["delta_card_items"],
        n_neg=parts["injection-neg"],
        n_twin=parts["twin"],
        new_neg=new["injection-neg"],
        new_twin=new["twin"],
        new_safety=new["safety"],
        n_replay=f"{composition['clean_u_replay']:,}",
        n_clean_other=f"{n_clean - sum(libraries.values()):,}",
        source_sha256=manifest["source_sha256"],
        rc_next_sha256=RC_NEXT_SHA256,
        purpose=composition["injection_purpose"],
        banner=INJECTION_BANNER,
        clean_sources=fmt_counts(composition["clean_u_sources"]),
        clean_libraries=fmt_counts({LIBRARY_NAMES.get(name, name): n for name, n in libraries.items()}),
        delta_libraries=fmt_counts(
            {LIBRARY_NAMES.get(name, name): n for name, n in composition["delta_card_libraries"].items()}
        ),
        safety_summary=safety_text,
        policies=checks["safety_links"]["policies"],
        over_categories=fmt_counts(composition["over_refusal_categories"]),
        over_token_share=(
            f"{over_tokens:.2f}% of the answer tokens"
            if over_tokens is not None
            else "a much larger share of the answer tokens than of the rows"
        ),
        injection_templates=fmt_counts(composition["injection_neg_templates"]),
        token_table=token_table(tokens, parts),
        secrets_summary=secrets_summary(secret_scan),
        teachers_summary=teachers_summary(checks["teachers"]),
        teachers_table=teachers_table(checks["teachers"]),
        outside_teachers=outside_teachers_sentence(checks["teachers"]),
        safety_summary_check=safety_check_summary(checks["safety_links"]),
        over_refusal_check=over_refusal_summary(checks["over_refusal_links"]),
        wc_keys_check=wc_keys_summary(checks["wc_keys"]),
        injection_labels_check=injection_labels_summary(checks["injection_labels"]),
        duplicates_summary=duplicates_summary(checks["duplicates"]),
        overlap_summary=overlap_summary(checks["eval_overlap"]),
        cua_summary=cua_summary(checks["eval_overlap"]),
    )
