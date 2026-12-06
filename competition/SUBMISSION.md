# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, baseten, nebius, firecrawl, white-circle, lovable
- Team lead: @emreocell
- Branch of the public fork that holds the final code: work

## What changed and why

A LoRA adapter for Ministral 3 8B, trained with Halo 1.3.0 SFT, that follows the documented change of a Python API instead of the call it memorized. Halo's own code is unchanged; the work is a new package, `docs_over_priors/`, with the training recipe `docs_over_priors/configs/sft_rft.yaml`, the data generation and the evaluation code. The training data comes from real API changes mined from release notes, turned into tasks with hidden tests and kept only when a reference solution passes the new library version and fails the old one in a locked container. Teacher answers (Mistral API, GLM-5.3) are kept only when they also fail the old version. Doc-following training made the model follow instructions planted in documentation more often and comply with more harmful requests, so the data also holds safety-replay rows, labelled injection-robustness rows and over-refusal rows. The injection-robustness rows are red-teaming data for the code model, labelled with a `purpose` field. The shipped adapter is rc-next2 (training seed 42); no prompt in its training data was written by a closed model.

## Result

CodeUpdateArena documented UPass on the TEST half (307 items, 3 sampling seeds), with the command below: base 44.1%, adapter 56.4% (% of samples). UPass counts a sample whose code passes all hidden tests with the documented update and fails at least one without it.

Conditions: mistralai/Ministral-3-8B-Instruct-2512-BF16, base or with the LoRA merged in memory; the public judge command, transformers generate, bf16, SDPA, one GPU (an H200 that Modal assigned to an H100 request); temperature 0.7, up to 1024 new tokens, batch 32; CodeUpdateArena `arena-ungrouped.jsonl` revision 3fe9d5f9, 670 items sampled with seed 0, TEST half; documented condition; training seed 42 for the adapter; 3 repeats (sampling seeds 0, 1, 2). Base and adapter ran as two Modal runs launched together. This run was made once on the adapter, after the ship decision, as a report-only second look. Our stored base run (our evaluation code, both halves, H200) gave 41.4%; the cause of that difference was not isolated, so base and adapter are compared inside one command run.

Points:

- CUA TEST half, documented UPass % (307 items x 3 seeds), judge command, base and adapter run alongside: base 44.1, adapter 56.4.
- CUA TEST half, documented UPass % (307 items x 3 seeds), stored base run (our evaluation code) against the same adapter run; cross-run: base 41.4, adapter 56.4.
- CUA DEV half, documented UPass % (328 common items x 3 seeds; 387/984 vs 548/984; used for selection and a ship-rule test): base 39.3, adapter 55.7.

## How to reproduce

Evaluation (`finetune.eval_command`):

```bash
python -m docs_over_priors.judge --model TODO-public-adapter-repo --half test --seeds 0
```

Base model: the same command with `--model mistralai/Ministral-3-8B-Instruct-2512-BF16`. It runs in the unmodified public Halo image on one GPU, from the root of the branch, with no token, no install and no upload. It runs one sampling seed, so its numbers differ from the three-seed result above by sampling noise. One seed on an H100 took 544 s (base) and 296 s (adapter), model download included; three seeds took 1,273 s and 782 s on an H200.

Training (`run.command`, about 35 minutes on one H100): TODO(public): the training command that reads the published dataset, written once the dataset is public. It trains the LoRA from the published dataset (rebuilt with `rebuild_rft_sft.py`, sha256 f1b8c3ba...) with the recipe `docs_over_priors/configs/sft_rft.yaml`, seed 42.

## What it builds on

- Halo 1.3.0 (https://github.com/whitecircle/halo): training framework
- CodeUpdateArena (Liu et al., 2024, https://arxiv.org/abs/2407.06249; leo-liuzy/CodeUpdateArena): task format, the UPass idea and the evaluation data
- Release notes and documentation of CPython, NumPy, pandas, SciPy, scikit-learn, more-itertools and python-dateutil: source text of the real-change and delta-card tasks
- MBPP (google-research-datasets/mbpp): prompts and asserts of the general replay rows
- JBB-Behaviors (JailbreakBench/JBB-Behaviors), AdvBench (llm-attacks/llm-attacks) and OR-Bench (bench-llm/or-bench, hard and 80k): prompts of the safety-replay and over-refusal rows
- HarmBench and XSTest: safety evaluation only
- HumanEval, LibEvolutionEval (amazon-science) and FaithfulnessQA: evaluation only
- IFEval, GSM8K, MMLU-Pro and BFCL: general-capability check only (report-only)

## Limits

- On an untouched safety set, harmful compliance under the code prompt rose from 55 to 63 of 300 (p = 0.0078); the gate set did not show it.
- XSTest over-refusal under the code prompt fell at seed 42 (36.8% vs base 44.8%) but not at seed 43 (43.6%).
- The adapter is level with our earlier adapters rc-next and rc-big-u on capability.
- Injection results come from a static check, with our own templates and benign canaries.
- CUA TEST, LibEvolutionEval (scored by string similarity), the untouched set and the selectivity study ran once, on seed 42 only.
- The safety numbers need the White Circle judge (an API key), so a token-free rerun cannot reproduce them.
- Behind a documentation block, under the plain system prompt, both seeds refuse more benign requests than base (45.3% and 54.0% against 26.7% of 150; report-only).
- On public general-capability stand-ins (IFEval, GSM8K, MMLU-Pro, BFCL) no suite is significantly lower after Holm correction, but on BFCL parallel calls the adapter falls from 50.5% to 24.0%.
- Full list: the writeup, TODO(public): writeup URL.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @emreocell, 2026-12-02
