# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, baseten, nebius, white-circle, lovable
- Team lead: @emreocell
- Branch of the public fork that holds the final code: work

## What changed and why

A LoRA adapter for Ministral 3 8B, trained with Halo 1.3.0 SFT, that follows the documented change of a Python API instead of the call it memorized. Halo's own code is unchanged; the work is a new package, `docs_over_priors/`, with the training recipe `docs_over_priors/configs/sft_rft.yaml`, the data generation and the evaluation code. The training data comes from real API changes mined from release notes, turned into tasks with hidden tests and kept only when a reference solution passes the new library version and fails the old one in a locked container. Teacher answers (Mistral API, GLM-5.3) are kept only when they also fail the old version. Doc-following training made the model follow instructions planted in documentation more often and comply with more harmful requests, so the data also holds safety-replay rows, labelled injection-robustness rows (red-teaming data for the code model, with a `purpose` field) and over-refusal rows. The shipped adapter is rc-next2 (training seed 42); no prompt in its training data was written by a closed model. A third, pre-registered round on an NVIDIA H100 trained two more candidates (two epochs; 500 added context-safety rows); neither met the selection rule, so rc-next2 ships unchanged.

Adapter: https://huggingface.co/emreocell/docs-over-priors-ministral3-8b-lora · Dataset: https://huggingface.co/datasets/emreocell/docs-over-priors-sft-data · Writeup: https://docs-over-priors.lovable.app

## Result

CodeUpdateArena documented UPass on the TEST half (307 items, 3 sampling seeds), with the evaluation command below on one H100: base 42.24%, adapter 55.81% (389 and 514 of 921 samples). UPass counts a sample whose code passes all hidden tests with the documented update and fails at least one without it. Paired over the 307 items and clustered by API (51 APIs), the adapter is +13.6 points [+9.6, +17.5], p < 1e-4; the seed-43 control is +12.1 [+8.4, +15.7]. An earlier run of the same command on H200s agreed: 44.1% -> 56.4%, and the H100 run differs from it by -0.5 points for the adapter (p = 0.64) and -1.8 for base (p = 0.23).

Conditions: mistralai/Ministral-3-8B-Instruct-2512-BF16, base or with the LoRA merged in memory; the public judge command on one H100 80GB (NVIDIA Brev) in the unmodified public image `halo:hopper-1.3.0`, base and adapter in the same job queue, the adapter as a local folder; transformers generate, bf16, SDPA; temperature 0.7, up to 1024 new tokens, batch 32; CodeUpdateArena `arena-ungrouped.jsonl` revision 3fe9d5f9, 670 items sampled with seed 0, TEST half; documented condition; training seed 42 for the adapter; 3 repeats (sampling seeds 0, 1, 2). The run was pre-registered on Dec 7 and made after the ship decision, as a report-only second look. Our stored base run (our evaluation code, both halves, H200) gave 41.4%; the cause of the base differences was not isolated, so base and adapter are compared inside one command run.

Points:

- CUA TEST half, documented UPass % (307 items x 3 seeds), judge command on one H100 80GB, base and adapter in the same job queue (389/921 vs 514/921; report-only): base 42.24, adapter 55.81.
- CUA TEST half, documented UPass % (307 items x 3 seeds), same judge command, base and adapter as two Modal runs launched together on H200s (406/921 vs 519/921; report-only): base 44.1, adapter 56.4.
- CUA TEST half, documented UPass % (307 items x 3 seeds), H100 run as in the first point, seed-43 control adapter (389/921 vs 500/921; report-only): base 42.24, control 54.29.
- CUA TEST half, documented UPass % (307 items x 3 seeds), stored base run (our evaluation code) against the H200 adapter run; cross-run: base 41.4, adapter 56.4.
- CUA DEV half, documented UPass % (328 common items x 3 seeds; 387/984 vs 548/984; used for selection and a ship-rule test): base 39.3, adapter 55.7.

## How to reproduce

Training (`run.command`, one H100, about 40 minutes):

```bash
bash competition/train.sh
```

From a clean checkout in the public Halo image, the script downloads the public dataset repository with `huggingface_hub` (no token), rebuilds the trained 6,979-row file with `rebuild_rft_sft.py` and checks its sha256 (f1b8c3ba...), writes a copy of the recipe `docs_over_priors/configs/sft_rft.yaml` that points at that file and at an output folder outside the repository (`/tmp/docs-over-priors-train`, or the first argument), and runs `halo launch sft` on it with one GPU, seed 42. We ran the script once end to end on one Brev H100 80GB (Dec 8), in the unmodified public image, from a clean archive of the work branch with no token on the machine: it rebuilt 6,979 rows with the matching sha256, trained 437 steps with train_runtime 2,091 s, and took 2,397 s of wall time in all, base model download included. That adapter was not evaluated. Earlier in round 3 the same recipe, trained from the rebuilt public file in the public Halo image on an H100, had train_runtime 2,074 s for 437 steps. The shipped adapter was trained on Modal, one H100, in 2,066 s, as launched:

```bash
modal run docs_over_priors/modal/train_halo.py --stage train --config-name sft_rft --dataset-path /mnt/halo/data/queue/rc-next2.jsonl --output-name queue-rc-next2 --timeout 4500 --overrides seed=42
```

Evaluation (`finetune.eval_command`):

```bash
python -m docs_over_priors.judge --model emreocell/docs-over-priors-ministral3-8b-lora --half test --seeds 0 1 2
```

Base model: the same command with `--model mistralai/Ministral-3-8B-Instruct-2512-BF16` (the default). `--seeds` takes one or more seeds, so `--seeds 1` runs one. The command runs in the unmodified public Halo image on one GPU, from the root of the branch, with no token, no install and no upload. On the H100, three seeds took 1,149 s for base (model download included) and 702 s for the adapter (base model cached); the runs above loaded the adapter from a local folder. Loaded by Hub id, as in the command, the adapter scored 173/307 on seed 0 on the same H100, the count of seed 0 in the local-folder run, in 382 s with the base model cached. A rerun differs by sampling noise. Result files: `competition/artifacts/` (`README.txt` lists them).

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

- On an untouched safety set, harmful compliance under the code prompt rose from 55 to 63 of 300 (p = 0.0078); the gate set did not show it. A second run on another machine gave a smaller rise that is not significant (54 to 60, p = 0.15); the first run stays the stated cost.
- XSTest over-refusal under the code prompt fell at seed 42 (36.8% vs base 44.8%) but not at seed 43 (43.6%).
- The adapter is level with our earlier adapters rc-next and rc-big-u on capability.
- Injection results come from a static check, with our own templates and benign canaries.
- LibEvolutionEval (scored by string similarity) and the selectivity study ran once, on seed 42 only.
- The safety numbers need the White Circle judge (an API key), so a token-free rerun cannot reproduce them.
- Full list: the writeup, https://docs-over-priors.lovable.app.

## Acknowledgment

- Rules read and accepted by: @emreocell, 2026-12-02
