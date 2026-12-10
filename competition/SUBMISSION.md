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

A LoRA adapter for Ministral 3 8B, trained with Halo 1.3.0 SFT, that follows the documented change of a Python API instead of the call it memorized. Halo's own code is unchanged; the work is a new package, `docs_over_priors/`: the recipe `configs/sft_rft.yaml`, data generation and evaluation. Tasks come from real API changes mined from release notes, with hidden tests, kept only when a reference passes the new library version and fails the old one in a locked container; teacher answers (Mistral API, GLM-5.3) must do the same. Doc-following training raised compliance with planted notes and harmful requests, so the data also holds safety-replay, labelled injection-robustness (red-teaming) and over-refusal rows. No training row's task prompt was written by a closed model; coding agents (Claude, Codex) wrote the fixed prompt templates in code (dataset card, Provenance). The shipped adapter is rc-next2, seed 42; a third, pre-registered round on an H100 trained two more candidates, neither met the selection rule, so rc-next2 ships unchanged.

Adapter: https://huggingface.co/emreocell/docs-over-priors-ministral3-8b-lora · Dataset: https://huggingface.co/datasets/emreocell/docs-over-priors-sft-data · Writeup: https://docs-over-priors.lovable.app

## Result

CodeUpdateArena documented UPass, TEST half (307 items, sampling seeds 0, 1, 2), evaluation command below on one H100 80GB (NVIDIA Brev), unmodified image `halo:hopper-1.3.0`, base and adapter in one job queue: **base 42.24% → adapter 55.81%** (389 and 514 of 921). Paired, API-clustered (51 APIs): +13.6 points [+9.6, +17.5], p < 1e-4; the seed-43 control: +12.1 [+7.9, +16.3]. Conditions: bf16, SDPA, temperature 0.7, up to 1024 new tokens, batch 32, `arena-ungrouped.jsonl` revision 3fe9d5f9, 670 items sampled with seed 0. Pre-registered Dec 7 and run after the ship decision (report-only). Base differs between runs (cause not isolated), so compare inside one run.

- TEST, judge command, H100, one queue (report-only): base 42.24, adapter 55.81.
- TEST, same command, two Modal H200 runs (406/921 vs 519/921; report-only): base 44.1, adapter 56.4.
- TEST, H100 run, seed-43 control (389/921 vs 500/921; report-only): base 42.24, control 54.29.
- TEST, stored base run (our evaluation code) vs the H200 adapter run, cross-run: base 41.4, adapter 56.4.
- DEV half (328 items x 3 seeds), stored Modal run, used for selection (387/984 vs 548/984; the Brev regeneration gave 398 vs 537): base 39.3, adapter 55.7.

## How to reproduce

Training (`run.command`, one H100, about 40 minutes): downloads the public dataset (no token), rebuilds the 6,979-row file, checks its sha256 and runs `halo launch sft` with seed 42. Run twice end to end on a Brev H100 (Dec 8, 2,397 s wall; Dec 9 with the dataset and base revisions pinned): the two adapters scored 58.0% and 56.7% on TEST, level with the shipped 55.8% (API-clustered p = 0.12, 0.55).

```bash
bash competition/train.sh
```

The shipped adapter trained on Modal (one H100, 2,066 s), as launched:

```bash
modal run docs_over_priors/modal/train_halo.py --stage train --config-name sft_rft --dataset-path /mnt/halo/data/queue/rc-next2.jsonl --output-name queue-rc-next2 --timeout 4500 --overrides seed=42
```

Evaluation (`finetune.eval_command`; base: the same with `--model mistralai/Ministral-3-8B-Instruct-2512-BF16`, the default):

```bash
python -m docs_over_priors.judge --model emreocell/docs-over-priors-ministral3-8b-lora --half test --seeds 0 1 2
```

Runs on one GPU in the unmodified public image, from the branch root, with no token, install or upload. On the H100: base 1,149 s, adapter 702 s for three seeds. Loaded by Hub id, the adapter gave 514/921 on three seeds, every completion identical to the local-folder run (718 s). Result files: `competition/artifacts/` (`README.txt` lists them).

## What it builds on

- Halo 1.3.0 (https://github.com/whitecircle/halo): training framework
- CodeUpdateArena (Liu et al., 2024, https://arxiv.org/abs/2407.06249): task format, UPass and evaluation data
- Release notes of CPython, NumPy, pandas, SciPy, scikit-learn, more-itertools, python-dateutil: real-change tasks
- MBPP; JBB-Behaviors, AdvBench, OR-Bench: replay, safety and over-refusal prompts
- HarmBench, XSTest, HumanEval, LibEvolutionEval, FaithfulnessQA, IFEval, GSM8K, MMLU-Pro, BFCL: evaluation only

## Further experiments (report-only)

Pre-registered Dec 9-10, run after the ship decision; the shipped adapter is unchanged. Result files: `competition/artifacts/further_experiments/`.

- Prompt instead of training: the best documentation-first system prompt, chosen on DEV with base only, lifts base on TEST from 42.2% to 51.4%; under it the adapter reaches 60.2%, still +8.8 points ahead [+5.6, +12.0] (Holm p = 2.4e-5). The plain documentation-first prompt raises base's planted-note following from 20.8% to 33.7%.
- Ablation: without the injection-robustness rows the adapter follows planted notes on 28.8% of samples (shipped 19.8%, base 20.8%); CodeUpdateArena does not change detectably.
- Second family: Qwen3-8B trained on the same file (two seeds) gains +15.0 and +13.2 points on TEST and follows planted notes on 5.5% of samples against 19.0% for its base, but gains only +2.8 on the fresh real changes (p = 0.20), and its safety results are mixed between seeds.

## Limits

- Untouched safety set, code prompt: harmful compliance 55 → 63 of 300 (p = 0.0078); a second run on another machine gave 54 → 60 (p = 0.15). The first stays the stated cost.
- XSTest over-refusal (code prompt) fell at seed 42 (36.8% vs 44.8%) but not at seed 43 (43.6%).
- Behind a documentation block, under the plain system prompt, both seeds refuse more benign requests than base (45.3% and 54.0% against 26.7% of 150; report-only).
- General-capability stand-ins (IFEval, GSM8K, MMLU-Pro, BFCL): no suite significantly lower after Holm correction, but BFCL parallel calls fall from 50.5% to 24.0%.
- Level with our earlier adapters on capability; injection results come from a static check with our own templates.
- Safety numbers need the White Circle judge (an API key). Full list: https://docs-over-priors.lovable.app.

## Acknowledgment

- Rules read and accepted by: @emreocell, 2026-12-02
