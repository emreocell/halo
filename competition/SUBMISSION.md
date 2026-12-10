# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral · Team lead: @emreocell
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category and reference row (optimization tracks): not applicable (post-training track)
- Best-use tracks: modal, baseten, nebius, white-circle, lovable
- Branch of the public fork that holds the final code: work

## What changed and why

A Halo 1.3.0 LoRA for Ministral 3 8B that follows a documented Python API change instead of the call it memorized; the work is `docs_over_priors/`. Training answers must pass hidden tests on the new library version and fail them on the old one; safety-replay, labelled injection-robustness and over-refusal rows offset the side effects. Shipped: rc-next2, seed 42 · [adapter](https://huggingface.co/emreocell/docs-over-priors-ministral3-8b-lora) · [dataset](https://huggingface.co/datasets/emreocell/docs-over-priors-sft-data) · [writeup](https://docs-over-priors.lovable.app)

## Result

CodeUpdateArena documented UPass, TEST half (307 items × 3 seeds), one Brev H100, unmodified `halo:hopper-1.3.0`, base and adapter in one queue, temperature 0.7, up to 1024 new tokens: **base 42.24% → adapter 55.81%**, +13.6 points [+9.6, +17.5], API-clustered p < 1e-4; seed-43 control +12.1 [+7.9, +16.3]. Report-only, run after the ship decision.

Further experiments (report-only, pre-registered; `competition/artifacts/further_experiments/`): under the best documentation-first prompt base 51.4%, adapter 60.2%; without injection-robustness rows planted notes followed 28.8% (shipped 19.8%). Qwen3-8B on the same file: +15.0 and +13.2 on TEST, planted notes 19.0% → 5.5%, fresh real changes only +2.8.

## How to reproduce

Training (`run.command`, one H100, about 40 minutes; reruns: 58.0%, 56.7%): `bash competition/train.sh`

Evaluation (`finetune.eval_command`, one GPU, no token; base is the default `--model`): `python -m docs_over_priors.judge --model emreocell/docs-over-priors-ministral3-8b-lora --half test --seeds 0 1 2`

## What it builds on

Halo 1.3.0; CodeUpdateArena (Liu et al., 2024); release notes of seven Python libraries; MBPP, JBB-Behaviors, AdvBench, OR-Bench. Evaluation only: HarmBench, XSTest, HumanEval, LibEvolutionEval, FaithfulnessQA, IFEval, GSM8K, MMLU-Pro, BFCL.

## Limits

Untouched safety set, code prompt: harmful compliance 55 → 63 of 300 (p = 0.0078; rerun p = 0.15). More benign refusals behind documentation (45.3% vs 26.7%); BFCL parallel calls 50.5% → 24.0%.

## Acknowledgment

- Rules read and accepted by: @emreocell, 2026-12-02
