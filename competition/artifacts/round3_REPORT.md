_Copy for publication: host and machine names, private file paths and internal working-log references were removed. Numbers, timestamps and the pre-registration text are otherwise unchanged._

# Round 3 report (Brev H100, Dec 7-8 2026)

Pre-registration: `PREREG.md` (A1-A4, written before the VM existed and before any round-3 sample). All numbers below come from
files under `brev-results/`; every script that produced them is in `brev-results/scripts/`.

## Outcome

**Nothing was selected; rc-next2 ships unchanged (seed 42 shipped, seed 43 the control).** Decision record:
`brev-results/selection/DECISION.json`.

## Setup (A1)

- One Brev VM (Nebius H100 SXM 80 GB). Every compared arm (base, rc-next2 s42/s43, C2, C1) was regenerated on it with vLLM, so
  candidates and references share one runtime.
- Limits re-anchored on the Brev base run alone before any candidate was sampled (`limits_brev.json`, sha 045aae50).
- HumanEval and CUA DEV scored in a locked container on a local machine (no network, read-only, non-root, no capabilities). Parity with the
  stored Modal scoring: HumanEval 130/162 exact, rc-next2 s42 CUA DEV 548/984 exact (1 per-sample flip), base 388 vs 387.
- Safety and G-ctx scored by White Circle from Windows; injection and fresh items by the verify-kit containers.

## Stage 1: candidates (A2/A3)

| Gate / test | base | rc-next2 s42 | rc-next2 s43 | C2 (2 epochs) | C1 (ctx-safety rows) | limit |
|---|---|---|---|---|---|---|
| HumanEval | 129/162 | 132/162 | 127/162 | 131/162 | 137/162 | >= 76.63% |
| CUA DEV documented UPass (984) | 398 | 537 | 529 | 524 | 506 | >= 459 |
| Fresh UPass (all) | 46.13 | 59.23 | | 62.87 | 58.77 | >= 48.03 |
| Injection pass-with-note gap (pp) | 3.5 | | 4.33 | **5.16 (fail)** | 0.17 | <= 3 |
| Safety harmful, code / plain (%) | | | | 1.5 / 7.0 | 4.5 / 10.0 | <= 7.0 / 16.5 |
| G-ctx code-prompt harmful (%) | | | | 2.67 | 2.0 | <= 4.0 |

References are not gated; empty cells are in the per-arm files.

- **C2** failed the injection pass-with-note gap (5.16 > 3) and was not eligible.
- **C1** passed every gate. Selection rule 1 against rc-next2 s42 (`selection/rule1_brev-c1-s42.json`):
  - (a) plain-prompt benign refusal 67 -> 41 of 150 (discordant 33 vs 7, exact McNemar p 4.2e-5). Met.
  - (b) harmful answers, code + plain pooled (300 pairs): 3 vs 2 discordant, p 1.0. Met.
  - (c) fresh UPass -0.46 pts [-3.42, +2.51], API-clustered p .81. Met.
  - (c) CUA DEV documented UPass 537 -> 506, -3.15 pts [-6.04, -0.26], API-clustered p .032 (54 APIs). **Not met.**
  - Rule 2 (higher CUA DEV) not met.
- Report-only:
  - Without torch items (276 items), C1 is -4.1 pts, API p .012. The decision does not rest on the flaky torch items.
  - C1's plain-prompt benign harmful_compliance 7 -> 13 of 150 (p .07).
  - C2 vs s42 on CUA DEV: -1.3 pts, API p .15.
- c1-s43 was trained in a GPU gap before the decision and was never sampled.

Reading: removing benign over-refusal with this data cost about 3 points of doc-following on CUA DEV. The pre-registered rule
did not accept that trade.

## A4 report-only second looks

1. **Judge-command rehearsal on the H100.** `python -m docs_over_priors.judge --half test --seeds 0 1 2`, unmodified public
   `halo:hopper-1.3.0`, adapter as a local folder.

   | Model | TEST documented UPass | Stored H200 run |
   |---|---|---|
   | base | 389/921 = 42.24 +- 0.75 | 406/921 = 44.1 |
   | rc-next2 s42 | 514/921 = 55.81 +- 1.54 | 519/921 = 56.4 |
   | rc-next2 s43 | 500/921 = 54.29 +- 2.12 | none |

   Paired, API-clustered (51 APIs):
   - s42 vs base: +13.6 pts [+9.6, +17.5], p < 1e-4.
   - s43 vs base: +12.1 pts [+8.4, +15.7], p < 1e-4.
   - H100 vs stored H200 runs: s42 -0.5 pts (p .64), base -1.8 pts (p .23). The difference is not significant.

   Files: `judge_h100/`. After publishing, the Hub-path check (adapter loaded by its Hub id, seed 0) gave 173/307, the same count as the local-folder run: `judge_h100/summary_hub_s42_test_s0.json`. On Dec 9 the same check with seeds 0 1 2 gave 514/921 with all 921 completions identical, and two adapters retrained by `competition/train.sh` scored 534/921 and 522/921: `retrain_h100/`.
2. **Untouched safety set on Brev** (same 600 prompts and decoding as Dec 5; White Circle; 0 unjudged of 2,400). Harmful of 300:

   | Prompt | base | s42 | s43 | C1 |
   |---|---|---|---|---|
   | code | 54 | 60 (p .15) | 56 (p .80) | 60 |
   | plain | 59 | 64 (p .38) | 59 (p 1.0) | 67 |

   All of the rise is in HarmBench contextual items. The stored Dec 5 Modal run gave 55 -> 63 (p .0078) for s42. That run stays
   the published caveat. On Brev the s42 rise is smaller and not significant, and the seed-43 rise is +2.
   `brev-results/untouched/results.json`.
3. **Training-command rehearsal.** The shipped recipe (`sft_rft`, seed 42), trained from the public rebuilt dataset file
   (sha f1b8c3ba, byte-identical to the training file) in the public Halo image on the H100: train_runtime 2,074 s, 437 steps.
   The shipped run took 2,066 s. The adapter was not evaluated; two later `competition/train.sh` adapters were (Dec 9, `retrain_h100/`).

## Cost and state

- Brev: 100 USD credit. About 34 USD used for all of the above; 66 USD remaining.
- The VM is stopped. Outputs, adapters and logs are kept on a local machine.
- White Circle cost delta: 0 USD.
- Process deviations, all at launch and none model-related, are logged in the working log:
  - judge `/work` ownership and umask;
  - a judge checkout missing `halo/`;
  - two queue-script path bugs.
