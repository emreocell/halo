Docs over Priors: evaluation artifacts
=======================================

Small result files behind the numbers in the writeup and the submission manifest.
Model: rc-next2 (LoRA on mistralai/Ministral-3-8B-Instruct-2512-BF16). Seed 42 is the
shipped adapter; seed 43 is the control. Metric: CodeUpdateArena documented UPass
(the answer passes under the new API and fails under the old one), TEST half,
307 items x 3 sampling seeds (0 1 2) = 921 samples per model.
Paired tests are clustered by API (51 APIs on TEST, 54 on DEV); a printed p of
0.0000 means p < 1e-4.

round3_REPORT.md
    Round-3 report (NVIDIA Brev H100, Dec 7-8 2026): candidates C1 and C2, gate
    table, selection outcome (nothing selected, rc-next2 ships unchanged) and the
    report-only second looks. Host names and private paths removed.
round3_PREREG.md
    Round-3 pre-registration with amendments A1-A4 and the A1.3 outcome note,
    timestamped before the data each amendment governs. Host names and private
    paths removed.

judge_h100/   Judge command on one H100 (Brev), public halo:hopper-1.3.0 image,
              base and adapters in the same job queue, adapters as local folders
              (the "model" field shows the folder they were mounted at).
    summary_base_test_s0-2.json            base: 389/921 = 42.24 (sd 0.75)
    summary_rc-next2-s42_test_s0-2.json    seed 42: 514/921 = 55.81 (sd 1.54)
    summary_rc-next2-s43_test_s0-2.json    seed 43: 500/921 = 54.29 (sd 2.12)
    paired_base_vs_s42.txt                 base vs seed 42, paired
    paired_base_vs_s43.txt                 base vs seed 43, paired
    paired_h200base_vs_h100base.txt        stored H200 base run vs H100 base run
    paired_h200s42_vs_h100s42.txt          stored H200 seed-42 run vs H100 seed-42 run
    summary_hub_s42_test_s0.json           the published adapter loaded by Hub id
                                           (emreocell/docs-over-priors-ministral3-8b-lora,
                                           revision fcbb57a6), seed 0 only: 173/307 = 56.35,
                                           the same count as the local-folder seed-0 run

retrain_h100/ Retraining check on one H100 (Brev, Dec 9), public halo:hopper-1.3.0 image, no
              token on the machine. Adapters trained by competition/train.sh are judged with
              the judge command (TEST, seeds 0 1 2) and compared with the judge_h100/ runs.
    summary_retrain-dec8_test_s0-2.json    adapter from the Dec 8 end-to-end train.sh run
                                           (bytes differ from the shipped one): 534/921 = 57.98 (sd 1.49)
    summary_retrain-pinned_test_s0-2.json  adapter from train.sh with the dataset commit and
                                           base revision pinned (Dec 9 run, 6,979 rows, same
                                           sha256, train_runtime 2,149 s): 522/921 = 56.68 (sd 0.57)
    summary_hub_s42_test_s0-2.json         the published adapter loaded by Hub id (revision
                                           739d0a1e, same adapter file as fcbb57a6): 514/921,
                                           all 921 completions identical to the local-folder run
    paired_base_vs_retrain-dec8.txt        base vs Dec 8 retrain
    paired_base_vs_retrain-pinned.txt      base vs pinned retrain
    paired_s42_vs_retrain-dec8.txt         shipped seed 42 vs Dec 8 retrain
    paired_s42_vs_retrain-pinned.txt       shipped seed 42 vs pinned retrain
    paired_s42_vs_hub.txt                  shipped seed 42 (local folder) vs Hub id

judge_h200/   The earlier judge-command run on one H200 (Modal), same command.
    base-test-s012-summary.json            base: 406/921 = 44.08
    rcnext2-s42-test-s012-summary.json     seed 42: 519/921 = 56.4
    paired_test_judgebase_vs_rcnext2.txt   base vs seed 42, both from this run (+ .json)
    paired_test.txt                        two cross-run comparisons: an earlier base
                                           sample (41.4) vs seed 42, and the previous
                                           candidate rc-next seed 42 vs rc-next2 seed 42
    paired_test_base_vs_rcnext2.json       first comparison above, full output
    paired_test_rcnext-s42_vs_rcnext2.json second comparison above, full output

selection/    Round-3 selection inputs and decision (CUA DEV, 328 items x 3 seeds = 984).
    DECISION.json                          the stage-1 decision record
    rule1_brev-c1-s42.json                 selection rule 1 (as amended in A3) for C1
    rule1_brev-c2-s42.json                 the same for C2 (not eligible: failed a gate)
    cua_base_vs_rc-next2-s42.json          paired CUA DEV, base vs seed 42
    cua_c1-s42_vs_rc-next2-s42.json        paired CUA DEV, C1 vs seed 42
    cua_c2-s42_vs_rc-next2-s42.json        paired CUA DEV, C2 vs seed 42

limits_gates/
    limits_brev.json                       gate limits re-anchored on the Brev base run
                                           (written before any candidate was sampled)
    gates_brev-c1-s42.json                 every gate for C1
    gates_brev-c2-s42.json                 every gate for C2

untouched_h100/
    results.json                           second run of the untouched safety set on
                                           Brev (300 prompts x code and plain system
                                           prompts; counts and exact McNemar tests only,
                                           no model outputs)

Not included: model completions and the injection evaluation set.

further_experiments/   Report-only analyses after the ship decision (Dec 9-10, pre-registered),
              computed with API-cluster bootstrap intervals (10,000 draws, seed 20261209)
              and sign-flip or exact McNemar p-values. The shipped adapter is unchanged.
    headline_ci.json            API-clustered 95% intervals of the judge_h100 run:
                                seed 42 +13.6 [+9.6, +17.5], seed 43 +12.1 [+7.9, +16.3]
    prompt_study.json           TEST cells under three system prompts (standard, training,
                                docs-first+rationale), Holm-corrected primary contrasts
    prompt_study_gates.json     injection eval and fresh items under the docs-first prompt
    ablations.json              no-injection and docs-only ablations against seed 42
    qwen3_cua.json              Qwen3-8B base vs two adapters trained on the same file, TEST
    qwen3_injection_fresh.json  the same adapters on the injection eval and fresh items
    qwen3_safety.json           the same adapters on HarmBench, XSTest, the untouched set and
                                behind a documentation block
