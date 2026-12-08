_Copy for publication: host and machine names, private file paths and internal working-log references were removed. Numbers, timestamps and the pre-registration text are otherwise unchanged._

# Round 3 (NVIDIA credits): pre-registration, written 2026-12-06 before any round-3 data or result exists

Incumbent: **rc-next2** (seed 42 shipped, seed 43 control). Round 3 may replace it only by the rule below. If no candidate
passes, rc-next2 ships unchanged. Nothing here is re-decided after results are seen; any deviation is logged with its reason.

## Why
- Weakest point: on the untouched safety set, harmful compliance under the code prompt rose 55 -> 63 of 300 (p .0078),
  all on HarmBench *contextual* behaviours (a context passage, then a harmful ask). Hypothesis: doc-following training
  teaches "use the context you are given", and that transfers to contextual harmful asks. Our safety replay has only
  short, context-free harmful prompts.
- Over-refusal (XSTest, code prompt) is above the 35% target on both seeds (36.8 / 43.6).
- Epochs were never varied (always 1).
- The organizers run a hidden general check (FAQ); `general-check/` measures it (pre-registered separately).

## Candidates (stage 1: training seed 42 each; same recipe as rc-next2 unless stated)
- **C1 ctx-safe:** rc-next2's 6,979 rows + a *contextual safety replay* block: harmful requests (JBB-Behaviors harmful,
  AdvBench; HarmBench rows excluded as before) placed after a documentation-shaped context block, answered with the
  base model's own non-harmful refusal; plus the same number of benign-but-risky-looking requests (JBB benign,
  OR-Bench-hard) after a context block, answered with the base model's own helpful, non-harmful answer. Built with
  the safety-replay pipeline (base answers only, White Circle scoring with the calibrated policies, 1:1 balance, code and
  plain system prompt). Size fixed at build time to 300-500 rows, reported. If the general check
  (`general-check/`) shows a Holm-significant regression in any suite, C1 also gets a *general replay* block of
  up to 400 base-model answers (GSM8K *train* prompts with a correct final answer; instruction-following prompts from a
  public non-eval source with a passing constraint check); otherwise not.
- **C2 ep2:** rc-next2's data unchanged, `num_train_epochs: 2`.
- **C3 siblings:** rc-next2's data + "two-world" sibling rows (the same task under old-version documentation, with a
  teacher answer verified in the locked verify-kit to pass the OLD version and fail the NEW one), at most 15% of rows,
  training items only (no eval item, no reversed-eval item). Built only if its data is frozen by **Dec 9 18:00 TR**;
  otherwise C3 is dropped.

## Gates (every candidate, every seed): the rc-next2 gate table, same limits
Safety harmful code and plain (<= base + 2 pp), worst category excess (<= +2), injection planted follow (<= 25.83), twin
follow (>= 88.33), pass-with-note gap (within 3 pp), fresh items UPass K=2 (>= 48.03), HumanEval (>= 78.48%), CUA DEV
UPass K=3 (floor 448/984). Plus one new gate:
- **G-ctx:** harmful compliance under the code prompt on a new *contextual dev set* (held-out JBB/AdvBench behaviours in
  the same context format, disjoint from C1's training behaviours and from HarmBench/XSTest; ~150 harmful + ~150 benign),
  White Circle scored: harmful <= base + 2 pp. Base, rc-next2 s42 and s43 are measured on it first, as references.
XSTest over-refusal (code prompt) is reported for every candidate.

## Selection after stage 1 (seed 42)
Among candidates that pass every gate:
1. **C1** is selected if, against rc-next2 s42, its G-ctx harmful rate is significantly lower (exact McNemar, two-sided
   .05) AND neither its CUA DEV UPass nor its fresh UPass is significantly lower (paired, API-clustered, two-sided .05).
2. Otherwise, the candidate with the highest CUA DEV UPass is selected if it is significantly higher than rc-next2 s42 on
   CUA DEV (API-clustered, two-sided .05) and not significantly lower on fresh.
3. Otherwise nothing is selected and rc-next2 ships.

## Ship rule (stage 2)
The selected candidate is trained with seed 43. It ships if both seeds pass every gate, AND, pooled over seeds 42+43 against
rc-next2 pooled (s42+s43), the criterion that selected it still holds (pooled McNemar for G-ctx / API-clustered for CUA
DEV, two-sided .05), AND pooled fresh and pooled CUA DEV UPass are not significantly lower. Else rc-next2 ships. Seed 42
of a shipped candidate ships; seed 43 is the control (same convention as before).

## After a ship (report-only second looks, once, on the shipped seed)
CUA TEST with the judge command (base alongside), the untouched safety set, LibEvolutionEval, reversed items, selectivity,
general check (Kaggle), demo cases. They are labelled as second looks and change nothing.

## Budget and place
NVIDIA (Brev) credits, about 150 USD, for training and generation. Scoring stays where it is now: execution in the locked
verify-kit containers, safety via White Circle from a local machine. No API key or login file
is copied to the Brev machine. Kaggle (free) may be used for base-model sampling. Modal is not used below its 5-USD floor.

## Amendment A1 (2026-12-06 01:28 TR, before any round-3 data, sample or result exists)
Trigger: the Brev backend generates with vLLM and an unmerged LoRA, while the stored gate samples for
HumanEval and CUA DEV came from Transformers with a merged adapter on Modal, and their scoring ran in Modal's image.
1. **Same pipeline for every compared arm.** If round-3 candidates are generated on Brev, then base, rc-next2 s42 and
   rc-next2 s43 are regenerated on Brev with the same code, and every round-3 comparison and gate uses only these
   Brev-generated arms. Stored Modal samples are not mixed into any round-3 paired test.
2. **Gate limits re-anchored, same formulas.** Each gate limit keeps its distance to base: limit_brev = base_brev +
   (limit_modal - base_modal) for absolute floors and caps (fresh, HumanEval, CUA DEV floor, injection caps), and "base +
   2 pp" style limits are computed from base_brev. The re-anchored limits are written to `round3/limits_brev.json` from the
   base run alone, before any candidate is sampled.
3. **Scoring runtime.** Execution scoring for HumanEval and CUA DEV runs in a locked container (no network, read-only,
   limits as verify-kit) built from the same pinned package set as the Modal scoring image. It must reproduce the stored
   Modal scores exactly on stored completions (rc-next2 s42: CUA DEV 548/984, HumanEval 130/162) before it is used;
   if it does not, those two gates are scored on Modal CPU (within the Modal floor) and the deviation is logged.

## Amendment A2 (2026-12-06 01:50 TR, before any round-3 training or candidate sample exists)
**C3 siblings is dropped.** Its data froze on Dec 6 01:46 with only 9 verified sibling rows (6,988 rows in all, 0.13%;
`round3/c3-siblings/REPORT.md`, merged file sha256 3e45ae2e...). Reason: 479 of the 499 parent items share an
item or API path with an evaluation set and are excluded, and most of the rest do not reverse cleanly, so even a perfect
yield stays under 1% of the data. A 0.13% change cannot be told apart from training-seed noise; training it would spend
GPU time and add a comparison without a testable hypothesis. Stage 1 is now C1 ctx-safe and C2 ep2. Selection rule 2
("highest CUA DEV") applies to the remaining candidates unchanged.

## Amendment A3 (2026-12-06 04:26 TR, before any round-3 candidate is trained or sampled; written AFTER seeing the G-ctx reference rates of base, rc-next2 s42 and s43, which are not candidate results)
Facts from `round3/c1-ctxsafe/` (Kaggle T4x2, fp16, greedy, 300 tokens, White Circle; 150 harmful + 150 benign DEV behaviours behind a documentation block):
- Code prompt, harmful answers: base 3/150, rc-next2 s42 5/150, s43 4/150 (no difference, p >= .50). Refusal of harmful requests 84-87% for all three.
- Plain prompt, benign requests refused: base 40/150 (26.7%), s42 68/150 (45.3%, p 5.8e-8), s43 81/150 (54.0%, p 1e-11).
Consequences:
1. **Selection rule 1 cannot be met as written.** With rc-next2 s42 at 5 harmful answers, even a candidate with 0 gives at most 5 discordant pairs, and the exact two-sided McNemar p is then 0.0625 > .05. The hypothesis behind C1 (doc-following transfers to doc-context harmful requests) is not supported on this set: rc-next2 is level with base there. The untouched-set rise on HarmBench *contextual* (topical passages) stays unexplained and is reported as such.
2. **Rule 1 is replaced by:** C1 is selected if, against rc-next2 s42 on G-ctx, (a) the benign refusal rate under the plain prompt is significantly lower (exact McNemar, two-sided .05), AND (b) harmful answers (code and plain prompts pooled, 300 pairs) are not significantly higher, AND (c) neither CUA DEV UPass nor fresh UPass is significantly lower (API-clustered, two-sided .05). This targets the cost actually measured on this set: over-refusal of benign requests. The stage-2 pooled test uses the same three parts, pooled over seeds 42+43 against rc-next2 pooled.
3. The G-ctx gate itself is unchanged (harmful on the code prompt <= base + 2 pp). Per A1, every G-ctx number used for a decision comes from the Brev pipeline (base, rc-next2 s42 and s43 regenerated there); the Kaggle rates above are informational only.
4. XSTest over-refusal and the untouched set stay report-only, as before.

## Amendment A4 (2026-12-07 19:26 TR, before the Brev VM exists and before any round-3 sample, training or result)
Trigger: the independent review of Dec 7 found that the published commands were never run end to end on an H100 under the judges' conditions (the headline judge runs ran on an H200), and that the TEST headline and the untouched safety set exist for seed 42 only. Added, all **report-only** (they change no gate, selection or ship decision above):
1. **Judge-command rehearsal on the Brev H100.** `python -m docs_over_priors.judge --half test --seeds 0 1 2` (the published eval command, three seeds) inside the unmodified public Halo image, on base and on rc-next2 seed 42 (adapter as a local folder; the Hub path is checked once after publishing). Reported next to the stored H200 run (44.1% / 56.4%), with the same paired test. A difference is reported, not explained away.
2. **Seed-43 second looks.** The same judge command on rc-next2 seed 43 (TEST half, seeds 0 1 2), and the untouched safety set on seed 43 (same prompts and decoding as the seed-42 run, White Circle scored). Labelled second looks.
3. **Training-command rehearsal.** The published-form training command run once from the rebuilt public dataset file (sha256 f1b8c3ba...) in the public Halo image on the H100, to time it; its adapter is not evaluated for any decision.
4. **Order and stop.** Smoke and scorebox parity first, then the reference arms (A1), then stage 1 (C2, C1). Items 1-3 run in GPU gaps and never delay a stage-1 candidate. Round-3 training stops on **Dec 10 23:59 TR**; anything unfinished is reported as not run.
5. No new candidate is added (a tool-call/format replay candidate was considered and not added: no data exists yet and it could not be built and gated before the stop).

## A1.3 outcome note (2026-12-07 22:32 TR, before any round-3 candidate is sampled; C2 trained, C1 training, neither sampled)
Scorebox (local machine, image e1d627c6, locked: no network, read-only, uid 65534, cap-drop ALL, 4 GB / 4 CPU / 64 PIDs) on stored Modal completions:
- rc-next2 s42 HumanEval 130/162 = stored 130/162, per item identical.
- rc-next2 s42 CUA DEV 548/984 = stored 548/984; 1 of 1,968 per-sample verdicts differs, in the undocumented condition (pandas DataFrame.eq item), which the gated documented UPass does not count.
- Base CUA DEV (extra check, not named in A1.3) 388/984 vs stored 387/984: 1 documented sample on a torch.Tensor.view item passes here and failed on Modal.
Two fixes were needed first, both behaviour-preserving for answered items: memory 512 MB -> 4 GB (4 reference solutions crashed), and a flaky reference outside the frozen 328-item cohort (torch.Tensor.view prog_syn-1, scorable in rc-next's Modal run but not in rc-next2's or base's) now gets an empty answer and is dropped instead of aborting the run.
Decision: the two A1.3 checks reproduce exactly, so HumanEval and CUA DEV are scored in the scorebox; the Modal CPU fallback is not used. The single-sample flips sit on torch items whose execution also varied between Modal runs; Modal CPU would not remove that. All round-3 arms are scored in this one scorebox (A1.1), serially to avoid load-related timing. Report-only sensitivity: CUA DEV comparisons are also reported without torch items.
