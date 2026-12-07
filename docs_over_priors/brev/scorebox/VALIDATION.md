# Scorebox validation

**Parity checked on 2026-12-07** in image `e1d627c6` on `webioo` (4 GB, 4 CPUs, one worker). The two checks named in PREREG A1.3 reproduce exactly. Each CUA case differs from its archive in one sample; the rc-next2 one is in the undocumented condition, the base one on a `torch.Tensor.view` item.

| Case | Archived score | Scorebox rescore | Per-item comparison |
| --- | ---: | --- | --- |
| rc-next2 seed 42 CUA DEV, documented UPass | 548/984 | 548/984 | 1 of 1,968 samples differs (undocumented condition) |
| rc-next2 seed 42 HumanEval, pass@1 | 130/162 | 130/162 | Identical |
| Base CUA DEV, documented UPass | 387/984 | 388/984 | 1 of 1,968 samples differs (documented, torch item) |

## Historical inputs and archived verdicts

Paths below are relative to `_results/`. The historical JSONL carries both completions and verdicts. `rc-next2-train/JOURNAL.md` records the two seed-42 gate results. The base source is listed in `rc-next2-train/analysis/dev_counts.py`.

| Case | Archive | SHA-256 |
| --- | --- | --- |
| rc-next2 CUA | `rc-next2-train/modal/completions_cua-dev.jsonl` | `a7b4215a219ff7149a585750ae1b3182d384f322cdfb65320d3a004c8c2ae7e1` |
| rc-next2 HumanEval | `rc-next2-train/modal/completions_humaneval.jsonl` | `a4ff7c84c5b04b3a2297733a5b187371c368bb5fc7ebb8f8c2f06122266a0268` |
| Base CUA | `final-recipe/evals/completions_base.jsonl` | `fa7f35c1c667fafb3c64dfbc5eeeb666d9726cc36e38a3be9a229b0f41a92a1c` |
| CUA common-item table | `rc-next2-train/analysis/dev_counts.json` | `c6b926e730a8315069755071c8feb9c51a7efddc2a236ba08dd58bf0ef5d7e59` |

Both CUA archives have 328 common DEV items, 656 condition/item rows and 1,968 answers across both conditions. Their archived documented UPass flags match the common-item table for every sample. HumanEval has 162 item rows. The historical adapter preserved every answer at its item ID, condition and sample index in all three checks.

## Docker preflight and smoke

- `webioo` Docker 29.9.2 reported 10,535,043,072 bytes available on the only data filesystem. The amd64 registry manifest for `public.ecr.aws/whitecircle/halo:hopper-1.3.0` had 14,572,775,293 bytes of compressed layers before extraction or scorer dependencies. Its digest was `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. No Windows Docker installation was available. The exact image was left unbuilt, so its size, historical gate runtimes and per-item differences are unmeasured.
- On `webioo`, the locked launcher ran the unchanged HumanEval reference checker and adapter with 162 empty synthetic answers on the installed `verifykit/py312` base. It produced 162 `no_code` verdicts in 50 seconds. The temporary smoke image measured 190,711,285 bytes. This used a different base and established launcher operation only. The smoke image, containers and scratch files were removed.
- The archived model answers were treated as data for conversion. No archived answer executed and no Modal job ran.

Keep the execution gates pending under Amendment A1.3 until the exact-image parity checks in the [build and validation instructions](README.md) pass.
