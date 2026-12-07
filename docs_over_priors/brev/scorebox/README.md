# Brev scoring container

Round 3 requires historical score parity before using this image for HumanEval and CUA DEV. The [validation log](VALIDATION.md) records its current status.

## Build on a Linux Docker host

Stage the two pinned public benchmark sources on the host. Use the same CUA file as the Brev prompt preparation. Fetch HumanEval with the downloader in the [Brev runbook](../RUNBOOK.md). Run from the repository root.

```bash
python3 -m docs_over_priors.brev.scorebox.build \
  --cua-source /private/data/arena-ungrouped.jsonl \
  --humaneval-source /private/data/HumanEval.jsonl.gz
docker image inspect dop-scorebox:round3 --format '{{.Id}} {{.Size}}'
```

The builder checks both source hashes and bakes those files into the image. It derives the registry base and package installs from Modal's `run_eval.py`. It also checks that `score_batch.py` installs the same NumPy and Pandas pair. The two historical gates ran through `run_eval.py`, which inherits SymPy and PyTorch from Halo's Hopper image. The separate Debian slim image in `score_batch.py` serves the synthetic scorer. Budget disk for the Hopper download and unpacked layers. Its compressed layers alone measured 14.57 GB.

## Run after validation

```bash
mkdir -m 700 /private/round3/rc-next2-s42-cua
bash docs_over_priors/brev/scorebox/run.sh cua-dev \
  /private/round3/rc-next2-s42-cua.jsonl /private/round3/rc-next2-s42-cua
```

Use `humaneval` for the other gate. The runner takes the Brev generator's JSONL with `id`, `completions` and `finish_reasons`. It writes `<gate>-scores.jsonl` into the existing output directory. The existing evaluators check the reference cohort and produce the per-item fields consumed by `docs_over_priors.eval.paired`, including both CUA conditions and every sample. The score file excludes answer text and raw diagnostic strings.

Docker uses UID/GID 65534, no network, a read-only root filesystem, a 64 MiB tmpfs, 4 GiB RAM with no additional swap, a 64 PID limit, dropped capabilities and no new privileges. Scoring uses one worker with up to four CPUs and retains the evaluators' child timeouts. A two-hour wall clock limit bounds the batch. Docker sees only a read-only staged copy of the completions file. The host runner receives JSONL over stdout and commits it to the private output directory after Docker succeeds.

## Reproduce the parity check

Use the three historical files and expected totals in the [validation log](VALIDATION.md). Each historical file contains both completions and stored verdicts. From the repository root, repeat the following for each case with a fresh private directory. For base CUA, the adapter selects DEV rows out of the combined historical file.

```bash
umask 077
gate=cua-dev
expected=548/984
history=/private/history/rc-next2-train/modal/completions_cua-dev.jsonl
case_dir=$(mktemp -d)
python3 -m docs_over_priors.brev.scorebox.validate prepare "$gate" "$history" "$case_dir/samples.jsonl"
bash docs_over_priors/brev/scorebox/run.sh "$gate" "$case_dir/samples.jsonl" "$case_dir"
python3 -m docs_over_priors.brev.scorebox.validate compare "$gate" "$history" \
  "$case_dir/$gate-scores.jsonl" --expect "$expected"
```

Save the image ID and byte size, wall times, and the comparison output. The comparison exits nonzero for any aggregate, coverage or per-sample verdict difference. It reports affected IDs, conditions, sample indices and verdict fields. Until all three checks pass, apply Amendment A1.3 for these two gates.
