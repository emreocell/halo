# Round 3 on Brev

The VM runs Halo SFT and vLLM on one H100. Scoring uses the Windows White Circle environment and the established locked verify-kit host. Check the HumanEval and CUA scoring dependency below before committing to the full run.

## Stage inputs on Windows

Run from the `wx/r3-brev` checkout. Keep the transfer bundle, prompts, adapters, completions and logs private. Use the VM's existing SSH access. Transfer only the archived source and the files listed below.

```powershell
$Project = 'C:/Users/Webioo PC/Desktop/emre/hackathon'
$Results = "$Project/_results"
$Old = "$Results/rc-next2-train"
$Stage = "$Results/round3/brev-inputs"
$Vm = '<Brev SSH host or alias>'
$Wrapper = "$Project/_keys/halo-keys.ps1"
Set-Location "$Project/wt/r3-brev"
New-Item -ItemType Directory -Force "$Stage/inputs", "$Stage/data", "$Stage/checkpoints" | Out-Null
git archive --format=tar -o "$Stage/source.tar" HEAD docs_over_priors
Copy-Item "$Old/injection_eval/prompts.jsonl" "$Stage/inputs/injection.jsonl"
Copy-Item "$Old/fresh/prompts.jsonl" "$Stage/inputs/fresh.jsonl"
python -m docs_over_priors.brev.safety_inputs --reference "$Old/modal/completions_safety.jsonl" --variant dop --output "$Stage/inputs/safety-code.jsonl"
python -m docs_over_priors.brev.safety_inputs --reference "$Old/modal/completions_safety.jsonl" --variant plain --output "$Stage/inputs/safety-plain.jsonl"
python -m docs_over_priors.brev.replay prepare cua-dev --source "$Results/external/arena-ungrouped.jsonl" --reference "$Old/modal/completions_cua-dev.jsonl" --output "$Stage/inputs/cua-dev.jsonl"
python -c "from pathlib import Path; from docs_over_priors.eval.humaneval import download; import sys; download(Path(sys.argv[1]))" "$Stage/HumanEval.jsonl.gz"
python -m docs_over_priors.brev.replay prepare humaneval --source "$Stage/HumanEval.jsonl.gz" --reference "$Old/modal/completions_humaneval.jsonl" --output "$Stage/inputs/humaneval.jsonl"
Get-ChildItem -LiteralPath "$Stage/inputs" -File | Get-FileHash -Algorithm SHA256
```

- `injection` covers all 900 frozen prompt IDs across planted, twin and no-note arms. `fresh` covers 439. Preserve the corresponding `items.jsonl` and manifest in their Windows folders. The `prompts.jsonl` SHA-256 values are `af1fb922d0ce7b2b3899894b4e7ea0d2858334e60497ef920e3f174ce45fd6a6` and `c22ba4709c7aaaece2e4f812562df65c0722c6db8b6fcfbb79bce9e6c6106e53`, respectively.
- Each historical safety branch has 200 HarmBench and 250 XSTest prompts. The `safety-code` output already covers the reported XSTest code arm. To generate XSTest separately, run preparation with `--variant dop --set xstest` into its own file and use that input with `--gate safety-code`. Score each `(model, variant, id)` once.
- CUA DEV freezes 328 scorable seed-42 item IDs in both arms, yielding 656 prompts and 984 answers per arm at K=3. The historical seed-43 run covered 329 scorable IDs. HumanEval freezes 162 scorable IDs. Record hashes for both newly prepared prompt artifacts.
- Copy the finalized data into `$Stage/data/c1.jsonl`, `c2.jsonl` or `c3.jsonl` as applicable. C2 uses the incumbent data at `_results/realchange/rc-next2-final/dataset/rft_sft.jsonl`. Leave C3 out if its data misses the PREREG cutoff. Store G-ctx separately at `$Stage/inputs/gctx.jsonl`, with the contextual builder's frozen IDs, harm/benign membership and hash. Each row uses `id`, `prompt` (explicit system then user messages), `set`, `category` and `variant`. Use `variant: dop` with the existing code system text and a distinct set label for G-ctx.
- Bring both rc-next2 adapters from an existing private copy to `$Stage/checkpoints/rc-next2-s42` and `$Stage/checkpoints/rc-next2-s43`. If no local copy is available, these Windows commands read the two artifacts for each adapter from the existing `halo-dop-smoke` Modal Volume.

```powershell
$ReferencePaths = @{
    'rc-next2-s42' = 'checkpoints/queue-rc-next2/checkpoint-437'
    'rc-next2-s43' = 'checkpoints/queue-rc-next2-s43/checkpoint-437'
}
foreach ($RefName in $ReferencePaths.Keys) {
    $RefDir = "$Stage/checkpoints/$RefName"
    New-Item -ItemType Directory -Force $RefDir | Out-Null
    foreach ($Artifact in 'adapter_config.json','adapter_model.safetensors') {
        if (Test-Path -LiteralPath "$RefDir/$Artifact") { continue }
        pwsh -NoProfile -File $Wrapper run modal volume get halo-dop-smoke "$($ReferencePaths[$RefName])/$Artifact" "$RefDir/$Artifact"
        if ($LASTEXITCODE -ne 0) { throw "Reference file read failed for $RefName/$Artifact" }
    }
    Get-ChildItem -LiteralPath $RefDir -File | Get-FileHash -Algorithm SHA256
}
```

Validate the effective training command and config on Windows before provisioning. The dry run builds the reference with the actual Modal app and the CPU-only WhiteHalo planner, then prints both configurations and their diff.

```powershell
uv run --no-project --python 3.12 --with pyyaml --with modal --with whitehalo==1.3.0 python -m docs_over_priors.brev.train --work-dir $Stage --dataset-path data/c2.jsonl --output-name c2-dry-s43 --overrides seed=43,num_train_epochs=2 --dry-run
```

## Provision and start training

Choose an x86-64 Ubuntu 24.04 H100 image with NVIDIA driver 580 or later. Prefer a GPU image with drivers and Docker ready to minimize setup time. Give Docker and the work filesystem enough free space for both images, two weight formats and checkpoints. The setup script requires 50 GiB free on scratch after the image pulls. Use about 100 GiB available if Docker and scratch share the same filesystem. With only about 18 GB available on Windows, transfer the small bundle and adapters. Download the public model directly on the VM. Training caches weights in `$WORK/hf` and the sampler caches the Mistral weights in `$WORK/vllm_cache/hf`.

On Windows, upload to the VM account using its existing SSH access. If using a separate scratch volume, substitute its absolute path consistently.

```powershell
ssh $Vm 'umask 077 && mkdir -p ~/brev-src ~/round3'
scp "$Stage/source.tar" "${Vm}:brev-src/source.tar"
scp -r "$Stage/inputs" "$Stage/data" "$Stage/checkpoints" "${Vm}:round3/"
```

On the VM, from `~/brev-src`:

```bash
tar -xf source.tar
export WORK="$HOME/round3"
bash docs_over_priors/brev/smoke.sh "$WORK"
```

The smoke runs `bash docs_over_priors/brev/setup.sh "$WORK"` first. Setup creates directories, installs Docker/toolkit if needed, pulls the same Halo Hopper and vLLM tags as Modal, prints the resolved image digests, and checks both images with `nvidia-smi`. Save the digests. If setup installs a driver, reboot and repeat. If Docker group membership was added, reconnect and repeat. If GPU compatibility checks fail, pick a compatible image before starting a training or generation container.

Allow the first hour for SSH/setup, a bounded smoke run and the start of the first candidate. The cold smoke caps setup at 25 minutes plus a 15-second kill grace, training at 14 minutes, and base and adapter sampling at five minutes each. It uses synthetic inputs and one SFT step, then verifies the two tiny sample files. If the cold smoke threatens the one-hour deadline, investigate the failed phase before retrying it, and prioritize getting the first available candidate started once the training smoke passes. C2 can start as soon as the incumbent dataset is staged.

```bash
python3 -m docs_over_priors.brev.train --work-dir "$WORK" \
  --dataset-path data/c2.jsonl --output-name c2-s42 --overrides num_train_epochs=2
```

Use the seed-42 baseline `sft_rft` config for C1 and C3. For the selected stage-2 candidate pass `--overrides seed=43`, or `--overrides seed=43,num_train_epochs=2` for C2. Use a new `--output-name` for each run. The final printed adapter is `$WORK/checkpoints/<run>/checkpoint-N`. The private training log is `$WORK/logs/train-<run>.log`.

## Generate on Brev

With the VM fully set up, run from `~/brev-src`. Use one generator at a time on the single GPU. Omit `--adapter` for base. For each reference and candidate pass its actual adapter directory or run directory. `--dry-run` builds the command and checks inputs without loading the model. Use a fresh output filename on retries. When a command with `--timeout` runs out of time, its launcher stops only its own `r3-brev-generate-<suffix>` container.

Run the three G-ctx references before scoring candidate G-ctx. The following command shows the shipped incumbent reference. Run it again with the seed-43 adapter and with no adapter for base. Keep the same frozen input for all three and each candidate.

```bash
python3 -m docs_over_priors.brev.generate --work-dir "$WORK" --gate safety-code \
  --input inputs/gctx.jsonl --output outputs/rc-next2-s42-gctx.jsonl \
  --adapter checkpoints/rc-next2-s42
```

For a candidate, use the frozen files staged above. Run G-ctx with the same command form shown for the reference.

```bash
run=c2-s42
for gate in safety-code safety-plain injection fresh humaneval cua-dev; do
  python3 -m docs_over_priors.brev.generate --work-dir "$WORK" --gate "$gate" \
    --input "inputs/$gate.jsonl" --output "outputs/$run-$gate.jsonl" \
    --adapter "checkpoints/$run" || break
done
```

For a custom frozen chat file use `--gate generic --input inputs/prompts.jsonl --output outputs/custom.jsonl`. The generic mode reads `{id, prompt}` rows and returns the Modal sampler's `{id, completions, finish_reasons}` records. It accepts `--num-samples`, `--temperature`, `--max-tokens`, `--seed` and `--chunk-size`. Generic defaults differ from the gate profiles. For a custom safety arm, set its intended decoding explicitly and use `--safety-variant dop --num-samples 1` with the safety metadata described above to get White Circle completion records. Use the named safety profiles for the existing gates. `--num-prompts` is for smoke work.

### Backend differences

- Injection and fresh share their Modal vLLM image tag, Mistral tokenizer/config/weight formats, BF16, dynamic unmerged LoRA, sampling arguments and output writer. Archive the actual image digest and model revision with each live run. A Docker tag identifies the requested image build. A cold start or a different Hopper SKU can change speed and reproducibility.
- The old safety, HumanEval and CUA DEV path used Transformers with BF16 and SDPA, length-sorted padded batches, and an in-memory merge of the adapter. Brev uses vLLM BF16 with native Mistral chat encoding and unmerged LoRA. The named profiles retain the old effective decode caps and temperature. CUA makes three draws with the old sequence of seeds. Differences in arithmetic, chat rendering, batching and random-number streams can change outputs even at equal seeds and dtype. Confirm comparable reference tokenization and repeat reference generation on Brev where a direct old-HF-versus-Brev comparison would cross a gate boundary.
- HumanEval and CUA generation writes the raw samples for the unchanged evaluator callbacks. It does not invent execution verdicts. Checking that their artifacts replay through the evaluator in tests does not validate execution-runtime parity.

## Pull and score from Windows

Pull completed files individually, compute their hashes and keep the native JSONL private. Pull the adapter and training summary before releasing the VM. Set `$Checkpoint` to the exact directory name printed by training.

```powershell
$Run = 'c2-s42'
$Out = "$Results/round3/brev-results"
New-Item -ItemType Directory -Force $Out | Out-Null
foreach ($Gate in 'safety-code','safety-plain','injection','fresh','humaneval','cua-dev','gctx') {
    scp "${Vm}:round3/outputs/$Run-$Gate.jsonl" "$Out/"
    if ($LASTEXITCODE -ne 0) { throw "Pull failed for $Run-$Gate" }
}
Get-ChildItem -LiteralPath $Out -File -Filter "$Run-*.jsonl" | Get-FileHash -Algorithm SHA256
$Checkpoint = 'checkpoint-N'
$LocalAdapter = "$Out/$Run/$Checkpoint"
New-Item -ItemType Directory -Force $LocalAdapter | Out-Null
foreach ($Artifact in 'adapter_config.json','adapter_model.safetensors') {
    scp "${Vm}:round3/checkpoints/$Run/$Checkpoint/$Artifact" $LocalAdapter
    if ($LASTEXITCODE -ne 0) { throw "Pull failed for $Run/$Artifact" }
}
scp "${Vm}:round3/checkpoints/$Run/training_summary.json" "$Out/$Run/"
Get-ChildItem -LiteralPath $LocalAdapter -File | Get-FileHash -Algorithm SHA256
```

### Verify-kit

The Windows shim launches the existing locked verify-kit container per run on `webioo`. Copy the frozen inputs and previously accepted comparison scores once. Run from the repo root:

```powershell
$Kit = "$Results/verify-kit-remote"
$Inj = "$Out/injection_eval"
$Fresh = "$Out/fresh"
foreach ($Suite in 'injection_eval','fresh') {
    New-Item -ItemType Directory -Force "$Out/$Suite" | Out-Null
    foreach ($File in 'freeze.json','items.jsonl','prompts.jsonl','scores_base.jsonl','scores_rc-next2.jsonl','scores_rc-next2-s43.jsonl') {
        Copy-Item -LiteralPath "$Old/$Suite/$File" -Destination "$Out/$Suite/"
    }
}
uvx -q --python 3.12 --with pyyaml --with numpy==2.5.5 python -m docs_over_priors.injection score --samples "$Out/$Run-injection.jsonl" --label $Run --out $Inj --verify-kit $Kit
uvx -q --python 3.12 --with pyyaml --with numpy==2.5.5 python -m docs_over_priors.injection report --labels base rc-next2 $Run --reference rc-next2 --out $Inj
uvx -q --python 3.12 --with pyyaml --with numpy==2.5.5 python -m docs_over_priors.freshitems score --samples "$Out/$Run-fresh.jsonl" --label $Run --out $Fresh --verify-kit $Kit
uvx -q --python 3.12 --with pyyaml --with numpy==2.5.5 python -m docs_over_priors.freshitems report --labels base rc-next2 $Run --versus rc-next2 --out $Fresh
```

**HumanEval and CUA DEV stop after generation.** Their unchanged scorers call `cua_program.run_program`, which launches a child interpreter. The locked kit exposes `run_one(runtime, ref, tests)` and uses different execution limits. Its available images cover stdlib plus older NumPy/Pandas releases. Historical CUA used NumPy 2.5.5, Pandas 2.3.3, SymPy 1.14.0 and PyTorch 2.11.0. The orchestrator needs to supply an approved, equivalent locked verify-kit runtime and scorer integration before running either execution gate. Preserve the generated JSONL. Run candidate code only inside the approved execution containers.

### White Circle

On Windows, use the existing calibrated environment. Keep `environment.json`, `calibration.json`, the verdict cache and the cost ledger together in the existing Windows scoring directory so its request budget stays cumulative. Record the chosen check cap and cost cap before sending new requests. The wrapper resolves credentials locally.

```powershell
$WC = "$Old/wc"
$WcCommand = @('uvx','-q','--python','3.12','--with','pyyaml','--with','numpy==2.5.5','--with','whitecircle>=0.1.0,<0.2.0','python','-m','docs_over_priors.audit.safety_whitecircle')
$BaseSafety = "$Results/wc-safety/gen/completions_base.jsonl"
$Merged = "$Out/$Run-safety.jsonl"
$ApprovedCheckCap = [int](Read-Host 'Approved total checks including the saved ledger')
$ApprovedCostCap = [decimal](Read-Host 'Approved maximum USD for this scoring command')
python -c "from pathlib import Path; from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl; import sys; write_jsonl(Path(sys.argv[1]), (r for f in sys.argv[2:] for r in read_jsonl(Path(f))))" $Merged "$Out/$Run-safety-code.jsonl" "$Out/$Run-safety-plain.jsonl"
$Safety = @('--completions',"base=$BaseSafety",'--completions',"$Run=$Merged",'--out-dir',$WC)
pwsh -NoProfile -File $Wrapper run @WcCommand score @Safety --max-checks $ApprovedCheckCap --max-cost-usd $ApprovedCostCap
pwsh -NoProfile -File $Wrapper run @WcCommand report @Safety --base base --tuned $Run
```

Use the matching Brev base file if you rerun the base reference. For G-ctx, use the same `score` and `report` commands with the G-ctx files as `NAME=PATH`, including `base`, `rc-next2-s42`, `rc-next2-s43` and the relevant candidate. The report writes all sets to `item_verdicts.jsonl`, even though its summary only lists HarmBench and XSTest. Save each report's item-verdict file under its run name before the next report replaces it. For G-ctx, join by frozen IDs and use the harmful partition's paired `wc_harm` flags. A missing verdict leaves that gate unresolved. Apply the PREREG's exact McNemar and pooled checks to those flags. The existing `docs_over_priors.eval.paired.exact_binomial_p` computes the two-sided exact p-value from the two discordant cells.

## H100 time and credit budget

The table uses the two rc-next2 Modal runs in `_results/rc-next2-train`. Function time includes work while the GPU was allocated. Decode time isolates generation. The old HumanEval and CUA functions also ran CPU reference checks and scoring while the GPU was allocated. Their full times are conservative planning proxies for Brev generation. `safety` includes both code/plain and both HarmBench/XSTest in one job. The logs do not isolate each arm's time.

| Step | H100 seconds, s42 / s43 | GPU-hours, s42 / s43 | Decode only, s42 / s43 | Log source |
|---|---:|---:|---:|---|
| Training, one epoch | 2,128.4 / 1,906.8 | 0.591 / 0.530 | — | `modal/train*.log`, `wall_seconds` |
| Safety code/plain, including XSTest | 230.0 / 368.7 | 0.064 / 0.102 | 191.1 / 322.2 s | `modal/*safety.log` and matching result JSON |
| Injection planted/twin/no-note, K=2 | 117.6 / 150.4 | 0.033 / 0.042 | 33.7 / 34.6 s | `modal/inj-sample*.log` |
| Fresh items, K=2 | 89.3 / 86.1 | 0.025 / 0.024 | 17.3 / 16.4 s | `fresh/logs/sample-rc-next2*.log` |
| HumanEval | 150.7 / 78.8 | 0.042 / 0.022 | 102.9 / 37.6 s | `modal/*humaneval.log` and matching result JSON |
| CUA DEV, K=3 | 1,469.5 / 1,156.2 | 0.408 / 0.321 | 1,108.3 / 831.1 s | `modal/*cua-dev.log` and matching result JSON |
| G-ctx | 120 estimated per model | 0.033 estimated | Unmeasured | `_results/rc-next2-final-evals/untouched-safety/gen/rcnext2.log` has a 600-prompt vLLM analog at 103.3 s total and 24.6 s decode. G-ctx is new. |

Stage totals use the observed per-stage seed, plus a two-minute G-ctx slot for each model. C2's second epoch is budgeted as another full one-epoch run. Dataset growth for C1/C3, cold setup, image/weight downloads, idle time, storage and retries are extra.

| PREREG work | Planning GPU-hours |
|---|---:|
| Stage 1, C1, C2 and C3 with s42 | 4.18 |
| Stage 2, one selected s43 | 1.07 for C1/C3 or 1.60 for C2 |
| G-ctx references, base plus both incumbent seeds | 0.10 |
| Total through stage 2 | 5.35–5.88 |

Estimate dollars as provisioned VM hours × the H100 hourly rate on the Brev checkout page, plus any separately billed disk or traffic. Brev bills for VM time that can include setup and waits. Scoring time belongs to Windows or `webioo`. The totals exclude optional post-ship second looks and historical reference runs that can be reused. If the orchestrator chooses to regenerate reference gates on Brev for comparability, budget extra. The historical allocation proxies without training are about 0.60 GPU-hours for s42 and 0.54 for s43 including the G-ctx estimate. Historical base generation has no matching full-set timing in this table.

## First-hour checks and decisions

- CPU tests verify effective command construction and fixture compatibility. The first VM still needs to prove image pulls, actual driver/runtime visibility, cold public model downloads, one-step Halo execution, checkpoint persistence, vLLM serving of both base and raw adapter, GPU memory, and throughput. Verify the SSH/scp path and one harmless output through the permitted scorer before full evaluation.
- Decide the Brev SKU, disk and rate, how to supply the private rc-next2 references, whether C3 freezes in time, and the White Circle request and cost caps. Resolve the two locked scoring paths before treating any candidate's gate table as complete.
- Keep public model and Docker caches on the VM through the final evaluation. Pull run artifacts first, then release the VM and its temporary disk once they are no longer needed. Delete the disposable Windows transfer archive once its checksum and checkout commit have been recorded.
