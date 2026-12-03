"""Run the Docs-over-Priors LoRA pipeline on any Linux host with Docker and NVIDIA GPUs, with no cloud account.

One command trains the LoRA with Halo (the `sft_rft` config, one GPU, as on HF Jobs) inside the pinned public Halo
Hopper image, evaluates the base model and the new adapter with the flags of the final run, and prints the paired
comparison. Run it from the repository root; the host needs only Python 3.12 (standard library), Docker and
`nvidia-smi`, and the image is pulled on first use:

    python -m docs_over_priors.anywhere all --dataset rft_sft.jsonl --run-name my-run
    python -m docs_over_priors.anywhere train --dataset rft_sft.jsonl --run-name my-run
    python -m docs_over_priors.anywhere eval --run-name my-run [--adapter DIR] [--side-effects]

Add `--dry-run` first: it prints every docker command, touches nothing and needs neither Docker nor a GPU. A step
that finished leaves a marker, so after an interruption (run it under tmux or nohup) the same command resumes at
the unfinished step; a changed input makes the old marker stale and the step reruns.

Everything lands in `<scratch>/anywhere/<run-name>/`: `outputs/adapter`, `evals/eval_<label>.json` and
`evals/completions_<label>.jsonl` (the files the HF path writes), `compare/*.txt`, `logs/`, `markers/` and a
`manifest.json` with the reproduce command and the sha256 of every file. The scratch volume is `--scratch`, else
`HALO_SCRATCH`, else the largest local volume with 20 GB free.

    --gpus 0,1        train on the first GPU; the base and adapter evaluations then run in parallel
    --side-effects    also evaluate MBPP test, GSM8K and FaithfulnessQA (greedy, external-only), base vs adapter
    --base-completions FILE   reuse the completions of an earlier base evaluation instead of running it again
    --override K=V    scalar Halo override on the recipe, repeatable (as `hf_jobs train --override`)
    --env-file FILE   optional KEY=VALUE file; HF_TOKEN is the only name forwarded, in the process environment

Secrets come only from the environment or `--env-file`, never reach a file or a printed command (docker receives
`-e HF_TOKEN`, a name without its value) and are masked in streamed output. HF_TOKEN is optional: the base model
is public, and a token only lets the container prefetch it authenticated. The evaluation scores model code in
the container with DOP_SANDBOX_CONTAINER=1, as on HF Jobs and Modal. Set DOCKER_RUNTIME=nvidia on a host whose
docker default runtime rejects `--gpus`.
"""
