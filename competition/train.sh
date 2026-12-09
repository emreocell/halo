#!/usr/bin/env bash
# Train the shipped Docs over Priors adapter (rc-next2, seed 42) from the public dataset on one GPU, inside the public
# Halo image, from the repository root. No token: the dataset repository is public.
# usage: bash competition/train.sh [OUTPUT_DIR]   (default /tmp/docs-over-priors-train; nothing is written in the repo)
set -euo pipefail

out=${1:-/tmp/docs-over-priors-train}
dataset_repo=emreocell/docs-over-priors-sft-data
dataset_revision=3d69783d9c5cabb0f42707a0c8036665d148ddeb
training_sha256=f1b8c3ba2577020ff3c5c38919d2ad13fc5ba6526429071901b1f754214ba68d
base_revision=fb3313d27dd71163eb24636a1845883489b542f2  # the base model commit the shipped adapter was trained on
mkdir -p "$out"

python -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], repo_type="dataset", revision=sys.argv[2], local_dir=sys.argv[3])' \
    "$dataset_repo" "$dataset_revision" "$out/dataset"
python "$out/dataset/rebuild_rft_sft.py" "$out/dataset" --out "$out/rft_sft.jsonl" --expect-sha256 "$training_sha256"
python -c 'import sys, yaml
values = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
values.update(dataset=[sys.argv[2]], output_dir=sys.argv[3], model_revision=sys.argv[5], push_to_hub=False, report_to="none")
yaml.safe_dump(values, open(sys.argv[4], "w", encoding="utf-8"))' \
    docs_over_priors/configs/sft_rft.yaml "$out/rft_sft.jsonl" "$out/checkpoints" "$out/sft_rft.yaml" "$base_revision"
halo launch sft "$out/sft_rft.yaml" -n 1
