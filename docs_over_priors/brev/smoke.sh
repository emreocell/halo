#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 1 ]]; then
  echo "Usage: bash docs_over_priors/brev/smoke.sh /path/to/brev-work" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=$(realpath -m -- "$1")
run="smoke-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "$(date -Iseconds) $run setup"
timeout --kill-after=15s 25m bash docs_over_priors/brev/setup.sh "$work"

python3 - "$work" "$run" <<'PY'
import sys
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import write_jsonl

work, run = Path(sys.argv[1]), sys.argv[2]
messages = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello."}]
answer = {"role": "assistant", "content": "Hello."}
write_jsonl(work / "data" / f"{run}.jsonl", [{"prompt": [*messages, answer]} for _ in range(16)])
write_jsonl(work / "inputs" / f"{run}.jsonl", [{"id": run, "prompt": messages}])
PY

echo "$(date -Iseconds) $run one-step training"
python3 -m docs_over_priors.brev.train --work-dir "$work" --dataset-path "data/$run.jsonl" \
  --output-name "$run" --max-steps 1 --timeout 840
test -s "$work/checkpoints/$run/checkpoint-1/adapter_model.safetensors"

generation=(--work-dir "$work" --gate generic --input "inputs/$run.jsonl" --num-prompts 1
  --num-samples 1 --temperature 0 --max-tokens 16 --timeout 300)
echo "$(date -Iseconds) $run base generation"
python3 -m docs_over_priors.brev.generate "${generation[@]}" --output "outputs/$run-base.jsonl"
echo "$(date -Iseconds) $run LoRA generation"
python3 -m docs_over_priors.brev.generate "${generation[@]}" --output "outputs/$run-lora.jsonl" \
  --adapter "checkpoints/$run/checkpoint-1"

python3 - "$work" "$run" <<'PY'
import sys
from pathlib import Path

from docs_over_priors.data_pipeline.jsonl import read_jsonl

work, run = Path(sys.argv[1]), sys.argv[2]
for mode in ("base", "lora"):
    (row,) = read_jsonl(work / "outputs" / f"{run}-{mode}.jsonl")
    if row["id"] != run or len(row["completions"]) != 1 or row["finish_reasons"] not in (["stop"], ["length"]):
        raise SystemExit(f"Invalid smoke result for {mode}")
PY
echo "$(date -Iseconds) $run passed and stopped"
