#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 3 || ( $1 != humaneval && $1 != cua-dev ) ]]; then
    echo "Usage: bash run.sh {humaneval|cua-dev} COMPLETIONS.jsonl OUTPUT_DIR" >&2
    exit 2
fi

gate=$1
input=$(realpath -e -- "$2")
output=$(realpath -e -- "$3")
if [[ ! -f "$input" || ! -d "$output" ]]; then
    echo "Provide a completions file and an existing output directory." >&2
    exit 2
fi

result="$output/$gate-scores.jsonl"
if [[ -e "$result" || -L "$result" ]]; then
    echo "The score file already exists. Use a fresh output directory." >&2
    exit 2
fi

stage=$(mktemp -d -- "$output/.scorebox.XXXXXXXX")
cleanup() {
    if [[ -s "$stage/container" ]]; then
        docker rm -f "$(cat "$stage/container")" >/dev/null 2>&1 || true
    fi
    rm -f -- "$stage/container" "$stage/input.jsonl" "$stage/scores.jsonl"
    rmdir -- "$stage"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cp -- "$input" "$stage/input.jsonl"
chmod 0444 "$stage/input.jsonl"
SECONDS=0
timeout --kill-after=10s 7200s docker run --rm --init --pull never --cidfile "$stage/container" \
    --network none --read-only --tmpfs /tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777 \
    --cpus 1 --memory 512m --memory-swap 512m --pids-limit 64 \
    --cap-drop ALL --security-opt no-new-privileges --user 65534:65534 \
    --env NVIDIA_VISIBLE_DEVICES=void --log-driver none \
    --mount "type=bind,source=$stage/input.jsonl,target=/input.jsonl,readonly" \
    "${SCOREBOX_IMAGE:-dop-scorebox:round3}" "$gate" > "$stage/scores.jsonl"
test -s "$stage/scores.jsonl"
ln -- "$stage/scores.jsonl" "$result"
echo "$gate finished in ${SECONDS}s" >&2
