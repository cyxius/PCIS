#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ $# -ne 3 || ! "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ || ! "$2" =~ ^(smoke|linux)$ || ! "$3" =~ ^(cuda|cpu)$ ]]; then
    printf 'Usage: %s RUN_NAME smoke|linux cuda|cpu\n' "$0" >&2
    exit 2
fi

run="$project/runs/$1"
mkdir -- "$run"
export XDG_CACHE_HOME="$project/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export XDG_CONFIG_HOME="$run/xdg/config"
export XDG_DATA_HOME="$run/xdg/data"
export XDG_STATE_HOME="$run/xdg/state"
export PYTHONUNBUFFERED=1 TQDM_MININTERVAL=3 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PCIS_PREVIEW_MAX_TOKENS=24
. "$project/.venv/bin/activate"
cd "$run"

model="$project/models/tinyllama-hf"
baseline="$project/models/baseline/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
input="$project/data/$2-input"
mkdir -p "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$project/.local"
ilab config init --non-interactive --min-taxonomy \
    --taxonomy-path "$project/.local/taxonomy" --model-path "$baseline" \
    2>&1 | tee setup.log

command=(ilab model train --pipeline simple --device "$3" --num-epochs 1
    --model-path "$model" --data-path "$input" --input-dir "$input")
printf 'PCIS_PREVIEW_MAX_TOKENS=%q ' "$PCIS_PREVIEW_MAX_TOKENS" > command.txt
printf '%q ' "${command[@]}" >> command.txt
printf '\n' >> command.txt
date -Iseconds > started.txt
set +e
time "${command[@]}" 2>&1 | tee training.log
status=${PIPESTATUS[0]}
set -e
date -Iseconds > ended.txt
printf '%s\n' "$status" > exit-code.txt
exit "$status"
