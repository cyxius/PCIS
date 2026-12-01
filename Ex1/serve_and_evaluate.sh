#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
    printf 'Usage: %s MODEL_GGUF INPUT_JSONL OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
model=$(realpath -- "$1")
dataset=$(realpath -- "$2")
output=$(realpath -m -- "$3")
project=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$output"
config_run="$project/.local/serve"
export XDG_CONFIG_HOME="$config_run/xdg/config"
export XDG_DATA_HOME="$config_run/xdg/data"
export XDG_STATE_HOME="$config_run/xdg/state"
export XDG_CACHE_HOME="$project/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
. "$project/.venv/bin/activate"
mkdir -p "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
if [[ ! -s "$XDG_CONFIG_HOME/instructlab/config.yaml" ]]; then
    ilab config init --non-interactive --min-taxonomy --taxonomy-path "$project/.local/taxonomy" \
        --model-path "$model" > "$output/serve-setup.log" 2>&1
fi
gpu_layers=0
backend=llama_cpp_0.3.6_cpu
if [[ "${PCIS_GPU_EVAL:-0}" == 1 ]]; then
    site=$("$project/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    native="$project/.tools/cuda-wheel/native"
    export LLAMA_CPP_LIB_PATH="$native"
    export LD_LIBRARY_PATH="$native:$site/nvidia/cublas/lib:$site/nvidia/cuda_runtime/lib:/usr/lib/wsl/lib"
    gpu_layers=-1
    backend=llama_cpp_0.3.6_cuda121
fi
port=${PCIS_EVAL_PORT:-8934}
url="http://127.0.0.1:$port/v1"
template="$project/chat_template.jinja"
if curl -fsS --max-time 2 "$url/models" >/dev/null 2>&1; then
    printf 'Evaluation port %s is already in use\n' "$port" >&2
    exit 1
fi

log="$output/server-$(date +%Y%m%d-%H%M%S).log"
ilab model serve --model-path "$model" --chat-template "$template" --gpu-layers "$gpu_layers" \
    --num-threads 6 --max-ctx-size 512 --host 127.0.0.1 --port "$port" > "$log" 2>&1 &
server_pid=$!
cleanup() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT

ready=false
for _ in $(seq 45); do
    if curl -fsS --max-time 1 "$url/models" >/dev/null 2>&1; then
        ready=true
        break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        break
    fi
    sleep 1
done
if [[ "$ready" != true ]]; then
    tail -80 "$log" >&2
    exit 1
fi
python -u "$project/evaluate.py" --base-url "$url" --dataset "$dataset" \
    --output "$output" --backend "$backend" --model-file "$model" --chat-template "$template" | tee -a "$output/evaluation.log"
