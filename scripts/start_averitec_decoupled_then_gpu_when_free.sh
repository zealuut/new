#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p "$REPO_ROOT/outputs/launcher"

LAUNCHER_LOG="$REPO_ROOT/outputs/launcher/averitec_decoupled_then_gpu_launcher.log"
LAUNCHER_PID_FILE="$REPO_ROOT/outputs/launcher/averitec_decoupled_then_gpu_launcher.pid"
RATIONALE_RUN_LOG="$REPO_ROOT/outputs/launcher/averitec_decoupled_rationale_run.log"
GPU_RUN_LOG="$REPO_ROOT/outputs/launcher/averitec_decoupled_gpu_experiment.log"

: > "$LAUNCHER_LOG"
printf '%s\n' "$$" >"$LAUNCHER_PID_FILE"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LAUNCHER_LOG"
}

load_local_env() {
  local env_file="$REPO_ROOT/.env.local"
  if [[ -f "$env_file" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$env_file"
    set +a
  fi
}

PROCESSED_DIR="${AVERITEC_PROCESSED_DIR:-$REPO_ROOT/data/processed_base_averitec_server}"
RATIONALE_DIR="${AVERITEC_RATIONALE_DIR:-$REPO_ROOT/data/processed_rationales_averitec_decoupled_v1_api7b}"
EXPERIMENT_TAG="${AVERITEC_EXPERIMENT_TAG:-decoupled_v1_api7b}"

load_local_env

log "launcher started"

if [[ ! -f "$PROCESSED_DIR/train.jsonl" || ! -f "$PROCESSED_DIR/dev.jsonl" || ! -f "$PROCESSED_DIR/test.jsonl" ]]; then
  log "processed base missing, preprocessing AVeriTeC"
  python3 scripts/preprocess_averitec_claims.py \
    --input-dir "$REPO_ROOT/data/averitec_raw" \
    --output-dir "$PROCESSED_DIR" \
    --train-size 500 \
    --dev-size 100 \
    --test-size 100 \
    --seed 42 >>"$RATIONALE_RUN_LOG" 2>&1
fi

rm -rf "$RATIONALE_DIR"
: > "$RATIONALE_RUN_LOG"

log "starting decoupled rationale generation"
python3 scripts/generate_rationales_decoupled.py \
  --backend api \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --api-url https://api.siliconflow.cn/v1/chat/completions \
  --input-dir "$PROCESSED_DIR" \
  --output-dir "$RATIONALE_DIR" \
  --retries 3 \
  --sleep-seconds 1.0 \
  --request-timeout 120 \
  --max-output-tokens 256 \
  --splits train dev test \
  --overwrite \
  >>"$RATIONALE_RUN_LOG" 2>&1
log "finished decoupled rationale generation"

log "waiting for gpu to become free"
while true; do
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    log "nvidia-smi not found, retrying in 300 seconds"
    sleep 300
    continue
  fi

  if ! GPU_LINE="$(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | head -n 1 2>/dev/null)"; then
    log "nvidia-smi query failed, retrying in 300 seconds"
    sleep 300
    continue
  fi

  FREE_MEM="$(printf '%s' "$GPU_LINE" | cut -d',' -f1 | tr -d ' ')"
  GPU_UTIL="$(printf '%s' "$GPU_LINE" | cut -d',' -f2 | tr -d ' ')"
  COMPUTE_PIDS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^$/d' | wc -l | tr -d ' ')"

  log "free_mem=${FREE_MEM}MiB gpu_util=${GPU_UTIL}% compute_pids=${COMPUTE_PIDS}"

  if [ "${COMPUTE_PIDS}" -eq 0 ] && [ "${FREE_MEM}" -ge 18000 ] && [ "${GPU_UTIL}" -le 20 ]; then
    log "gpu is free, starting decoupled experiment"
    exec env \
      AVERITEC_EXPERIMENT_TAG="$EXPERIMENT_TAG" \
      AVERITEC_RAT_DIR="$RATIONALE_DIR" \
      bash scripts/run_averitec_decoupled_gpu_experiment.sh >>"$GPU_RUN_LOG" 2>&1
  fi

  sleep 300
done
