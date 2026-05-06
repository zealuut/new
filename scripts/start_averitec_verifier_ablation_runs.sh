#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p "$REPO_ROOT/outputs/launcher"

LAUNCHER_LOG="$REPO_ROOT/outputs/launcher/averitec_verifier_ablation_launcher.log"
LAUNCHER_PID_FILE="$REPO_ROOT/outputs/launcher/averitec_verifier_ablation_launcher.pid"
GENERIC_RUN_LOG="$REPO_ROOT/outputs/launcher/averitec_binary_generic_api7b_run.log"
V32_RUN_LOG="$REPO_ROOT/outputs/launcher/averitec_decoupled_v32pro_run.log"
GENERIC_GPU_LOG="$REPO_ROOT/outputs/launcher/averitec_binary_generic_api7b_verifier.log"
V32_GPU_LOG="$REPO_ROOT/outputs/launcher/averitec_decoupled_v32pro_verifier.log"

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

resolve_api_key() {
  if [[ -n "${RATIONALE_API_KEY:-}" ]]; then
    return 0
  fi

  local candidates=(
    "$REPO_ROOT/.env.local"
    "$REPO_ROOT/project_minimal_upload_extracted_v2/.env.example"
    "$REPO_ROOT/project_minimal_upload_extracted/.env.example"
  )

  local file
  for file in "${candidates[@]}"; do
    if [[ -f "$file" ]]; then
      local key
      key="$(awk -F= '/^RATIONALE_API_KEY=/{sub(/^[^=]*=/,""); gsub(/^["'"'"']|["'"'"']$/,""); print; exit}' "$file")"
      local key_lower
      key_lower="$(printf '%s' "$key" | tr '[:upper:]' '[:lower:]')"
      if [[ -n "$key" ]] && [[ "$key_lower" != *"your_api_key"* ]] && [[ "$key_lower" != *"replace-with-your-api-key"* ]] && [[ "$key_lower" != *"placeholder"* ]] && [[ "$key_lower" != *"example"* ]]; then
        export RATIONALE_API_KEY="$key"
        export RATIONALE_API_KEY_SOURCE="$file"
        return 0
      fi
    fi
  done

  return 1
}

wait_for_gpu_free() {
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
      return 0
    fi

    sleep 300
  done
}

PROCESSED_DIR="${AVERITEC_PROCESSED_DIR:-$REPO_ROOT/data/processed_base_averitec_server}"
GENERIC_RAT_DIR="${AVERITEC_BINARY_GENERIC_RAT_DIR:-$REPO_ROOT/data/processed_rationales_averitec_binary_generic_v1_api7b}"
V32_RAT_DIR="${AVERITEC_V32_RAT_DIR:-$REPO_ROOT/data/processed_rationales_averitec_decoupled_v1_v32pro}"

load_local_env
if ! resolve_api_key; then
  log "missing rationale api key"
  exit 1
fi
log "launcher started"

: > "$GENERIC_RUN_LOG"
: > "$V32_RUN_LOG"
: > "$GENERIC_GPU_LOG"
: > "$V32_GPU_LOG"

if [[ ! -f "$PROCESSED_DIR/train.jsonl" || ! -f "$PROCESSED_DIR/dev.jsonl" || ! -f "$PROCESSED_DIR/test.jsonl" ]]; then
  log "processed base missing, preprocessing AVeriTeC"
  python3 scripts/preprocess_averitec_claims.py \
    --input-dir "$REPO_ROOT/data/averitec_raw" \
    --output-dir "$PROCESSED_DIR" \
    --train-size 500 \
    --dev-size 100 \
    --test-size 100 \
    --seed 42 >>"$GENERIC_RUN_LOG" 2>&1
fi
log "starting binary-generic API generation with 7B"
python3 scripts/generate_rationales_binary_generic.py \
  --backend api \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --api-url https://api.siliconflow.cn/v1/chat/completions \
  --input-dir "$PROCESSED_DIR" \
  --output-dir "$GENERIC_RAT_DIR" \
  --retries 3 \
  --sleep-seconds 1.0 \
  --request-timeout 120 \
  --max-output-tokens 256 \
  --splits train dev test \
  --overwrite \
  >>"$GENERIC_RUN_LOG" 2>&1
log "finished binary-generic API generation with 7B"
log "starting decoupled API generation with DeepSeek-V3.2"
python3 scripts/generate_rationales_decoupled.py \
  --backend api \
  --model "Pro/deepseek-ai/DeepSeek-V3.2" \
  --api-url https://api.siliconflow.cn/v1/chat/completions \
  --input-dir "$PROCESSED_DIR" \
  --output-dir "$V32_RAT_DIR" \
  --retries 3 \
  --sleep-seconds 1.0 \
  --request-timeout 180 \
  --max-output-tokens 256 \
  --splits train dev test \
  --overwrite \
  >>"$V32_RUN_LOG" 2>&1
log "finished decoupled API generation with DeepSeek-V3.2"

log "waiting for gpu to run binary-generic verifier"
wait_for_gpu_free
log "gpu is free, starting binary-generic verifier"
env \
  AVERITEC_EXPERIMENT_TAG="binary_generic_v1_api7b" \
  AVERITEC_RAT_DIR="$GENERIC_RAT_DIR" \
  AVERITEC_VERIFIER_DATA_DIR="data/verifier_dataset_averitec_binary_generic_v1_candidate" \
  AVERITEC_VERIFIER_RUN_NAME="distilroberta_averitec_binary_generic_v1_api7b" \
  bash scripts/run_averitec_binary_generic_verifier.sh >>"$GENERIC_GPU_LOG" 2>&1
log "finished binary-generic verifier"

log "waiting for gpu to run DeepSeek-V3.2 verifier"
wait_for_gpu_free
log "gpu is free, starting DeepSeek-V3.2 verifier"
exec env \
  AVERITEC_EXPERIMENT_TAG="decoupled_v1_v32pro" \
  AVERITEC_RAT_DIR="$V32_RAT_DIR" \
  AVERITEC_VERIFIER_DATA_DIR="data/verifier_dataset_averitec_decoupled_v1_v32pro_candidate" \
  AVERITEC_VERIFIER_RUN_NAME="distilroberta_averitec_decoupled_v1_v32pro" \
  bash scripts/run_averitec_decoupled_verifier_only.sh >>"$V32_GPU_LOG" 2>&1
