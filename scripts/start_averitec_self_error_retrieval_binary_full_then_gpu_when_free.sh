#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p "$REPO_ROOT/outputs/launcher"

LAUNCHER_LOG="$REPO_ROOT/outputs/launcher/averitec_self_error_retrieval_binary_full_launcher.log"
LAUNCHER_PID_FILE="$REPO_ROOT/outputs/launcher/averitec_self_error_retrieval_binary_full_launcher.pid"
FIRSTPASS_LOG="$REPO_ROOT/outputs/launcher/averitec_self_error_retrieval_binary_full_firstpass.log"
SEED_LOG="$REPO_ROOT/outputs/launcher/averitec_self_error_retrieval_binary_full_seed.log"
SELF_ERROR_LOG="$REPO_ROOT/outputs/launcher/averitec_self_error_retrieval_binary_full_generation.log"
GPU_RUN_LOG="$REPO_ROOT/outputs/launcher/averitec_self_error_retrieval_binary_full_verifier.log"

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

PROCESSED_DIR="${AVERITEC_PROCESSED_DIR:-$REPO_ROOT/data/processed_base_averitec_full_binary_official}"
FIRSTPASS_DIR="${AVERITEC_FIRSTPASS_DIR:-$REPO_ROOT/data/averitec_firstpass_v1_api7b_full_binary_official}"
SEED_DIR="${AVERITEC_SEED_RATIONALE_DIR:-$REPO_ROOT/data/processed_rationales_averitec_decoupled_v1_api7b_full_binary_official}"
RATIONALE_DIR="${AVERITEC_RATIONALE_DIR:-$REPO_ROOT/data/processed_rationales_averitec_self_error_retrieval_binary_v1_api7b_full_binary_official}"
VERIFIER_DATA_DIR="${AVERITEC_VERIFIER_DATA_DIR:-data/verifier_dataset_averitec_self_error_retrieval_binary_v1_full_binary_official_candidate}"
EXPERIMENT_TAG="${AVERITEC_EXPERIMENT_TAG:-self_error_retrieval_binary_v1_api7b_full_binary_official}"

load_local_env
if ! resolve_api_key; then
  log "missing rationale api key"
  exit 1
fi

: > "$FIRSTPASS_LOG"
: > "$SEED_LOG"
: > "$SELF_ERROR_LOG"
: > "$GPU_RUN_LOG"

log "launcher started"

if [[ ! -f "$PROCESSED_DIR/train.jsonl" || ! -f "$PROCESSED_DIR/dev.jsonl" || ! -f "$PROCESSED_DIR/test.jsonl" ]]; then
  log "processed full binary split missing, preprocessing AVeriTeC"
  python3 scripts/preprocess_averitec_claims_full_binary.py \
    --input-dir "$REPO_ROOT/data/averitec_raw" \
    --output-dir "$PROCESSED_DIR" \
    --dev-test-ratio 0.5 \
    --seed 42 >>"$LAUNCHER_LOG" 2>&1
fi

log "starting full first-pass generation (resume-safe)"
python3 scripts/generate_averitec_firstpass_predictions.py \
  --backend api \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --api-url https://api.siliconflow.cn/v1/chat/completions \
  --input-dir "$PROCESSED_DIR" \
  --output-dir "$FIRSTPASS_DIR" \
  --retries 3 \
  --sleep-seconds 1.0 \
  --request-timeout 120 \
  --max-output-tokens 256 \
  --splits train dev test \
  >>"$FIRSTPASS_LOG" 2>&1
log "finished full first-pass generation"

log "starting full decoupled seed generation (resume-safe)"
python3 scripts/generate_rationales_decoupled.py \
  --backend api \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --api-url https://api.siliconflow.cn/v1/chat/completions \
  --input-dir "$PROCESSED_DIR" \
  --output-dir "$SEED_DIR" \
  --retries 3 \
  --sleep-seconds 1.0 \
  --request-timeout 120 \
  --max-output-tokens 256 \
  --splits train dev test \
  >>"$SEED_LOG" 2>&1
log "finished full decoupled seed generation"

log "starting full self-error retrieval binary generation"
python3 scripts/generate_rationales_self_error_retrieval_binary.py \
  --backend api \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --api-url https://api.siliconflow.cn/v1/chat/completions \
  --input-dir "$PROCESSED_DIR" \
  --firstpass-dir "$FIRSTPASS_DIR" \
  --seed-dir "$SEED_DIR" \
  --output-dir "$RATIONALE_DIR" \
  --top-k 2 \
  --retries 3 \
  --sleep-seconds 1.0 \
  --request-timeout 120 \
  --max-output-tokens 256 \
  --splits train dev test \
  >>"$SELF_ERROR_LOG" 2>&1
log "finished full self-error retrieval binary generation"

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
    log "gpu is free, starting verifier run"
    exec env \
      AVERITEC_EXPERIMENT_TAG="$EXPERIMENT_TAG" \
      AVERITEC_RAT_DIR="$RATIONALE_DIR" \
      AVERITEC_VERIFIER_DATA_DIR="$VERIFIER_DATA_DIR" \
      AVERITEC_VERIFIER_RUN_NAME="distilroberta_averitec_${EXPERIMENT_TAG}" \
      bash scripts/run_averitec_self_error_retrieval_binary_verifier.sh >>"$GPU_RUN_LOG" 2>&1
  fi

  sleep 300
done
