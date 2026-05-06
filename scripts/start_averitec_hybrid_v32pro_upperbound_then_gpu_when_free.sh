#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

LAUNCHER_DIR="$REPO_ROOT/outputs/launcher"
mkdir -p "$LAUNCHER_DIR"

LAUNCHER_LOG="$LAUNCHER_DIR/averitec_hybrid_v32pro_upperbound_launcher.log"
PID_FILE="$LAUNCHER_DIR/averitec_hybrid_v32pro_upperbound_launcher.pid"
BASE_GEN_LOG="$LAUNCHER_DIR/averitec_decoupled_v32pro_full_binary_official_run.log"
VERDICTWRONG_GEN_LOG="$LAUNCHER_DIR/averitec_decoupled_verdictwrong_v32pro_full_binary_official_run.log"
GPU_RUN_LOG="$LAUNCHER_DIR/averitec_hybrid_v32pro_upperbound_gpu.log"
GEN_OVERWRITE="${AVERITEC_V32PRO_GEN_OVERWRITE:-0}"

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
    "$REPO_ROOT/.env"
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

launch_detached() {
  local runner_script="$1"
  local log_path="$2"
  python3 - <<PY
import subprocess
runner = r"""$runner_script"""
log_path = r"""$log_path"""
with open(log_path, "a", encoding="utf-8") as log_handle:
    process = subprocess.Popen(
        ["bash", runner],
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
print(process.pid)
PY
}

printf '%s\n' "$$" >"$PID_FILE"
: > "$LAUNCHER_LOG"
log "launcher started"

load_local_env
if ! resolve_api_key; then
  log "missing rationale api key"
  exit 1
fi

PROCESSED_DIR="${AVERITEC_PROCESSED_DIR:-$REPO_ROOT/data/processed_base_averitec_full_binary_official}"
BASE_RAT_DIR="${AVERITEC_BASE_RAT_DIR:-$REPO_ROOT/data/processed_rationales_averitec_decoupled_v1_v32pro_full_binary_official}"
VERDICTWRONG_RAT_DIR="${AVERITEC_CONTRADICTION_RAT_DIR:-$REPO_ROOT/data/processed_rationales_averitec_decoupled_verdictwrong_v1_v32pro_full_binary_official}"

OVERWRITE_ARGS=()
if [[ "$GEN_OVERWRITE" == "1" ]]; then
  OVERWRITE_ARGS+=(--overwrite)
  : > "$BASE_GEN_LOG"
  : > "$VERDICTWRONG_GEN_LOG"
else
  touch "$BASE_GEN_LOG" "$VERDICTWRONG_GEN_LOG"
fi
touch "$GPU_RUN_LOG"

if [[ ! -f "$PROCESSED_DIR/train.jsonl" || ! -f "$PROCESSED_DIR/dev.jsonl" || ! -f "$PROCESSED_DIR/test.jsonl" ]]; then
  log "processed full binary split missing, preprocessing AVeriTeC"
  python3 scripts/preprocess_averitec_claims_full_binary.py \
    --input-dir "$REPO_ROOT/data/averitec_raw" \
    --output-dir "$PROCESSED_DIR" \
    --dev-test-ratio 0.5 \
    --seed 42 >>"$LAUNCHER_LOG" 2>&1
fi

log "starting decoupled V3.2 full-binary API generation"
python3 scripts/generate_rationales_decoupled.py \
  --backend api \
  --model "Pro/deepseek-ai/DeepSeek-V3.2" \
  --api-url https://api.siliconflow.cn/v1/chat/completions \
  --input-dir "$PROCESSED_DIR" \
  --output-dir "$BASE_RAT_DIR" \
  --retries 3 \
  --sleep-seconds 1.0 \
  --request-timeout 180 \
  --max-output-tokens 256 \
  --splits train dev test \
  "${OVERWRITE_ARGS[@]}" >>"$BASE_GEN_LOG" 2>&1
log "finished decoupled V3.2 full-binary API generation"

log "starting verdictwrong-focus V3.2 full-binary API generation"
python3 scripts/generate_rationales_decoupled_verdict_wrong_focus.py \
  --backend api \
  --model "Pro/deepseek-ai/DeepSeek-V3.2" \
  --api-url https://api.siliconflow.cn/v1/chat/completions \
  --input-dir "$PROCESSED_DIR" \
  --output-dir "$VERDICTWRONG_RAT_DIR" \
  --retries 3 \
  --sleep-seconds 1.0 \
  --request-timeout 180 \
  --max-output-tokens 256 \
  --splits train dev test \
  "${OVERWRITE_ARGS[@]}" >>"$VERDICTWRONG_GEN_LOG" 2>&1
log "finished verdictwrong-focus V3.2 full-binary API generation"

log "waiting for gpu to run V3.2 upper-bound full chain"
wait_for_gpu_free
log "gpu is free, starting V3.2 upper-bound full chain"

exec env \
  AVERITEC_EXPERIMENT_TAG="hybrid_decoupled_verdictwrong_v1_v32pro_full_binary_official" \
  AVERITEC_BASE_RAT_DIR="data/processed_rationales_averitec_decoupled_v1_v32pro_full_binary_official" \
  AVERITEC_CONTRADICTION_RAT_DIR="data/processed_rationales_averitec_decoupled_verdictwrong_v1_v32pro_full_binary_official" \
  FILTERED_SELECTION_MODE="gold_consistent" \
  FILTERED_APPEND_BASE_RECORD_FOR_SELECTED="1" \
  bash scripts/run_averitec_hybrid_decoupled_verdictwrong_v32pro_upperbound.sh >>"$GPU_RUN_LOG" 2>&1
