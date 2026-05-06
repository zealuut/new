#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

LAUNCHER_DIR="$REPO_ROOT/outputs/launcher"
mkdir -p "$LAUNCHER_DIR"

LAUNCHER_LOG="$LAUNCHER_DIR/averitec_generation_variant_sweep_launcher.log"
PID_FILE="$LAUNCHER_DIR/averitec_generation_variant_sweep_launcher.pid"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LAUNCHER_LOG"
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

launch_job() {
  local job_name="$1"
  local log_path="$2"
  local pid_path="$3"
  shift 3
  nohup "$@" >>"$log_path" 2>&1 &
  local child_pid="$!"
  printf '%s\n' "$child_pid" > "$pid_path"
  log "started $job_name pid=$child_pid log=$(basename "$log_path")"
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
if [[ ! -f "$PROCESSED_DIR/train.jsonl" || ! -f "$PROCESSED_DIR/dev.jsonl" || ! -f "$PROCESSED_DIR/test.jsonl" ]]; then
  log "processed full binary split missing, preprocessing AVeriTeC"
  python3 scripts/preprocess_averitec_claims_full_binary.py \
    --input-dir "$REPO_ROOT/data/averitec_raw" \
    --output-dir "$PROCESSED_DIR" \
    --dev-test-ratio 0.5 \
    --seed 42 >>"$LAUNCHER_LOG" 2>&1
fi

launch_job \
  "decoupled_raglite" \
  "$LAUNCHER_DIR/averitec_decoupled_raglite_run.log" \
  "$LAUNCHER_DIR/averitec_decoupled_raglite_run.pid" \
  python3 scripts/generate_rationales_decoupled_raglite.py \
    --backend api \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --api-url https://api.siliconflow.cn/v1/chat/completions \
    --input-dir "$PROCESSED_DIR" \
    --output-dir "$REPO_ROOT/data/processed_rationales_averitec_decoupled_raglite_v1_api7b_full_binary_official" \
    --splits train dev test

launch_job \
  "two_stage_raglite" \
  "$LAUNCHER_DIR/averitec_two_stage_raglite_run.log" \
  "$LAUNCHER_DIR/averitec_two_stage_raglite_run.pid" \
  python3 scripts/generate_rationales_decoupled_two_stage.py \
    --backend api \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --api-url https://api.siliconflow.cn/v1/chat/completions \
    --input-dir "$PROCESSED_DIR" \
    --output-dir "$REPO_ROOT/data/processed_rationales_averitec_two_stage_raglite_v1_api7b_full_binary_official" \
    --splits train dev test

launch_job \
  "firstpass_multi_raglite" \
  "$LAUNCHER_DIR/averitec_firstpass_multi_raglite_run.log" \
  "$LAUNCHER_DIR/averitec_firstpass_multi_raglite_run.pid" \
  python3 scripts/generate_averitec_firstpass_multi_raglite_predictions.py \
    --backend api \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --api-url https://api.siliconflow.cn/v1/chat/completions \
    --input-dir "$PROCESSED_DIR" \
    --output-dir "$REPO_ROOT/data/averitec_firstpass_multi_raglite_v1_api7b_full_binary_official" \
    --target-k 6 \
    --max-attempts 16 \
    --splits train dev test

launch_job \
  "decoupled_verdict_wrong_focus" \
  "$LAUNCHER_DIR/averitec_decoupled_verdict_wrong_focus_run.log" \
  "$LAUNCHER_DIR/averitec_decoupled_verdict_wrong_focus_run.pid" \
  python3 scripts/generate_rationales_decoupled_verdict_wrong_focus.py \
    --backend api \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --api-url https://api.siliconflow.cn/v1/chat/completions \
    --input-dir "$PROCESSED_DIR" \
    --output-dir "$REPO_ROOT/data/processed_rationales_averitec_decoupled_verdictwrong_v1_api7b_full_binary_official" \
    --splits train dev test

log "all generation variants launched"
