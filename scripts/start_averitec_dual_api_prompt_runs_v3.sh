#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p "$REPO_ROOT/outputs/launcher"

LAUNCHER_LOG="$REPO_ROOT/outputs/launcher/averitec_dual_api_prompt_runs_v3_launcher.log"
LAUNCHER_PID_FILE="$REPO_ROOT/outputs/launcher/averitec_dual_api_prompt_runs_v3_launcher.pid"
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

processed_dir="$REPO_ROOT/data/processed_base_averitec_server"
skip_preprocess=0
if [[ -f "$processed_dir/train.jsonl" && -f "$processed_dir/dev.jsonl" && -f "$processed_dir/test.jsonl" ]]; then
  skip_preprocess=1
fi

run_variant() {
  local prompt_variant="$1"
  local output_dir="$2"
  local run_log="$3"

  rm -rf "$output_dir"
  : > "$run_log"
  log "Starting ${prompt_variant}"
  env \
    AVERITEC_SKIP_PREPROCESS="$skip_preprocess" \
    AVERITEC_RATIONALE_DIR="$output_dir" \
    RATIONALE_BACKEND="api" \
    RATIONALE_MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    RATIONALE_PROMPT_VARIANT="$prompt_variant" \
    RATIONALE_OVERWRITE="1" \
    bash scripts/run_averitec_rationale_generation.sh >>"$run_log" 2>&1
  log "Finished ${prompt_variant}"
}

load_local_env

log "Launcher started"
log "skip_preprocess=${skip_preprocess}"

run_variant \
  "averitec_rules_only_v3" \
  "$REPO_ROOT/data/processed_rationales_averitec_rules_only_v3_api7b" \
  "$REPO_ROOT/outputs/launcher/averitec_rules_only_v3_api7b_run.log"

run_variant \
  "averitec_microfewshot_v3" \
  "$REPO_ROOT/data/processed_rationales_averitec_microfewshot_v3_api7b" \
  "$REPO_ROOT/outputs/launcher/averitec_microfewshot_v3_api7b_run.log"

log "Launcher finished"
