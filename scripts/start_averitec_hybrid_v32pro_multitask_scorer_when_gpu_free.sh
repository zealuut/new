#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

LAUNCHER_DIR="$REPO_ROOT/outputs/launcher"
mkdir -p "$LAUNCHER_DIR"

LAUNCHER_LOG="$LAUNCHER_DIR/averitec_hybrid_v32pro_multitask_scorer_launcher.log"
GPU_RUN_LOG="$LAUNCHER_DIR/averitec_hybrid_v32pro_multitask_scorer_gpu.log"
PID_FILE="$LAUNCHER_DIR/averitec_hybrid_v32pro_multitask_scorer_launcher.pid"
CHECK_INTERVAL_SECONDS="${CHECK_INTERVAL_SECONDS:-300}"
GPU_INDEX="${GPU_INDEX:-0}"
MAX_BUSY_UTIL="${MAX_BUSY_UTIL:-10}"
MAX_BUSY_MEMORY_MIB="${MAX_BUSY_MEMORY_MIB:-2000}"

log() {
  printf '%s | %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LAUNCHER_LOG"
}

gpu_is_free() {
  local line
  line="$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i "$GPU_INDEX" 2>/dev/null | head -n 1 || true)"
  if [[ ! "$line" =~ ^[0-9]+[[:space:]]*,[[:space:]]*[0-9]+$ ]]; then
    return 1
  fi
  local mem_used util
  mem_used="$(printf '%s' "$line" | cut -d',' -f1 | tr -d ' ')"
  util="$(printf '%s' "$line" | cut -d',' -f2 | tr -d ' ')"
  if (( mem_used <= MAX_BUSY_MEMORY_MIB && util <= MAX_BUSY_UTIL )); then
    return 0
  fi
  return 1
}

echo "$$" > "$PID_FILE"
: > "$LAUNCHER_LOG"
log "launcher started"

while ! gpu_is_free; do
  log "gpu busy, waiting ${CHECK_INTERVAL_SECONDS}s"
  sleep "$CHECK_INTERVAL_SECONDS"
done

log "gpu is free, starting multitask scorer experiment"
bash scripts/run_averitec_hybrid_decoupled_verdictwrong_v32pro_multitask_scorer.sh >>"$GPU_RUN_LOG" 2>&1
log "multitask scorer experiment finished"
