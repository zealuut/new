#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

LAUNCHER_DIR="$REPO_ROOT/outputs/launcher"
mkdir -p "$LAUNCHER_DIR"

LAUNCHER_LOG="$LAUNCHER_DIR/averitec_multi_v3_grounded_verdict_wrong_weighted_launcher.log"
GPU_RUN_LOG="$LAUNCHER_DIR/averitec_multi_v3_grounded_verdict_wrong_weighted_verifier.log"
PID_FILE="$LAUNCHER_DIR/averitec_multi_v3_grounded_verdict_wrong_weighted_launcher.pid"

CHECK_INTERVAL_SECONDS="${CHECK_INTERVAL_SECONDS:-300}"
GPU_INDEX="${GPU_INDEX:-0}"
MAX_BUSY_UTIL="${MAX_BUSY_UTIL:-10}"
MAX_BUSY_MEMORY_MIB="${MAX_BUSY_MEMORY_MIB:-2000}"

log() {
  printf '%s | %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LAUNCHER_LOG"
}

gpu_is_free() {
  local line
  line="$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i "$GPU_INDEX" | head -n 1)"
  local mem_used util
  mem_used="$(printf '%s' "$line" | cut -d',' -f1 | tr -d ' ')"
  util="$(printf '%s' "$line" | cut -d',' -f2 | tr -d ' ')"
  [[ -n "$mem_used" && -n "$util" ]] || return 1
  if (( mem_used <= MAX_BUSY_MEMORY_MIB && util <= MAX_BUSY_UTIL )); then
    return 0
  fi
  return 1
}

echo "$$" > "$PID_FILE"
log "launcher started"

while ! gpu_is_free; do
  log "gpu busy, waiting ${CHECK_INTERVAL_SECONDS}s"
  sleep "$CHECK_INTERVAL_SECONDS"
done

log "gpu is free, starting multi_v3 grounded verdict_wrong weighted verifier"
bash scripts/run_averitec_multi_v3_grounded_verdict_wrong_weighted_verifier.sh >>"$GPU_RUN_LOG" 2>&1
log "multi_v3 grounded verdict_wrong weighted verifier finished"
