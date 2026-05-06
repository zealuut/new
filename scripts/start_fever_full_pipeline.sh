#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -z "${RATIONALE_API_KEY:-}" ]]; then
  echo "Missing RATIONALE_API_KEY in environment." >&2
  exit 1
fi

LOG_DIR="outputs/launcher"
mkdir -p "$LOG_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="$LOG_DIR/fever_full_pipeline_${TIMESTAMP}.log"
PID_PATH="$LOG_DIR/fever_full_pipeline_${TIMESTAMP}.pid"

nohup python3 scripts/run_fever_pipeline.py \
  --config configs/pipeline_fever_full.yaml \
  >"$LOG_PATH" 2>&1 &

PIPELINE_PID=$!
echo "$PIPELINE_PID" > "$PID_PATH"

echo "Started FEVER full pipeline."
echo "PID: $PIPELINE_PID"
echo "Log: $LOG_PATH"
echo "Pid file: $PID_PATH"
