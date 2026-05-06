#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p outputs/launcher
LOG_PATH="outputs/launcher/averitec_rationale_local_gpu_launcher.log"
RUN_LOG_PATH="outputs/launcher/averitec_rationale_local_gpu_run.log"

echo "[$(date '+%F %T')] launcher started" >> "$LOG_PATH"

while true; do
  GPU_LINE="$(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | head -n 1)"
  FREE_MEM="$(printf '%s' "$GPU_LINE" | cut -d',' -f1 | tr -d ' ')"
  GPU_UTIL="$(printf '%s' "$GPU_LINE" | cut -d',' -f2 | tr -d ' ')"
  COMPUTE_PIDS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^$/d' | wc -l | tr -d ' ')"

  echo "[$(date '+%F %T')] free_mem=${FREE_MEM}MiB gpu_util=${GPU_UTIL}% compute_pids=${COMPUTE_PIDS}" >> "$LOG_PATH"

  if [ "${COMPUTE_PIDS}" -eq 0 ] && [ "${FREE_MEM}" -ge 18000 ] && [ "${GPU_UTIL}" -le 20 ]; then
    echo "[$(date '+%F %T')] gpu is free, starting local rationale generation" >> "$LOG_PATH"
    exec env \
      HF_ENDPOINT="https://hf-mirror.com" \
      AVERITEC_SKIP_PREPROCESS=1 \
      AVERITEC_RATIONALE_DIR="$REPO_ROOT/data/processed_rationales_averitec_quality_v1_local7b" \
      RATIONALE_BACKEND=local \
      RATIONALE_MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
      RATIONALE_PROMPT_VARIANT=averitec_quality_v1 \
      RATIONALE_OVERWRITE=1 \
      RATIONALE_MAX_OUTPUT_TOKENS=512 \
      bash scripts/run_averitec_rationale_generation.sh >> "$RUN_LOG_PATH" 2>&1
  fi

  sleep 300
done
