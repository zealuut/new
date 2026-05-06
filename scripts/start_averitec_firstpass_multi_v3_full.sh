#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

: "${RATIONALE_API_KEY:?Please export RATIONALE_API_KEY before running this script.}"

mkdir -p "$ROOT_DIR/outputs/launcher"

python3 scripts/generate_averitec_firstpass_multi_predictions.py \
  --backend api \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --api-url https://api.siliconflow.cn/v1/chat/completions \
  --api-key "$RATIONALE_API_KEY" \
  --input-dir "$ROOT_DIR/data/processed_base_averitec_full_binary_official" \
  --output-dir "$ROOT_DIR/data/averitec_firstpass_multi_v3_api7b_full_binary_official" \
  --target-k 4 \
  --max-attempts 12 \
  --retries 1 \
  --temperature 0.65 \
  --request-timeout 60 \
  --max-output-tokens 256 \
  --splits train dev test \
  --log-every 25 \
  --overwrite
