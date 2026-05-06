#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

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

load_local_env

RAW_DIR="${AVERITEC_RAW_DIR:-$REPO_ROOT/data/averitec_raw}"
PROCESSED_DIR="${AVERITEC_PROCESSED_DIR:-$REPO_ROOT/data/processed_base_averitec_server}"
OUTPUT_DIR="${AVERITEC_RATIONALE_DIR:-$REPO_ROOT/data/processed_rationales_averitec_server}"

TRAIN_SIZE="${AVERITEC_TRAIN_SIZE:-500}"
DEV_SIZE="${AVERITEC_DEV_SIZE:-100}"
TEST_SIZE="${AVERITEC_TEST_SIZE:-100}"
SEED="${AVERITEC_SEED:-42}"
SPLITS="${AVERITEC_SPLITS:-train dev test}"

BACKEND="${RATIONALE_BACKEND:-api}"
MODEL="${RATIONALE_MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
API_URL="${RATIONALE_API_URL:-https://api.siliconflow.cn/v1/chat/completions}"
PROMPT_VARIANT="${RATIONALE_PROMPT_VARIANT:-averitec_quality_v1}"
RETRIES="${RATIONALE_RETRIES:-3}"
SLEEP_SECONDS="${RATIONALE_SLEEP_SECONDS:-1.0}"
REQUEST_TIMEOUT="${RATIONALE_REQUEST_TIMEOUT:-120}"
MAX_OUTPUT_TOKENS="${RATIONALE_MAX_OUTPUT_TOKENS:-512}"
LOG_EVERY="${RATIONALE_LOG_EVERY:-50}"
MAX_SAMPLES="${RATIONALE_MAX_SAMPLES:-}"
OVERWRITE="${RATIONALE_OVERWRITE:-0}"
SKIP_PREPROCESS="${AVERITEC_SKIP_PREPROCESS:-0}"

if [[ "$BACKEND" == "api" ]]; then
  if ! resolve_api_key; then
    echo "Missing RATIONALE_API_KEY. Export it or provide it in one of the fallback env files."
    exit 1
  fi
fi

echo "Repo root: $REPO_ROOT"
echo "Raw data dir: $RAW_DIR"
echo "Processed dir: $PROCESSED_DIR"
echo "Rationale output dir: $OUTPUT_DIR"
echo "Model: $MODEL"
echo "Prompt variant: $PROMPT_VARIANT"
if [[ "$BACKEND" == "api" && -n "${RATIONALE_API_KEY_SOURCE:-}" ]]; then
  echo "API key source: $RATIONALE_API_KEY_SOURCE"
fi

if [[ "$SKIP_PREPROCESS" != "1" ]]; then
  python3 scripts/preprocess_averitec_claims.py \
    --input-dir "$RAW_DIR" \
    --output-dir "$PROCESSED_DIR" \
    --train-size "$TRAIN_SIZE" \
    --dev-size "$DEV_SIZE" \
    --test-size "$TEST_SIZE" \
    --seed "$SEED"
else
  echo "Skipping preprocess because AVERITEC_SKIP_PREPROCESS=1"
fi

IFS=' ' read -r -a SPLIT_ARRAY <<< "$SPLITS"

CMD=(
  python3 scripts/generate_rationales.py
  --backend "$BACKEND"
  --model "$MODEL"
  --api-url "$API_URL"
  --input-dir "$PROCESSED_DIR"
  --output-dir "$OUTPUT_DIR"
  --prompt-variant "$PROMPT_VARIANT"
  --retries "$RETRIES"
  --sleep-seconds "$SLEEP_SECONDS"
  --request-timeout "$REQUEST_TIMEOUT"
  --max-output-tokens "$MAX_OUTPUT_TOKENS"
  --log-every "$LOG_EVERY"
  --splits "${SPLIT_ARRAY[@]}"
)

if [[ -n "$MAX_SAMPLES" ]]; then
  CMD+=(--max-samples "$MAX_SAMPLES")
fi

if [[ "$OVERWRITE" == "1" ]]; then
  CMD+=(--overwrite)
fi

echo "Running rationale generation..."
"${CMD[@]}"

echo "Finished. Outputs are under: $OUTPUT_DIR"
