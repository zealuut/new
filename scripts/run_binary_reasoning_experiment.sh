#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <scifact|cfever|chef>" >&2
  exit 1
fi

DATASET="$1"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

case "$DATASET" in
  scifact)
    PREPROCESS_SCRIPT="scripts/preprocess_scifact.py"
    RAW_DIR="data/scifact_raw"
    BASE_DIR="data/processed_base_scifact_binary_v1"
    RAT_DIR="data/processed_rationales_scifact_binary_v1_api7b"
    VERIFIER_DIR="data/verifier_dataset_scifact_binary_v1_candidate"
    GEN_BASE_DIR="data/generator_sft/scifact_binary_v1_base"
    GEN_FILTERED_DIR="data/generator_sft/scifact_binary_v1_filtered_top1"
    PROMPT_VARIANT="scifact_rules_v1"
    PREPROCESS_ARGS=(--mode full)
    ;;
  cfever)
    PREPROCESS_SCRIPT="scripts/preprocess_cfever.py"
    RAW_DIR="data/cfever_raw"
    BASE_DIR="data/processed_base_cfever_binary_v1"
    RAT_DIR="data/processed_rationales_cfever_binary_v1_api7b"
    VERIFIER_DIR="data/verifier_dataset_cfever_binary_v1_candidate"
    GEN_BASE_DIR="data/generator_sft/cfever_binary_v1_base"
    GEN_FILTERED_DIR="data/generator_sft/cfever_binary_v1_filtered_top1"
    PROMPT_VARIANT="cfever_rules_v1"
    PREPROCESS_ARGS=(--mode sample --train-size 2000 --dev-size 250 --test-size 250)
    ;;
  chef)
    PREPROCESS_SCRIPT="scripts/preprocess_chef.py"
    RAW_DIR="data/chef_raw"
    BASE_DIR="data/processed_base_chef_binary_v1"
    RAT_DIR="data/processed_rationales_chef_binary_v1_api7b"
    VERIFIER_DIR="data/verifier_dataset_chef_binary_v1_candidate"
    GEN_BASE_DIR="data/generator_sft/chef_binary_v1_base"
    GEN_FILTERED_DIR="data/generator_sft/chef_binary_v1_filtered_top1"
    PROMPT_VARIANT="chef_rules_v1"
    PREPROCESS_ARGS=(--mode sample --train-size 2000 --dev-size 250 --test-size 250)
    ;;
  *)
    echo "Unsupported dataset: $DATASET" >&2
    exit 1
    ;;
esac

EXPERIMENT_TAG="${DATASET}_binary_v1"
VERIFIER_RUN_NAME="distilroberta_${EXPERIMENT_TAG}"
GEN_BASE_RUN_NAME="flan_t5_small_${EXPERIMENT_TAG}_base"
GEN_FILTERED_RUN_NAME="flan_t5_small_${EXPERIMENT_TAG}_filtered_top1"
FILTERED_SELECTION_MODE="${FILTERED_SELECTION_MODE:-gold_consistent}"
FILTERED_MIN_SCORE="${FILTERED_MIN_SCORE:-}"
FILTERED_MIN_SCORE_MARGIN="${FILTERED_MIN_SCORE_MARGIN:-}"
FILTERED_MAX_LABEL_MISMATCH_ADVANTAGE="${FILTERED_MAX_LABEL_MISMATCH_ADVANTAGE:-}"
FILTERED_APPEND_BASE_RECORD_FOR_SELECTED="${FILTERED_APPEND_BASE_RECORD_FOR_SELECTED:-1}"

CANDIDATE_DIR="outputs/cross_dataset_candidates/${EXPERIMENT_TAG}"
RERANK_DIR="outputs/cross_dataset_rerank/${EXPERIMENT_TAG}"
EVAL_DIR="outputs/cross_dataset_eval/${EXPERIMENT_TAG}"

mkdir -p "$CANDIDATE_DIR" "$RERANK_DIR" "$EVAL_DIR"

FILTERED_ARGS=(
  --selection-mode "$FILTERED_SELECTION_MODE"
)
if [[ -n "$FILTERED_MIN_SCORE" ]]; then
  FILTERED_ARGS+=(--min-score "$FILTERED_MIN_SCORE")
fi
if [[ -n "$FILTERED_MIN_SCORE_MARGIN" ]]; then
  FILTERED_ARGS+=(--min-score-margin "$FILTERED_MIN_SCORE_MARGIN")
fi
if [[ -n "$FILTERED_MAX_LABEL_MISMATCH_ADVANTAGE" ]]; then
  FILTERED_ARGS+=(--max-label-mismatch-advantage "$FILTERED_MAX_LABEL_MISMATCH_ADVANTAGE")
fi
if [[ "$FILTERED_APPEND_BASE_RECORD_FOR_SELECTED" == "1" ]]; then
  FILTERED_ARGS+=(--append-base-record-for-selected)
fi

python3 "$PREPROCESS_SCRIPT" \
  --input-dir "$RAW_DIR" \
  --output-dir "$BASE_DIR" \
  --download-if-missing \
  --seed 42 \
  "${PREPROCESS_ARGS[@]}"

python3 scripts/generate_rationales.py \
  --backend api \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --api-url https://api.siliconflow.cn/v1/chat/completions \
  --input-dir "$BASE_DIR" \
  --output-dir "$RAT_DIR" \
  --prompt-variant "$PROMPT_VARIANT" \
  --splits train dev test \
  --retries 3 \
  --sleep-seconds 1.0 \
  --request-timeout 120 \
  --log-every 100 \
  --overwrite

python3 scripts/build_verifier_dataset.py \
  --input-dir "$RAT_DIR" \
  --output-dir "$VERIFIER_DIR" \
  --label-mode candidate

python3 scripts/build_generator_sft_dataset.py \
  --input-dir "$RAT_DIR" \
  --output-dir "$GEN_BASE_DIR" \
  --rationale-field positive_rationale \
  --input-mode claim_evidence

python3 scripts/train_verifier.py \
  --config configs/verifier_distilroberta_averitec_candidate_gpu.yaml \
  --run-name "$VERIFIER_RUN_NAME" \
  --data-dir "$VERIFIER_DIR/classification" \
  --pair-dir "$VERIFIER_DIR/pairs" \
  --output-root outputs/verifier_runs

VERIFIER_RUN_DIR="$(find outputs/verifier_runs -maxdepth 1 -type d -name "*${VERIFIER_RUN_NAME}" | sort | tail -n 1)"
echo "Verifier run: $VERIFIER_RUN_DIR"

python3 scripts/train_generator.py \
  --config configs/generator_flan_t5_small_averitec_base_gpu.yaml \
  --run-name "$GEN_BASE_RUN_NAME" \
  --data-dir "$GEN_BASE_DIR" \
  --output-dir "outputs/generator_runs/${GEN_BASE_RUN_NAME}"

GEN_BASE_RUN_DIR="outputs/generator_runs/${GEN_BASE_RUN_NAME}"
echo "Baseline generator run: $GEN_BASE_RUN_DIR"

python3 scripts/generate_generator_candidates.py \
  --run-dir "$GEN_BASE_RUN_DIR" \
  --input-path "$GEN_BASE_DIR/train.jsonl" \
  --output-path "$CANDIDATE_DIR/train_baseline.jsonl" \
  --summary-path "$CANDIDATE_DIR/train_baseline.summary.json" \
  --num-candidates 4 \
  --batch-size 8 \
  --max-new-tokens 96 \
  --temperature 0.8 \
  --top-p 0.95 \
  --do-sample \
  --input-mode claim_evidence

python3 scripts/generate_generator_candidates.py \
  --run-dir "$GEN_BASE_RUN_DIR" \
  --input-path "$GEN_BASE_DIR/test.jsonl" \
  --output-path "$CANDIDATE_DIR/test_baseline.jsonl" \
  --summary-path "$CANDIDATE_DIR/test_baseline.summary.json" \
  --num-candidates 4 \
  --batch-size 8 \
  --max-new-tokens 96 \
  --temperature 0.8 \
  --top-p 0.95 \
  --do-sample \
  --input-mode claim_evidence

python3 scripts/rerank_candidates.py \
  --candidate-path "$CANDIDATE_DIR/test_baseline.jsonl" \
  --method verifier_rerank \
  --run-dir "$VERIFIER_RUN_DIR" \
  --batch-size 32 \
  --output-path "$RERANK_DIR/test_baseline_verifier_rerank.jsonl"

python3 scripts/build_filtered_generator_dataset.py \
  --candidate-path "$CANDIDATE_DIR/train_baseline.jsonl" \
  --template-data-dir "$GEN_BASE_DIR" \
  --output-dir "$GEN_FILTERED_DIR" \
  --top-k 1 \
  --scorer-run-dir "$VERIFIER_RUN_DIR" \
  --batch-size 32 \
  "${FILTERED_ARGS[@]}"

python3 scripts/train_generator.py \
  --config configs/generator_flan_t5_small_averitec_filtered_top1_gpu.yaml \
  --run-name "$GEN_FILTERED_RUN_NAME" \
  --data-dir "$GEN_FILTERED_DIR" \
  --output-dir "outputs/generator_runs/${GEN_FILTERED_RUN_NAME}"

GEN_FILTERED_RUN_DIR="outputs/generator_runs/${GEN_FILTERED_RUN_NAME}"
echo "Filtered generator run: $GEN_FILTERED_RUN_DIR"

python3 scripts/generate_generator_candidates.py \
  --run-dir "$GEN_FILTERED_RUN_DIR" \
  --input-path "$GEN_BASE_DIR/test.jsonl" \
  --output-path "$CANDIDATE_DIR/test_filtered.jsonl" \
  --summary-path "$CANDIDATE_DIR/test_filtered.summary.json" \
  --num-candidates 4 \
  --batch-size 8 \
  --max-new-tokens 96 \
  --temperature 0.8 \
  --top-p 0.95 \
  --do-sample \
  --input-mode claim_evidence

python3 scripts/rerank_candidates.py \
  --candidate-path "$CANDIDATE_DIR/test_filtered.jsonl" \
  --method verifier_rerank \
  --run-dir "$VERIFIER_RUN_DIR" \
  --batch-size 32 \
  --output-path "$RERANK_DIR/test_filtered_verifier_rerank.jsonl"

python3 scripts/eval_rerank.py \
  --result-paths \
    "$RERANK_DIR/test_baseline_verifier_rerank.jsonl" \
    "$RERANK_DIR/test_filtered_verifier_rerank.jsonl" \
  --output-dir "$EVAL_DIR/comparison"

echo "Dataset experiment complete: $DATASET"
