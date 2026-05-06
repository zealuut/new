#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EXPERIMENT_TAG="${AVERITEC_EXPERIMENT_TAG:-hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official}"
BASE_RAT_DIR="${AVERITEC_BASE_RAT_DIR:-data/processed_rationales_averitec_decoupled_v1_api7b_full_binary_official}"
CONTRADICTION_RAT_DIR="${AVERITEC_CONTRADICTION_RAT_DIR:-data/processed_rationales_averitec_decoupled_verdictwrong_v1_api7b_full_binary_official}"
RAT_DIR="${AVERITEC_RAT_DIR:-data/processed_rationales_averitec_${EXPERIMENT_TAG}}"
VERIFIER_DATA_DIR="${AVERITEC_VERIFIER_DATA_DIR:-data/verifier_dataset_averitec_${EXPERIMENT_TAG}_grounded_candidate}"
GEN_BASE_DIR="${AVERITEC_GEN_BASE_DIR:-data/generator_sft/averitec_${EXPERIMENT_TAG}_base}"
GEN_FILTERED_DIR="${AVERITEC_GEN_FILTERED_DIR:-data/generator_sft/averitec_${EXPERIMENT_TAG}_filtered_top1}"

VERIFIER_RUN_NAME="${AVERITEC_VERIFIER_RUN_NAME:-distilroberta_averitec_${EXPERIMENT_TAG}_grounded}"
GEN_BASE_RUN_NAME="${AVERITEC_GEN_BASE_RUN_NAME:-flan_t5_small_averitec_base_${EXPERIMENT_TAG}}"
GEN_FILTERED_RUN_NAME="${AVERITEC_GEN_FILTERED_RUN_NAME:-flan_t5_small_averitec_filtered_top1_${EXPERIMENT_TAG}}"
FILTERED_SELECTION_MODE="${FILTERED_SELECTION_MODE:-gold_consistent}"
FILTERED_MIN_SCORE="${FILTERED_MIN_SCORE:-}"
FILTERED_MIN_SCORE_MARGIN="${FILTERED_MIN_SCORE_MARGIN:-}"
FILTERED_MAX_LABEL_MISMATCH_ADVANTAGE="${FILTERED_MAX_LABEL_MISMATCH_ADVANTAGE:-}"
FILTERED_APPEND_BASE_RECORD_FOR_SELECTED="${FILTERED_APPEND_BASE_RECORD_FOR_SELECTED:-1}"

CANDIDATE_DIR="outputs/averitec_candidates/${EXPERIMENT_TAG}"
RERANK_DIR="outputs/averitec_rerank/${EXPERIMENT_TAG}"
EVAL_DIR="outputs/averitec_eval/${EXPERIMENT_TAG}"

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

python3 scripts/build_averitec_hybrid_decoupled_verdictwrong_dataset.py \
  --base-input-dir "$BASE_RAT_DIR" \
  --contradiction-input-dir "$CONTRADICTION_RAT_DIR" \
  --output-dir "$RAT_DIR"

python3 scripts/build_verifier_dataset_grounded_decoupled.py \
  --input-dir "$RAT_DIR" \
  --output-dir "$VERIFIER_DATA_DIR" \
  --label-mode candidate

python3 scripts/build_generator_sft_dataset.py \
  --input-dir "$RAT_DIR" \
  --output-dir "$GEN_BASE_DIR" \
  --rationale-field positive_rationale \
  --input-mode claim_evidence

python3 scripts/train_verifier.py \
  --config configs/verifier_distilroberta_averitec_candidate_gpu.yaml \
  --run-name "$VERIFIER_RUN_NAME" \
  --data-dir "$VERIFIER_DATA_DIR/classification" \
  --pair-dir "$VERIFIER_DATA_DIR/pairs"

VERIFIER_RUN_DIR="$(find outputs/verifier_runs -maxdepth 1 -type d -name "*${VERIFIER_RUN_NAME}" | sort | tail -n 1)"
echo "Verifier run: $VERIFIER_RUN_DIR"

python3 scripts/analyze_verifier_pair_slices.py \
  --predictions-path "$VERIFIER_RUN_DIR/test_predictions.jsonl" \
  --pair-path "$VERIFIER_DATA_DIR/pairs/test.jsonl" \
  --output-path "$VERIFIER_RUN_DIR/test_pair_slices.json"

python3 scripts/train_generator.py \
  --config configs/generator_flan_t5_small_averitec_base_gpu.yaml \
  --run-name "$GEN_BASE_RUN_NAME" \
  --data-dir "$GEN_BASE_DIR"

GEN_BASE_RUN_DIR="$(find outputs/generator_runs -maxdepth 1 -type d -name "*${GEN_BASE_RUN_NAME}" | sort | tail -n 1)"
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

python3 scripts/eval_rerank.py \
  --result-paths "$RERANK_DIR/test_baseline_verifier_rerank.jsonl" \
  --output-dir "$EVAL_DIR/baseline_rerank"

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
  --data-dir "$GEN_FILTERED_DIR"

GEN_FILTERED_RUN_DIR="$(find outputs/generator_runs -maxdepth 1 -type d -name "*${GEN_FILTERED_RUN_NAME}" | sort | tail -n 1)"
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

echo "AVeriTeC hybrid decoupled+verdictwrong full GPU experiment complete."
