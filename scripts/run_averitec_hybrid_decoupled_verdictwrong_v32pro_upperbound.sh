#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EXPERIMENT_TAG="${AVERITEC_EXPERIMENT_TAG:-hybrid_decoupled_verdictwrong_v1_v32pro_full_binary_official}"

export AVERITEC_EXPERIMENT_TAG="$EXPERIMENT_TAG"
export AVERITEC_BASE_RAT_DIR="${AVERITEC_BASE_RAT_DIR:-data/processed_rationales_averitec_decoupled_v1_v32pro_full_binary_official}"
export AVERITEC_CONTRADICTION_RAT_DIR="${AVERITEC_CONTRADICTION_RAT_DIR:-data/processed_rationales_averitec_decoupled_verdictwrong_v1_v32pro_full_binary_official}"
export AVERITEC_RAT_DIR="${AVERITEC_RAT_DIR:-data/processed_rationales_averitec_${EXPERIMENT_TAG}}"
export AVERITEC_VERIFIER_DATA_DIR="${AVERITEC_VERIFIER_DATA_DIR:-data/verifier_dataset_averitec_${EXPERIMENT_TAG}_grounded_candidate}"
export AVERITEC_GEN_BASE_DIR="${AVERITEC_GEN_BASE_DIR:-data/generator_sft/averitec_${EXPERIMENT_TAG}_base}"
export AVERITEC_GEN_FILTERED_DIR="${AVERITEC_GEN_FILTERED_DIR:-data/generator_sft/averitec_${EXPERIMENT_TAG}_filtered_top1}"
export AVERITEC_VERIFIER_RUN_NAME="${AVERITEC_VERIFIER_RUN_NAME:-distilroberta_averitec_${EXPERIMENT_TAG}_grounded}"
export AVERITEC_GEN_BASE_RUN_NAME="${AVERITEC_GEN_BASE_RUN_NAME:-flan_t5_small_averitec_base_${EXPERIMENT_TAG}}"
export AVERITEC_GEN_FILTERED_RUN_NAME="${AVERITEC_GEN_FILTERED_RUN_NAME:-flan_t5_small_averitec_filtered_top1_${EXPERIMENT_TAG}}"

export FILTERED_SELECTION_MODE="${FILTERED_SELECTION_MODE:-gold_consistent}"
export FILTERED_APPEND_BASE_RECORD_FOR_SELECTED="${FILTERED_APPEND_BASE_RECORD_FOR_SELECTED:-1}"

bash scripts/run_averitec_hybrid_decoupled_verdictwrong_full_gpu_experiment.sh

CANDIDATE_DIR="outputs/averitec_candidates/${EXPERIMENT_TAG}"
RERANK_DIR="outputs/averitec_rerank/${EXPERIMENT_TAG}"
EVAL_DIR="outputs/averitec_eval/${EXPERIMENT_TAG}"

python3 scripts/rerank_candidates.py \
  --candidate-path "$CANDIDATE_DIR/test_filtered.jsonl" \
  --method first_candidate \
  --output-path "$RERANK_DIR/test_filtered_first_candidate.jsonl"

python3 scripts/eval_rerank.py \
  --result-paths \
    "$RERANK_DIR/test_baseline_verifier_rerank.jsonl" \
    "$RERANK_DIR/test_filtered_verifier_rerank.jsonl" \
    "$RERANK_DIR/test_filtered_first_candidate.jsonl" \
  --output-dir "$EVAL_DIR/with_first_candidate_comparison"

echo "AVeriTeC V3.2 upper-bound experiment complete."
