#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EXPERIMENT_TAG="${AVERITEC_EXPERIMENT_TAG:-hybrid_decoupled_verdictwrong_v1_v32pro_full_binary_official}"
VERIFIER_DATA_DIR="${AVERITEC_VERIFIER_DATA_DIR:-data/verifier_dataset_averitec_${EXPERIMENT_TAG}_grounded_candidate}"
VERIFIER_RUN_NAME="${AVERITEC_VERIFIER_RUN_NAME:-distilroberta_averitec_${EXPERIMENT_TAG}_multitask_grounded}"

CANDIDATE_DIR="outputs/averitec_candidates/${EXPERIMENT_TAG}"
RERANK_DIR="outputs/averitec_rerank/${EXPERIMENT_TAG}_multitask"
EVAL_DIR="outputs/averitec_eval/${EXPERIMENT_TAG}_multitask"

mkdir -p "$CANDIDATE_DIR" "$RERANK_DIR" "$EVAL_DIR"

python3 scripts/train_verifier_multitask.py \
  --config configs/verifier_distilroberta_averitec_candidate_gpu.yaml \
  --run-name "$VERIFIER_RUN_NAME" \
  --data-dir "$VERIFIER_DATA_DIR/classification" \
  --pair-dir "$VERIFIER_DATA_DIR/pairs" \
  --verdict-wrong-sample-weight "${AVERITEC_VERDICT_WRONG_SAMPLE_WEIGHT:-2.0}" \
  --ungrounded-sample-weight "${AVERITEC_UNGROUNDED_SAMPLE_WEIGHT:-1.0}" \
  --positive-sample-weight "${AVERITEC_POSITIVE_SAMPLE_WEIGHT:-1.0}"

VERIFIER_RUN_DIR="$(find outputs/verifier_runs -maxdepth 1 -type d -name "*${VERIFIER_RUN_NAME}" | sort | tail -n 1)"
echo "Multitask verifier run: $VERIFIER_RUN_DIR"

python3 scripts/analyze_verifier_pair_slices.py \
  --predictions-path "$VERIFIER_RUN_DIR/test_predictions.jsonl" \
  --pair-path "$VERIFIER_DATA_DIR/pairs/test.jsonl" \
  --output-path "$VERIFIER_RUN_DIR/test_pair_slices.json" \
  --group-field negative_mode

python3 scripts/rerank_candidates.py \
  --candidate-path "$CANDIDATE_DIR/test_baseline.jsonl" \
  --method verifier_rerank \
  --run-dir "$VERIFIER_RUN_DIR" \
  --batch-size 32 \
  --output-path "$RERANK_DIR/test_baseline_multitask_verifier_rerank.jsonl"

python3 scripts/rerank_candidates.py \
  --candidate-path "$CANDIDATE_DIR/test_filtered.jsonl" \
  --method verifier_rerank \
  --run-dir "$VERIFIER_RUN_DIR" \
  --batch-size 32 \
  --output-path "$RERANK_DIR/test_filtered_multitask_verifier_rerank.jsonl"

python3 scripts/rerank_candidates.py \
  --candidate-path "$CANDIDATE_DIR/test_filtered.jsonl" \
  --method first_candidate \
  --output-path "$RERANK_DIR/test_filtered_first_candidate.jsonl"

python3 scripts/eval_rerank.py \
  --result-paths \
    "$RERANK_DIR/test_baseline_multitask_verifier_rerank.jsonl" \
    "$RERANK_DIR/test_filtered_multitask_verifier_rerank.jsonl" \
    "$RERANK_DIR/test_filtered_first_candidate.jsonl" \
  --output-dir "$EVAL_DIR/comparison"

echo "AVeriTeC V3.2 multitask scorer experiment complete."
