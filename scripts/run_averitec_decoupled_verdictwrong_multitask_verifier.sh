#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EXPERIMENT_TAG="${AVERITEC_EXPERIMENT_TAG:-decoupled_verdictwrong_v1_multitask_grounded}"
VERIFIER_DATA_DIR="${AVERITEC_VERIFIER_DATA_DIR:-data/verifier_dataset_averitec_decoupled_verdictwrong_v1_grounded_candidate}"
VERIFIER_RUN_NAME="${AVERITEC_VERIFIER_RUN_NAME:-distilroberta_averitec_${EXPERIMENT_TAG}}"

python3 scripts/train_verifier_multitask.py \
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

echo "AVeriTeC decoupled verdictwrong multitask verifier complete."
