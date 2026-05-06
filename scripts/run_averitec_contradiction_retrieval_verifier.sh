#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EXPERIMENT_TAG="${AVERITEC_EXPERIMENT_TAG:-contradiction_retrieval_v1_api7b}"
RAT_DIR="${AVERITEC_RAT_DIR:-data/processed_rationales_averitec_contradiction_retrieval_v1_api7b}"
VERIFIER_DATA_DIR="${AVERITEC_VERIFIER_DATA_DIR:-data/verifier_dataset_averitec_contradiction_retrieval_v1_candidate}"
VERIFIER_RUN_NAME="${AVERITEC_VERIFIER_RUN_NAME:-distilroberta_averitec_${EXPERIMENT_TAG}}"

python3 scripts/build_verifier_dataset.py \
  --input-dir "$RAT_DIR" \
  --output-dir "$VERIFIER_DATA_DIR" \
  --label-mode candidate

python3 scripts/train_verifier.py \
  --config configs/verifier_distilroberta_averitec_candidate_gpu.yaml \
  --run-name "$VERIFIER_RUN_NAME" \
  --data-dir "$VERIFIER_DATA_DIR/classification" \
  --pair-dir "$VERIFIER_DATA_DIR/pairs"

VERIFIER_RUN_DIR="$(find outputs/verifier_runs -maxdepth 1 -type d -name "*${VERIFIER_RUN_NAME}" | sort | tail -n 1)"
echo "Verifier run: $VERIFIER_RUN_DIR"
echo "AVeriTeC contradiction-retrieval verifier run complete."
