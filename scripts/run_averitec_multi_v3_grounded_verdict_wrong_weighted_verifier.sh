#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EXPERIMENT_TAG="${AVERITEC_EXPERIMENT_TAG:-firstpass_multi_v3_grounded_verdict_wrong_weighted_api7b_full_binary_official}"
RAT_DIR="${AVERITEC_RAT_DIR:-data/averitec_firstpass_multi_v3_api7b_full_binary_official}"
VERIFIER_DATA_DIR="${AVERITEC_VERIFIER_DATA_DIR:-data/verifier_dataset_averitec_firstpass_multi_v3_grounded_candidate}"
VERIFIER_RUN_NAME="${AVERITEC_VERIFIER_RUN_NAME:-distilroberta_averitec_${EXPERIMENT_TAG}}"
MAX_UNGROUNDED_PER_SAMPLE="${AVERITEC_MAX_UNGROUNDED_PER_SAMPLE:-2}"
POSITIVE_SAMPLE_WEIGHT="${AVERITEC_POSITIVE_SAMPLE_WEIGHT:-1.0}"
UNGROUNDED_SAMPLE_WEIGHT="${AVERITEC_UNGROUNDED_SAMPLE_WEIGHT:-1.0}"
VERDICT_WRONG_SAMPLE_WEIGHT="${AVERITEC_VERDICT_WRONG_SAMPLE_WEIGHT:-2.0}"

python3 scripts/build_verifier_dataset_multi_v3_grounded.py \
  --input-dir "$RAT_DIR" \
  --output-dir "$VERIFIER_DATA_DIR" \
  --max-ungrounded-per-sample "$MAX_UNGROUNDED_PER_SAMPLE"

python3 scripts/train_verifier.py \
  --config configs/verifier_distilroberta_averitec_candidate_gpu.yaml \
  --run-name "$VERIFIER_RUN_NAME" \
  --data-dir "$VERIFIER_DATA_DIR/classification" \
  --pair-dir "$VERIFIER_DATA_DIR/pairs" \
  --positive-sample-weight "$POSITIVE_SAMPLE_WEIGHT" \
  --ungrounded-sample-weight "$UNGROUNDED_SAMPLE_WEIGHT" \
  --verdict-wrong-sample-weight "$VERDICT_WRONG_SAMPLE_WEIGHT"

VERIFIER_RUN_DIR="$(find outputs/verifier_runs -maxdepth 1 -type d -name "*${VERIFIER_RUN_NAME}" | sort | tail -n 1)"
python3 scripts/analyze_verifier_pair_slices.py \
  --predictions-path "$VERIFIER_RUN_DIR/test_predictions.jsonl" \
  --pair-path "$VERIFIER_DATA_DIR/pairs/test.jsonl" \
  --output-path "$VERIFIER_RUN_DIR/test_pair_slices.json" \
  --group-field negative_mode

echo "multi_v3 grounded verdict_wrong weighted verifier run complete: $VERIFIER_RUN_DIR"
