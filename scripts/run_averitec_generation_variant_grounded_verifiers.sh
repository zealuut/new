#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_one() {
  local experiment_tag="$1"
  local rationale_dir="$2"
  local verifier_data_dir="$3"
  local verifier_run_name="distilroberta_averitec_${experiment_tag}"

  python3 scripts/build_verifier_dataset_grounded_decoupled.py \
    --input-dir "$rationale_dir" \
    --output-dir "$verifier_data_dir" \
    --label-mode candidate

  python3 scripts/train_verifier.py \
    --config configs/verifier_distilroberta_averitec_candidate_gpu.yaml \
    --run-name "$verifier_run_name" \
    --data-dir "$verifier_data_dir/classification" \
    --pair-dir "$verifier_data_dir/pairs"

  local verifier_run_dir
  verifier_run_dir="$(find outputs/verifier_runs -maxdepth 1 -type d -name "*${verifier_run_name}" | sort | tail -n 1)"
  python3 scripts/analyze_verifier_pair_slices.py \
    --predictions-path "$verifier_run_dir/test_predictions.jsonl" \
    --pair-path "$verifier_data_dir/pairs/test.jsonl" \
    --output-path "$verifier_run_dir/test_pair_slices.json" \
    --group-field negative_mode

  echo "grounded verifier run complete: $verifier_run_dir"
}

run_one \
  "decoupled_raglite_v1_api7b_full_binary_official_grounded" \
  "data/processed_rationales_averitec_decoupled_raglite_v1_api7b_full_binary_official" \
  "data/verifier_dataset_averitec_decoupled_raglite_v1_grounded_candidate"

run_one \
  "two_stage_raglite_v1_api7b_full_binary_official_grounded" \
  "data/processed_rationales_averitec_two_stage_raglite_v1_api7b_full_binary_official" \
  "data/verifier_dataset_averitec_two_stage_raglite_v1_grounded_candidate"

run_one \
  "decoupled_verdictwrong_v1_api7b_full_binary_official_grounded" \
  "data/processed_rationales_averitec_decoupled_verdictwrong_v1_api7b_full_binary_official" \
  "data/verifier_dataset_averitec_decoupled_verdictwrong_v1_grounded_candidate"
