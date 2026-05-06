#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EXPERIMENT_TAG="${AVERITEC_EXPERIMENT_TAG:-hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official_dpo}"
BASE_GEN_RUN_DIR="${AVERITEC_BASE_GEN_RUN_DIR:-outputs/generator_runs/20260427_204219_flan_t5_small_averitec_base_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official}"
BASE_DATA_DIR="${AVERITEC_BASE_DATA_DIR:-data/generator_sft/averitec_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official_base}"
SCORER_RUN_DIR="${AVERITEC_SCORER_RUN_DIR:-outputs/verifier_runs/20260427_202236_distilroberta_averitec_decoupled_verdictwrong_v1_api7b_full_binary_official_grounded}"
DPO_DATA_DIR="${AVERITEC_DPO_DATA_DIR:-data/generator_dpo/averitec_hybrid_decoupled_verdictwrong_top_bottom}"
DPO_CONFIG="${AVERITEC_DPO_CONFIG:-configs/generator_flan_t5_averitec_hybrid_dpo_top_bottom.yaml}"
DPO_RUN_NAME="${AVERITEC_DPO_RUN_NAME:-flan_t5_small_averitec_hybrid_dpo_top_bottom}"

CANDIDATE_DIR="outputs/averitec_candidates/${EXPERIMENT_TAG}"
RERANK_DIR="outputs/averitec_rerank/${EXPERIMENT_TAG}"
EVAL_DIR="outputs/averitec_eval/${EXPERIMENT_TAG}"

mkdir -p "$CANDIDATE_DIR" "$RERANK_DIR" "$EVAL_DIR"

python3 scripts/generate_generator_candidates.py \
  --run-dir "$BASE_GEN_RUN_DIR" \
  --input-path "$BASE_DATA_DIR/dev.jsonl" \
  --output-path "$CANDIDATE_DIR/dev_baseline.jsonl" \
  --summary-path "$CANDIDATE_DIR/dev_baseline.summary.json" \
  --num-candidates 4 \
  --batch-size 8 \
  --max-new-tokens 96 \
  --temperature 0.8 \
  --top-p 0.95 \
  --do-sample \
  --input-mode claim_evidence

python3 scripts/build_dpo_pairs.py \
  --train-candidate-path "outputs/averitec_candidates/hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official/train_baseline.jsonl" \
  --dev-candidate-path "$CANDIDATE_DIR/dev_baseline.jsonl" \
  --template-data-dir "$BASE_DATA_DIR" \
  --output-dir "$DPO_DATA_DIR" \
  --scorer-run-dir "$SCORER_RUN_DIR" \
  --batch-size 32 \
  --min-score-margin 0.05 \
  --require-chosen-correct

python3 scripts/train_generator_dpo.py \
  --config "$DPO_CONFIG" \
  --run-name "$DPO_RUN_NAME"

DPO_RUN_DIR="$(find outputs/generator_runs -maxdepth 1 -type d -name "*${DPO_RUN_NAME}" | sort | tail -n 1)"
echo "DPO generator run: $DPO_RUN_DIR"

python3 scripts/generate_generator_candidates.py \
  --run-dir "$DPO_RUN_DIR" \
  --input-path "$BASE_DATA_DIR/test.jsonl" \
  --output-path "$CANDIDATE_DIR/test_dpo.jsonl" \
  --summary-path "$CANDIDATE_DIR/test_dpo.summary.json" \
  --num-candidates 4 \
  --batch-size 8 \
  --max-new-tokens 96 \
  --temperature 0.8 \
  --top-p 0.95 \
  --do-sample \
  --input-mode claim_evidence

python3 scripts/rerank_candidates.py \
  --candidate-path "$CANDIDATE_DIR/test_dpo.jsonl" \
  --method verifier_rerank \
  --run-dir "$SCORER_RUN_DIR" \
  --batch-size 32 \
  --output-path "$RERANK_DIR/test_dpo_verifier_rerank.jsonl"

python3 scripts/eval_rerank.py \
  --result-paths "$RERANK_DIR/test_dpo_verifier_rerank.jsonl" \
  --output-dir "$EVAL_DIR/dpo_rerank"

echo "AVeriTeC hybrid-base DPO experiment complete."
