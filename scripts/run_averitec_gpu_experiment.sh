#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

RAT_DIR="data/processed_rationales_averitec_server"
VERIFIER_DATA_DIR="data/verifier_dataset_averitec_candidate"
GEN_BASE_DIR="data/generator_sft/averitec_base"
GEN_FILTERED_DIR="data/generator_sft/averitec_filtered_top1"
FILTERED_SELECTION_MODE="${FILTERED_SELECTION_MODE:-gold_consistent}"
FILTERED_MIN_SCORE="${FILTERED_MIN_SCORE:-}"
FILTERED_MIN_SCORE_MARGIN="${FILTERED_MIN_SCORE_MARGIN:-}"
FILTERED_MAX_LABEL_MISMATCH_ADVANTAGE="${FILTERED_MAX_LABEL_MISMATCH_ADVANTAGE:-}"
FILTERED_APPEND_BASE_RECORD_FOR_SELECTED="${FILTERED_APPEND_BASE_RECORD_FOR_SELECTED:-1}"

mkdir -p outputs/averitec_candidates outputs/averitec_rerank outputs/averitec_eval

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

python3 scripts/build_verifier_dataset.py \
  --input-dir "$RAT_DIR" \
  --output-dir "$VERIFIER_DATA_DIR" \
  --label-mode candidate

python3 scripts/build_generator_sft_dataset.py \
  --input-dir "$RAT_DIR" \
  --output-dir "$GEN_BASE_DIR" \
  --rationale-field positive_rationale \
  --input-mode claim_evidence

python3 scripts/train_verifier.py \
  --config configs/verifier_distilroberta_averitec_candidate_gpu.yaml

VERIFIER_RUN_DIR="$(find outputs/verifier_runs -maxdepth 1 -type d -name '*distilroberta_averitec_candidate_gpu' | sort | tail -n 1)"
echo "Verifier run: $VERIFIER_RUN_DIR"

python3 scripts/train_generator.py \
  --config configs/generator_flan_t5_small_averitec_base_gpu.yaml

GEN_BASE_RUN_DIR="$(find outputs/generator_runs -maxdepth 1 -type d -name '*flan_t5_small_averitec_base_gpu' | sort | tail -n 1)"
echo "Baseline generator run: $GEN_BASE_RUN_DIR"

python3 scripts/generate_generator_candidates.py \
  --run-dir "$GEN_BASE_RUN_DIR" \
  --input-path "$GEN_BASE_DIR/train.jsonl" \
  --output-path outputs/averitec_candidates/train_baseline.jsonl \
  --summary-path outputs/averitec_candidates/train_baseline.summary.json \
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
  --output-path outputs/averitec_candidates/test_baseline.jsonl \
  --summary-path outputs/averitec_candidates/test_baseline.summary.json \
  --num-candidates 4 \
  --batch-size 8 \
  --max-new-tokens 96 \
  --temperature 0.8 \
  --top-p 0.95 \
  --do-sample \
  --input-mode claim_evidence

python3 scripts/rerank_candidates.py \
  --candidate-path outputs/averitec_candidates/test_baseline.jsonl \
  --method verifier_rerank \
  --run-dir "$VERIFIER_RUN_DIR" \
  --batch-size 32 \
  --output-path outputs/averitec_rerank/test_baseline_verifier_rerank.jsonl

python3 scripts/eval_rerank.py \
  --result-paths outputs/averitec_rerank/test_baseline_verifier_rerank.jsonl \
  --output-dir outputs/averitec_eval/baseline_rerank

python3 scripts/build_filtered_generator_dataset.py \
  --candidate-path outputs/averitec_candidates/train_baseline.jsonl \
  --template-data-dir "$GEN_BASE_DIR" \
  --output-dir "$GEN_FILTERED_DIR" \
  --top-k 1 \
  --scorer-run-dir "$VERIFIER_RUN_DIR" \
  --batch-size 32 \
  "${FILTERED_ARGS[@]}"

python3 scripts/train_generator.py \
  --config configs/generator_flan_t5_small_averitec_filtered_top1_gpu.yaml

GEN_FILTERED_RUN_DIR="$(find outputs/generator_runs -maxdepth 1 -type d -name '*flan_t5_small_averitec_filtered_top1_gpu' | sort | tail -n 1)"
echo "Filtered generator run: $GEN_FILTERED_RUN_DIR"

python3 scripts/generate_generator_candidates.py \
  --run-dir "$GEN_FILTERED_RUN_DIR" \
  --input-path "$GEN_BASE_DIR/test.jsonl" \
  --output-path outputs/averitec_candidates/test_filtered.jsonl \
  --summary-path outputs/averitec_candidates/test_filtered.summary.json \
  --num-candidates 4 \
  --batch-size 8 \
  --max-new-tokens 96 \
  --temperature 0.8 \
  --top-p 0.95 \
  --do-sample \
  --input-mode claim_evidence

python3 scripts/rerank_candidates.py \
  --candidate-path outputs/averitec_candidates/test_filtered.jsonl \
  --method verifier_rerank \
  --run-dir "$VERIFIER_RUN_DIR" \
  --batch-size 32 \
  --output-path outputs/averitec_rerank/test_filtered_verifier_rerank.jsonl

python3 scripts/eval_rerank.py \
  --result-paths \
    outputs/averitec_rerank/test_baseline_verifier_rerank.jsonl \
    outputs/averitec_rerank/test_filtered_verifier_rerank.jsonl \
  --output-dir outputs/averitec_eval/comparison

echo "AVeriTeC GPU experiment complete."
