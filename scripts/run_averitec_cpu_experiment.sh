#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

VERIFIER_TRAIN_MAX="${AVERITEC_VERIFIER_TRAIN_MAX:-600}"
VERIFIER_EPOCHS="${AVERITEC_VERIFIER_EPOCHS:-1}"
GENERATOR_TRAIN_MAX="${AVERITEC_GENERATOR_TRAIN_MAX:-200}"
GENERATOR_DEV_MAX="${AVERITEC_GENERATOR_DEV_MAX:-50}"
GENERATOR_TEST_MAX="${AVERITEC_GENERATOR_TEST_MAX:-50}"
GENERATOR_EPOCHS="${AVERITEC_GENERATOR_EPOCHS:-1}"
NUM_CANDIDATES="${AVERITEC_NUM_CANDIDATES:-4}"
RERANK_BATCH_SIZE="${AVERITEC_RERANK_BATCH_SIZE:-16}"

RAT_DIR="data/processed_rationales_averitec_server"
VERIFIER_DATA_DIR="data/verifier_dataset_averitec_candidate"
GEN_BASE_DIR="data/generator_sft/averitec_base"
GEN_FILTERED_DIR="data/generator_sft/averitec_filtered_top1"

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
  --config configs/verifier_roberta_averitec_candidate.yaml \
  --run-name roberta_averitec_candidate_cpu_small \
  --num-epochs "$VERIFIER_EPOCHS" \
  --max-train-examples "$VERIFIER_TRAIN_MAX"

VERIFIER_RUN_DIR="$(find outputs/verifier_runs -maxdepth 1 -type d -name '*roberta_averitec_candidate_cpu_small' | sort | tail -n 1)"
echo "Verifier run: $VERIFIER_RUN_DIR"

python3 scripts/train_generator.py \
  --config configs/generator_gtr_t5_averitec_base.yaml \
  --run-name generator_gtr_t5_averitec_base_cpu_small \
  --num-epochs "$GENERATOR_EPOCHS" \
  --max-train-examples "$GENERATOR_TRAIN_MAX" \
  --max-dev-examples "$GENERATOR_DEV_MAX" \
  --max-test-examples "$GENERATOR_TEST_MAX"

GEN_BASE_RUN_DIR="$(find outputs/generator_runs -maxdepth 1 -type d -name '*generator_gtr_t5_averitec_base_cpu_small' | sort | tail -n 1)"
echo "Baseline generator run: $GEN_BASE_RUN_DIR"

mkdir -p outputs/averitec_candidates outputs/averitec_rerank outputs/averitec_eval

python3 scripts/generate_generator_candidates.py \
  --run-dir "$GEN_BASE_RUN_DIR" \
  --input-path "$GEN_BASE_DIR/train.jsonl" \
  --output-path outputs/averitec_candidates/train_baseline.jsonl \
  --summary-path outputs/averitec_candidates/train_baseline.summary.json \
  --num-candidates "$NUM_CANDIDATES" \
  --batch-size 4 \
  --max-samples "$GENERATOR_TRAIN_MAX" \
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
  --num-candidates "$NUM_CANDIDATES" \
  --batch-size 4 \
  --max-samples "$GENERATOR_TEST_MAX" \
  --max-new-tokens 96 \
  --temperature 0.8 \
  --top-p 0.95 \
  --do-sample \
  --input-mode claim_evidence

python3 scripts/rerank_candidates.py \
  --candidate-path outputs/averitec_candidates/test_baseline.jsonl \
  --method verifier_rerank \
  --run-dir "$VERIFIER_RUN_DIR" \
  --batch-size "$RERANK_BATCH_SIZE" \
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
  --batch-size "$RERANK_BATCH_SIZE"

python3 scripts/train_generator.py \
  --config configs/generator_gtr_t5_averitec_filtered_top1.yaml \
  --run-name generator_gtr_t5_averitec_filtered_cpu_small \
  --num-epochs "$GENERATOR_EPOCHS" \
  --max-train-examples "$GENERATOR_TRAIN_MAX" \
  --max-dev-examples "$GENERATOR_DEV_MAX" \
  --max-test-examples "$GENERATOR_TEST_MAX"

GEN_FILTERED_RUN_DIR="$(find outputs/generator_runs -maxdepth 1 -type d -name '*generator_gtr_t5_averitec_filtered_cpu_small' | sort | tail -n 1)"
echo "Filtered generator run: $GEN_FILTERED_RUN_DIR"

python3 scripts/generate_generator_candidates.py \
  --run-dir "$GEN_FILTERED_RUN_DIR" \
  --input-path "$GEN_BASE_DIR/test.jsonl" \
  --output-path outputs/averitec_candidates/test_filtered.jsonl \
  --summary-path outputs/averitec_candidates/test_filtered.summary.json \
  --num-candidates "$NUM_CANDIDATES" \
  --batch-size 4 \
  --max-samples "$GENERATOR_TEST_MAX" \
  --max-new-tokens 96 \
  --temperature 0.8 \
  --top-p 0.95 \
  --do-sample \
  --input-mode claim_evidence

python3 scripts/rerank_candidates.py \
  --candidate-path outputs/averitec_candidates/test_filtered.jsonl \
  --method verifier_rerank \
  --run-dir "$VERIFIER_RUN_DIR" \
  --batch-size "$RERANK_BATCH_SIZE" \
  --output-path outputs/averitec_rerank/test_filtered_verifier_rerank.jsonl

python3 scripts/eval_rerank.py \
  --result-paths \
    outputs/averitec_rerank/test_baseline_verifier_rerank.jsonl \
    outputs/averitec_rerank/test_filtered_verifier_rerank.jsonl \
  --output-dir outputs/averitec_eval/comparison

echo "Experiment complete."
