import argparse
import random
import re
import site
import sys
from collections import Counter
from pathlib import Path

vendor_dir = Path(__file__).resolve().parents[1] / ".vendor"
if vendor_dir.is_dir() and str(vendor_dir) not in sys.path:
    sys.path.insert(0, str(vendor_dir))

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.verifier_scorer import VerifierScorer
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_CANDIDATE_PATH = REPO_ROOT / "outputs" / "rerank" / "candidates" / "test_pseudo_candidates.jsonl"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "outputs" / "rerank" / "results" / "verifier_rerank_test.jsonl"
DEFAULT_VERIFIER_RUN_DIR = REPO_ROOT / "outputs" / "verifier_runs" / "20260322_130856_roberta_full_input_control"
TOKEN_PATTERN = re.compile(r"\b\w+\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select the best candidate verdict+rationale for each sample.")
    parser.add_argument("--candidate-path", type=Path, default=DEFAULT_CANDIDATE_PATH)
    parser.add_argument(
        "--method",
        choices=["first_candidate", "random_candidate", "rule_based", "verifier_rerank"],
        default="verifier_rerank",
    )
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_VERIFIER_RUN_DIR)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--config-path", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--method-name", type=str, default=None)
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def length_fit_score(length: int, target_length: int = 32) -> float:
    if length <= 0:
        return 0.0
    return max(0.0, 1.0 - abs(length - target_length) / target_length)


def rule_based_score(claim: str, evidence_text: str, rationale: str) -> float:
    rationale_tokens = tokenize(rationale)
    if not rationale_tokens:
        return 0.0

    evidence_tokens = set(tokenize(evidence_text))
    claim_tokens = set(tokenize(claim))
    overlap_with_evidence = sum(1 for token in rationale_tokens if token in evidence_tokens) / len(rationale_tokens)
    overlap_with_claim = sum(1 for token in rationale_tokens if token in claim_tokens) / len(rationale_tokens)
    unique_ratio = len(set(rationale_tokens)) / len(rationale_tokens)
    length_bonus = length_fit_score(len(rationale_tokens))
    return (
        0.6 * overlap_with_evidence
        + 0.15 * overlap_with_claim
        + 0.15 * length_bonus
        + 0.1 * unique_ratio
    )


def select_index(scores: list[float]) -> int:
    if not scores:
        raise ValueError("Cannot select from an empty score list.")
    return max(range(len(scores)), key=lambda index: (scores[index], -index))


def score_candidates_with_verifier(records: list[dict], args: argparse.Namespace) -> list[list[dict]]:
    scorer = VerifierScorer.from_run_dir(
        run_dir=args.run_dir,
        checkpoint_path=args.checkpoint_path,
        config_path=args.config_path,
        device=args.device,
        eval_batch_size=args.batch_size,
    )

    flat_records = []
    for sample_index, sample in enumerate(records):
        for candidate_index, candidate in enumerate(sample["candidates"]):
            flat_records.append(
                {
                    "sample_index": sample_index,
                    "candidate_index": candidate_index,
                    "claim": sample["claim"],
                    "evidence_text": sample["evidence_text"],
                    "label": candidate["predicted_verdict"],
                    "rationale": candidate["rationale"],
                }
            )

    flat_scores = scorer.score_batch(flat_records, batch_size=args.batch_size)
    grouped_scores = [[] for _ in records]
    for record, score_output in zip(flat_records, flat_scores):
        grouped_scores[record["sample_index"]].append(score_output)
    return grouped_scores


def build_results(records: list[dict], args: argparse.Namespace) -> list[dict]:
    rng = random.Random(args.seed)
    results = []
    method_name = args.method_name or args.method

    verifier_scores = None
    if args.method == "verifier_rerank":
        verifier_scores = score_candidates_with_verifier(records, args)

    for sample_index, sample in enumerate(records):
        candidates = sample["candidates"]
        if not candidates:
            raise ValueError(f"Sample {sample['id']} has no candidates.")

        if args.method == "first_candidate":
            score_outputs = [
                {"score": float(-candidate_index), "logit": None}
                for candidate_index in range(len(candidates))
            ]
        elif args.method == "random_candidate":
            score_outputs = [
                {"score": rng.random(), "logit": None}
                for _ in candidates
            ]
        elif args.method == "rule_based":
            score_outputs = [
                {
                    "score": rule_based_score(
                        claim=sample["claim"],
                        evidence_text=sample["evidence_text"],
                        rationale=candidate["rationale"],
                    ),
                    "logit": None,
                }
                for candidate in candidates
            ]
        else:
            score_outputs = verifier_scores[sample_index]

        scores = [float(item["score"]) for item in score_outputs]
        selected_index = select_index(scores)
        selected_candidate = candidates[selected_index]
        results.append(
            {
                "id": sample["id"],
                "claim": sample["claim"],
                "evidence_text": sample["evidence_text"],
                "gold_label": sample["gold_label"],
                "method": method_name,
                "selected_index": selected_index,
                "selected_verdict": selected_candidate["predicted_verdict"],
                "selected_rationale": selected_candidate["rationale"],
                "selected_candidate_type": selected_candidate["candidate_type"],
                "selected_score": scores[selected_index],
                "all_scores": scores,
                "all_logits": [item["logit"] for item in score_outputs],
                "all_candidate_types": [candidate["candidate_type"] for candidate in candidates],
                "all_predicted_verdicts": [candidate["predicted_verdict"] for candidate in candidates],
            }
        )

    return results


def build_summary(results: list[dict], args: argparse.Namespace) -> dict:
    selection_counts = Counter(record["selected_candidate_type"] for record in results)
    return {
        "method": args.method_name or args.method,
        "candidate_path": str(args.candidate_path),
        "output_path": str(args.output_path),
        "num_samples": len(results),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "verifier_run_dir": str(args.run_dir) if args.method == "verifier_rerank" else None,
        "selected_candidate_type_counts": dict(selection_counts),
    }


def main() -> None:
    args = parse_args()
    records = list(read_jsonl(args.candidate_path))
    results = build_results(records, args)

    write_jsonl(args.output_path, results)
    summary_path = args.summary_path or args.output_path.with_suffix(".summary.json")
    save_json(summary_path, build_summary(results, args))
    print(f"Saved {args.method} results for {len(results)} samples to {args.output_path}")


if __name__ == "__main__":
    main()
