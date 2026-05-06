import argparse
import site
import sys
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

from src.generation.formatting import build_generator_target
from src.inference.verifier_scorer import VerifierScorer
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_BASELINE_DATA_DIR = REPO_ROOT / "data" / "generator_sft" / "base"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "generator_dpo" / "top_bottom"
DEFAULT_SCORER_RUN_DIR = REPO_ROOT / "outputs" / "verifier_runs" / "20260322_192522_roberta_full_candidate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build chosen/rejected DPO pairs from generator candidates using the verifier scorer."
    )
    parser.add_argument("--train-candidate-path", type=Path, required=True)
    parser.add_argument("--dev-candidate-path", type=Path, required=True)
    parser.add_argument("--template-data-dir", type=Path, default=DEFAULT_BASELINE_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--scorer-run-dir", type=Path, default=DEFAULT_SCORER_RUN_DIR)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--config-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--min-score-margin", type=float, default=0.05)
    parser.add_argument("--require-chosen-correct", action="store_true")
    return parser.parse_args()


def score_candidates(samples: list[dict], scorer: VerifierScorer, batch_size: int) -> list[list[dict]]:
    flat_records = []
    for sample_index, sample in enumerate(samples):
        for candidate_index, candidate in enumerate(sample["candidates"]):
            flat_records.append(
                {
                    "sample_index": sample_index,
                    "candidate_index": candidate_index,
                    "claim": sample["claim"],
                    "evidence_text": sample["evidence_text"],
                    "label": candidate.get("predicted_verdict"),
                    "rationale": candidate.get("rationale", ""),
                }
            )

    flat_scores = scorer.score_batch(flat_records, batch_size=batch_size)
    grouped_scores = [[] for _ in samples]
    for record, score_output in zip(flat_records, flat_scores):
        grouped_scores[record["sample_index"]].append(score_output)
    return grouped_scores


def build_pair_record(
    sample: dict,
    prompt: str,
    chosen_candidate: dict,
    rejected_candidate: dict,
    chosen_score: dict,
    rejected_score: dict,
) -> dict:
    return {
        "id": sample["id"],
        "sample_id": sample["id"],
        "claim": sample["claim"],
        "evidence_text": sample["evidence_text"],
        "gold_label": sample["gold_label"],
        "prompt": prompt,
        "chosen_text": build_generator_target(
            predicted_verdict=chosen_candidate["predicted_verdict"],
            rationale=chosen_candidate["rationale"],
        ),
        "rejected_text": build_generator_target(
            predicted_verdict=rejected_candidate["predicted_verdict"],
            rationale=rejected_candidate["rationale"],
        ),
        "chosen_verdict": chosen_candidate["predicted_verdict"],
        "chosen_rationale": chosen_candidate["rationale"],
        "rejected_verdict": rejected_candidate["predicted_verdict"],
        "rejected_rationale": rejected_candidate["rationale"],
        "chosen_candidate_type": chosen_candidate.get("candidate_type"),
        "rejected_candidate_type": rejected_candidate.get("candidate_type"),
        "chosen_score": float(chosen_score["score"]),
        "chosen_logit": float(chosen_score["logit"]),
        "rejected_score": float(rejected_score["score"]),
        "rejected_logit": float(rejected_score["logit"]),
        "score_margin": float(chosen_score["score"] - rejected_score["score"]),
    }


def build_split_pairs(
    candidate_path: Path,
    template_map: dict[str, dict],
    scorer: VerifierScorer,
    batch_size: int,
    min_score_margin: float,
    require_chosen_correct: bool,
) -> tuple[list[dict], dict]:
    samples = list(read_jsonl(candidate_path))
    grouped_scores = score_candidates(samples, scorer=scorer, batch_size=batch_size)

    pair_records = []
    num_skipped_margin = 0
    num_skipped_invalid = 0
    num_skipped_wrong_chosen = 0

    for sample, sample_scores in zip(samples, grouped_scores):
        ranked = list(zip(sample["candidates"], sample_scores))
        ranked = [
            item
            for item in ranked
            if item[0].get("predicted_verdict") in {"SUPPORTS", "REFUTES"}
            and str(item[0].get("rationale", "")).strip()
        ]
        if len(ranked) < 2:
            num_skipped_invalid += 1
            continue

        ranked.sort(key=lambda item: item[1]["score"], reverse=True)
        chosen_candidate, chosen_score = ranked[0]
        rejected_candidate, rejected_score = ranked[-1]
        score_margin = float(chosen_score["score"] - rejected_score["score"])

        if score_margin < min_score_margin:
            num_skipped_margin += 1
            continue
        if require_chosen_correct and chosen_candidate["predicted_verdict"] != sample["gold_label"]:
            num_skipped_wrong_chosen += 1
            continue

        prompt = template_map[sample["id"]]["prompt"]
        pair_records.append(
            build_pair_record(
                sample=sample,
                prompt=prompt,
                chosen_candidate=chosen_candidate,
                rejected_candidate=rejected_candidate,
                chosen_score=chosen_score,
                rejected_score=rejected_score,
            )
        )

    summary = {
        "candidate_path": str(candidate_path),
        "num_source_samples": len(samples),
        "num_output_pairs": len(pair_records),
        "num_skipped_margin": num_skipped_margin,
        "num_skipped_invalid": num_skipped_invalid,
        "num_skipped_wrong_chosen": num_skipped_wrong_chosen,
        "min_score_margin": min_score_margin,
        "require_chosen_correct": require_chosen_correct,
    }
    return pair_records, summary


def main() -> None:
    args = parse_args()
    scorer = VerifierScorer.from_run_dir(
        run_dir=args.scorer_run_dir,
        checkpoint_path=args.checkpoint_path,
        config_path=args.config_path,
        device=args.device,
        eval_batch_size=args.batch_size,
    )

    template_train_map = {
        record["sample_id"] if "sample_id" in record else record["id"]: record
        for record in read_jsonl(args.template_data_dir / "train.jsonl")
    }
    template_dev_map = {
        record["sample_id"] if "sample_id" in record else record["id"]: record
        for record in read_jsonl(args.template_data_dir / "dev.jsonl")
    }

    train_pairs, train_summary = build_split_pairs(
        candidate_path=args.train_candidate_path,
        template_map=template_train_map,
        scorer=scorer,
        batch_size=args.batch_size,
        min_score_margin=args.min_score_margin,
        require_chosen_correct=args.require_chosen_correct,
    )
    dev_pairs, dev_summary = build_split_pairs(
        candidate_path=args.dev_candidate_path,
        template_map=template_dev_map,
        scorer=scorer,
        batch_size=args.batch_size,
        min_score_margin=args.min_score_margin,
        require_chosen_correct=args.require_chosen_correct,
    )

    write_jsonl(args.output_dir / "train.jsonl", train_pairs)
    write_jsonl(args.output_dir / "dev.jsonl", dev_pairs)

    summary = {
        "output_dir": str(args.output_dir),
        "scorer_run_dir": str(args.scorer_run_dir),
        "train_summary": train_summary,
        "dev_summary": dev_summary,
    }
    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved DPO pairs to {args.output_dir}")


if __name__ == "__main__":
    main()
