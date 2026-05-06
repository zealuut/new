import argparse
import random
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

from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_INPUT_PATH = REPO_ROOT / "data" / "processed_rationales" / "test.jsonl"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "outputs" / "rerank" / "candidates" / "test_pseudo_candidates.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a minimal candidate file from processed rationale samples.")
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--shuffle-candidate-order", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def opposite_label(label: str) -> str:
    normalized = label.strip().upper()
    if normalized == "SUPPORTS":
        return "REFUTES"
    if normalized == "REFUTES":
        return "SUPPORTS"
    raise ValueError(f"Unsupported label for pseudo-candidate construction: {label}")


def build_candidate_record(sample: dict, shuffle_candidate_order: bool = False, rng: random.Random | None = None) -> dict:
    gold_label = str(sample["label"]).strip().upper()
    candidates = [
        {
            "predicted_verdict": gold_label,
            "rationale": sample["positive_rationale"],
            "candidate_type": "gold_like_positive",
        },
        {
            "predicted_verdict": opposite_label(gold_label),
            "rationale": sample["negative_contradiction"],
            "candidate_type": "contradiction_negative",
        },
        {
            "predicted_verdict": gold_label,
            "rationale": sample["negative_unsupported"],
            "candidate_type": "unsupported_negative",
        },
    ]
    if shuffle_candidate_order:
        if rng is None:
            raise ValueError("An RNG must be provided when shuffle_candidate_order=True.")
        rng.shuffle(candidates)

    return {
        "id": sample["id"],
        "claim": sample["claim"],
        "evidence_text": sample["evidence_text"],
        "gold_label": gold_label,
        "candidates": candidates,
    }


def main() -> None:
    args = parse_args()
    records = []
    total_candidates = 0
    rng = random.Random(args.seed)

    for sample in read_jsonl(args.input_path):
        records.append(
            build_candidate_record(
                sample,
                shuffle_candidate_order=args.shuffle_candidate_order,
                rng=rng,
            )
        )
        total_candidates += 3
        if args.max_samples is not None and len(records) >= args.max_samples:
            break

    write_jsonl(args.output_path, records)
    summary_path = args.summary_path or args.output_path.with_suffix(".summary.json")
    save_json(
        summary_path,
        {
            "input_path": str(args.input_path),
            "output_path": str(args.output_path),
            "num_samples": len(records),
            "num_candidates": total_candidates,
            "candidates_per_sample": 3,
            "shuffle_candidate_order": args.shuffle_candidate_order,
            "seed": args.seed,
        },
    )
    print(f"Saved {len(records)} pseudo-candidate samples to {args.output_path}")


if __name__ == "__main__":
    main()
