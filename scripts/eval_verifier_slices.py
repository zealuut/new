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

from src.train.metrics import build_prediction_map
from src.train.metrics import compute_pairwise_accuracy
from src.utils.io import read_jsonl
from src.utils.io import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate verifier pairwise slices by negative type.")
    parser.add_argument("--predictions-path", type=Path, required=True)
    parser.add_argument("--pair-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser.parse_args()


def compute_slice_metrics(pair_records: list[dict], prediction_map: dict) -> dict | None:
    metrics, _ = compute_pairwise_accuracy(pair_records, prediction_map)
    return metrics


def main() -> None:
    args = parse_args()
    predictions = list(read_jsonl(args.predictions_path))
    pair_records = list(read_jsonl(args.pair_path))
    prediction_map = build_prediction_map(predictions)

    contradiction_pairs = [
        record for record in pair_records if record["negative_field"] == "negative_contradiction"
    ]
    unsupported_pairs = [
        record for record in pair_records if record["negative_field"] == "negative_unsupported"
    ]

    summary = {
        "predictions_path": str(args.predictions_path),
        "pair_path": str(args.pair_path),
        "overall_pairwise": compute_slice_metrics(pair_records, prediction_map),
        "contradiction_pairwise": compute_slice_metrics(contradiction_pairs, prediction_map),
        "unsupported_pairwise": compute_slice_metrics(unsupported_pairs, prediction_map),
        "num_predictions": len(predictions),
        "num_pairs": len(pair_records),
    }
    save_json(args.output_path, summary)
    print(f"Saved slice evaluation to {args.output_path}")


if __name__ == "__main__":
    main()
