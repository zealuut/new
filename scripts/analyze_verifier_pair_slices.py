import argparse
import sys
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.metrics import build_prediction_map
from src.train.metrics import compute_pairwise_accuracy
from src.utils.io import read_jsonl
from src.utils.io import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute verifier pairwise slices by pair metadata fields.")
    parser.add_argument("--predictions-path", type=Path, required=True)
    parser.add_argument("--pair-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--group-field", type=str, default="negative_mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = list(read_jsonl(args.predictions_path))
    pair_records = list(read_jsonl(args.pair_path))
    prediction_map = build_prediction_map(predictions)

    overall_metrics, _ = compute_pairwise_accuracy(pair_records, prediction_map)
    grouped_pairs: dict[str, list[dict]] = defaultdict(list)
    for pair in pair_records:
        group_value = pair.get(args.group_field)
        if group_value is None:
            continue
        grouped_pairs[str(group_value)].append(pair)

    group_metrics: dict[str, dict] = {}
    for group_name, group_pair_records in sorted(grouped_pairs.items()):
        metrics, _ = compute_pairwise_accuracy(group_pair_records, prediction_map)
        if metrics is not None:
            group_metrics[group_name] = metrics

    output = {
        "predictions_path": str(args.predictions_path),
        "pair_path": str(args.pair_path),
        "group_field": args.group_field,
        "overall_pairwise": overall_metrics,
        "group_pairwise": group_metrics,
        "num_predictions": len(predictions),
        "num_pairs": len(pair_records),
    }
    save_json(args.output_path, output)
    print(f"Saved pair slice analysis to {args.output_path}")


if __name__ == "__main__":
    main()
