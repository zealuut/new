import argparse
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.verifier_dataset import expand_classification_records
from src.data.verifier_dataset import expand_pair_records
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_rationales"
LEGACY_INPUT_DIR = REPO_ROOT / "data" / "fever_small_balanced" / "rationale_generation"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "verifier_dataset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expand rationale JSONL into verifier classification and pairwise files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR if DEFAULT_INPUT_DIR.exists() else LEGACY_INPUT_DIR,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--label-mode", choices=["gold", "candidate"], default="gold")
    return parser.parse_args()


def validate_sample(sample: dict) -> None:
    required = [
        "id",
        "claim",
        "label",
        "evidence_text",
        "positive_rationale",
        "negative_contradiction",
        "negative_unsupported",
    ]
    missing = [field for field in required if field not in sample]
    if missing:
        raise ValueError(f"Sample {sample.get('id', 'unknown')} missing fields: {missing}")


def main() -> None:
    args = parse_args()
    classification_dir = args.output_dir / "classification"
    pair_dir = args.output_dir / "pairs"
    classification_dir.mkdir(parents=True, exist_ok=True)
    pair_dir.mkdir(parents=True, exist_ok=True)

    summary = {"input_dir": str(args.input_dir), "label_mode": args.label_mode, "splits": {}}

    for split_name in ["train", "dev", "test"]:
        input_path = args.input_dir / f"{split_name}.jsonl"
        source_records = list(read_jsonl(input_path))

        classification_records = []
        pair_records = []
        for sample in source_records:
            validate_sample(sample)
            classification_records.extend(
                expand_classification_records(sample, label_mode=args.label_mode)
            )
            pair_records.extend(
                expand_pair_records(sample, label_mode=args.label_mode)
            )

        write_jsonl(classification_dir / f"{split_name}.jsonl", classification_records)
        write_jsonl(pair_dir / f"{split_name}.jsonl", pair_records)

        summary["splits"][split_name] = {
            "source_samples": len(source_records),
            "classification_examples": len(classification_records),
            "pair_examples": len(pair_records),
            "classification_label_counts": dict(
                Counter(item["target"] for item in classification_records)
            ),
        }

    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved verifier dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
