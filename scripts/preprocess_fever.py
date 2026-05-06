import argparse
import random
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.fever_loader import load_fever_candidates
from src.data.fever_loader import sample_balanced
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "fever"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_base"
DEFAULT_ALLOWED_LABELS = ["SUPPORTS", "REFUTES"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess FEVER-style raw JSONL into normalized JSONL splits."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--mode",
        choices=["sample", "full"],
        default="sample",
        help="Use 'sample' for a balanced prototype subset or 'full' for all usable examples.",
    )
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--dev-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument(
        "--max-per-split",
        type=int,
        default=None,
        help="Optional cap after preprocessing. Useful for smoke tests.",
    )
    parser.add_argument(
        "--allowed-labels",
        nargs="+",
        default=DEFAULT_ALLOWED_LABELS,
        help="Labels to keep. Defaults to SUPPORTS and REFUTES only.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    allowed_labels = {label.strip().upper() for label in args.allowed_labels}

    split_map = {
        "train": ("train.jsonl", args.train_size),
        "dev": ("valid.jsonl", args.dev_size),
        "test": ("test.jsonl", args.test_size),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "seed": args.seed,
        "mode": args.mode,
        "allowed_labels": sorted(allowed_labels),
        "max_per_split": args.max_per_split,
        "splits": {},
    }

    for split_name, (input_file, split_size) in split_map.items():
        raw_records = load_fever_candidates(
            args.input_dir / input_file,
            allowed_labels=allowed_labels,
        )

        if args.mode == "sample":
            processed_records = sample_balanced(
                records=raw_records,
                total_size=split_size,
                seed=args.seed,
            )
        else:
            processed_records = list(raw_records)

        if args.max_per_split is not None:
            processed_records = processed_records[: args.max_per_split]

        write_jsonl(args.output_dir / f"{split_name}.jsonl", processed_records)
        summary["splits"][split_name] = {
            "input_file": input_file,
            "num_records": len(processed_records),
            "label_counts": dict(Counter(item["label"] for item in processed_records)),
            "mode_details": {
                "sample_size": split_size if args.mode == "sample" else None,
                "source_candidates": len(raw_records),
            },
        }

    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved processed FEVER base splits to {args.output_dir}")


if __name__ == "__main__":
    main()
