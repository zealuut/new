import argparse
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_rationales"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data" / "claim_verification"

VARIANTS = {
    "claim_evidence": None,
    "claim_evidence_positive_rationale": "positive_rationale",
    "claim_evidence_unsupported_rationale": "negative_unsupported",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build lightweight claim verification datasets with optional rationale inputs."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def label_to_target(label: str) -> int:
    normalized = label.strip().upper()
    if normalized == "SUPPORTS":
        return 1
    if normalized == "REFUTES":
        return 0
    raise ValueError(f"Unsupported label: {label}")


def build_record(sample: dict, rationale_field: str | None) -> dict:
    gold_label = str(sample["label"]).strip().upper()
    rationale = ""
    if rationale_field is not None:
        rationale = str(sample[rationale_field]).strip()

    return {
        "instance_id": sample["id"],
        "sample_id": sample["id"],
        "claim": sample["claim"],
        "label": gold_label,
        "gold_label": gold_label,
        "evidence_text": sample["evidence_text"],
        "rationale": rationale,
        "rationale_field": rationale_field or "none",
        "target": label_to_target(gold_label),
    }


def main() -> None:
    args = parse_args()
    summary: dict[str, dict] = {
        "input_dir": str(args.input_dir),
        "output_root": str(args.output_root),
        "variants": {},
    }

    empty_pair_dir = args.output_root / "empty_pairs"
    empty_pair_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ["train", "dev", "test"]:
        write_jsonl(empty_pair_dir / f"{split_name}.jsonl", [])

    for variant_name, rationale_field in VARIANTS.items():
        variant_dir = args.output_root / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)
        variant_summary = {"rationale_field": rationale_field, "splits": {}}

        for split_name in ["train", "dev", "test"]:
            source_records = list(read_jsonl(args.input_dir / f"{split_name}.jsonl"))
            records = [build_record(sample, rationale_field) for sample in source_records]
            write_jsonl(variant_dir / f"{split_name}.jsonl", records)
            variant_summary["splits"][split_name] = {
                "num_examples": len(records),
                "label_counts": dict(Counter(item["label"] for item in records)),
            }

        summary["variants"][variant_name] = variant_summary

    save_json(args.output_root / "summary.json", summary)
    print(f"Saved claim verification datasets to {args.output_root}")


if __name__ == "__main__":
    main()
