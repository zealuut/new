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


TARGET_MAP = {
    "SUPPORTS": 1,
    "REFUTES": 0,
}

VARIANTS = {
    "claim_only": {"input_mode": "claim_only", "rationale_field": None},
    "claim_positive": {"input_mode": "claim_rationale", "rationale_field": "positive_rationale"},
    "claim_unsupported": {"input_mode": "claim_rationale", "rationale_field": "negative_unsupported"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build claim-label classification datasets for task-pruned screening experiments."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-name", type=str, required=True)
    return parser.parse_args()


def build_record(sample: dict, variant_name: str, rationale_field: str | None) -> dict:
    label = str(sample["label"]).strip().upper()
    if label not in TARGET_MAP:
        raise ValueError(f"Unsupported label in claim-label dataset: {label}")

    rationale = ""
    if rationale_field is not None:
        rationale = str(sample[rationale_field]).strip()

    return {
        "instance_id": sample["id"],
        "sample_id": sample["id"],
        "claim": sample["claim"],
        "label": label,
        "gold_label": label,
        "evidence_text": "",
        "rationale": rationale,
        "rationale_field": rationale_field or variant_name,
        "target": TARGET_MAP[label],
    }


def dedupe_by_id(samples: list[dict]) -> tuple[list[dict], int]:
    unique_samples = []
    seen_ids = set()
    duplicates_removed = 0

    for sample in samples:
        sample_id = sample["id"]
        if sample_id in seen_ids:
            duplicates_removed += 1
            continue
        seen_ids.add(sample_id)
        unique_samples.append(sample)

    return unique_samples, duplicates_removed


def main() -> None:
    args = parse_args()
    summary = {"dataset_name": args.dataset_name, "variants": {}}

    for variant_name, spec in VARIANTS.items():
        classification_dir = args.output_root / args.dataset_name / variant_name / "classification"
        pair_dir = args.output_root / args.dataset_name / variant_name / "pairs"
        classification_dir.mkdir(parents=True, exist_ok=True)
        pair_dir.mkdir(parents=True, exist_ok=True)

        variant_summary = {"input_mode": spec["input_mode"], "splits": {}}

        for split_name in ["train", "dev", "test"]:
            samples, duplicates_removed = dedupe_by_id(
                list(read_jsonl(args.input_dir / f"{split_name}.jsonl"))
            )
            records = [
                build_record(sample, variant_name, spec["rationale_field"])
                for sample in samples
            ]
            write_jsonl(classification_dir / f"{split_name}.jsonl", records)
            write_jsonl(pair_dir / f"{split_name}.jsonl", [])
            variant_summary["splits"][split_name] = {
                "num_records": len(records),
                "duplicates_removed": duplicates_removed,
                "label_counts": dict(Counter(record["target"] for record in records)),
            }

        summary["variants"][variant_name] = variant_summary

    save_json(args.output_root / args.dataset_name / "summary.json", summary)
    print(f"Saved claim-label datasets for {args.dataset_name} to {args.output_root / args.dataset_name}")


if __name__ == "__main__":
    main()
