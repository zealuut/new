import argparse
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.verifier_dataset import build_instance_id
from src.data.verifier_dataset import pack_verifier_input
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_rationales_averitec_binary_generic_v1_api7b"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "verifier_dataset_averitec_binary_generic_v1_candidate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build verifier datasets for AVeriTeC positive + generic negative data."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def validate_sample(sample: dict) -> None:
    required = [
        "id",
        "claim",
        "label",
        "evidence_text",
        "positive_rationale",
        "negative_rationale",
        "negative_label",
    ]
    missing = [field for field in required if field not in sample]
    if missing:
        raise ValueError(f"Sample {sample.get('id', 'unknown')} missing fields: {missing}")


def expand_classification_records(sample: dict) -> list[dict]:
    gold_label = str(sample["label"]).strip().upper()
    negative_label = str(sample["negative_label"]).strip().upper()
    if gold_label not in {"SUPPORTS", "REFUTES"}:
        raise ValueError(f"Unsupported gold label: {sample['label']}")
    if negative_label not in {"SUPPORTS", "REFUTES"}:
        raise ValueError(f"Unsupported negative label: {sample['negative_label']}")

    records = []
    specs = [
        ("positive_rationale", 1, gold_label, str(sample["positive_rationale"]).strip()),
        ("negative_rationale", 0, negative_label, str(sample["negative_rationale"]).strip()),
    ]
    for rationale_field, target, record_label, rationale in specs:
        records.append(
            {
                "instance_id": build_instance_id(sample["id"], rationale_field),
                "sample_id": sample["id"],
                "claim": sample["claim"],
                "label": record_label,
                "gold_label": gold_label,
                "evidence_text": sample["evidence_text"],
                "rationale": rationale,
                "rationale_field": rationale_field,
                "target": target,
                "packed_input": pack_verifier_input(
                    claim=sample["claim"],
                    evidence_text=sample["evidence_text"],
                    label=record_label,
                    rationale=rationale,
                    input_mode="full",
                ),
            }
        )
    return records


def expand_pair_records(sample: dict) -> list[dict]:
    return [
        {
            "pair_id": f"{sample['id']}::negative_rationale",
            "sample_id": sample["id"],
            "gold_label": str(sample["label"]).strip().upper(),
            "negative_field": "negative_rationale",
            "negative_mode": sample.get("negative_mode"),
            "positive_instance_id": build_instance_id(sample["id"], "positive_rationale"),
            "negative_instance_id": build_instance_id(sample["id"], "negative_rationale"),
        }
    ]


def main() -> None:
    args = parse_args()
    classification_dir = args.output_dir / "classification"
    pair_dir = args.output_dir / "pairs"
    classification_dir.mkdir(parents=True, exist_ok=True)
    pair_dir.mkdir(parents=True, exist_ok=True)

    summary = {"input_dir": str(args.input_dir), "schema": "binary_generic", "splits": {}}

    for split_name in ["train", "dev", "test"]:
        input_path = args.input_dir / f"{split_name}.jsonl"
        source_records = list(read_jsonl(input_path))

        classification_records = []
        pair_records = []
        negative_mode_counts: Counter[str] = Counter()
        for sample in source_records:
            validate_sample(sample)
            classification_records.extend(expand_classification_records(sample))
            pair_records.extend(expand_pair_records(sample))
            negative_mode_counts[str(sample.get("negative_mode", "unknown"))] += 1

        write_jsonl(classification_dir / f"{split_name}.jsonl", classification_records)
        write_jsonl(pair_dir / f"{split_name}.jsonl", pair_records)

        summary["splits"][split_name] = {
            "source_samples": len(source_records),
            "classification_examples": len(classification_records),
            "pair_examples": len(pair_records),
            "classification_label_counts": dict(
                Counter(item["target"] for item in classification_records)
            ),
            "negative_mode_counts": dict(negative_mode_counts),
        }

    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved verifier dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
