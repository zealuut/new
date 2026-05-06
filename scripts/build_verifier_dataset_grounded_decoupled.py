import argparse
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.verifier_dataset import build_instance_id
from src.data.verifier_dataset import opposite_label
from src.data.verifier_dataset import pack_verifier_input
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_rationales_averitec_decoupled_v1_api7b"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "verifier_dataset_averitec_decoupled_v1_grounded_candidate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a groundedness-aware verifier dataset from decoupled AVeriTeC rationales."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--label-mode", choices=["candidate", "gold"], default="candidate")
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


def build_specs(sample: dict, label_mode: str) -> list[dict]:
    gold_label = str(sample["label"]).strip().upper()
    contradiction_label = gold_label if label_mode == "gold" else opposite_label(gold_label)
    return [
        {
            "rationale_field": "positive_rationale",
            "rationale": str(sample["positive_rationale"]).strip(),
            "label": gold_label,
            "target": 1,
            "verdict_correct": 1,
            "grounded": 1,
            "negative_mode": None,
        },
        {
            "rationale_field": "negative_contradiction",
            "rationale": str(sample["negative_contradiction"]).strip(),
            "label": contradiction_label,
            "target": 0,
            "verdict_correct": 0,
            "grounded": 0,
            "negative_mode": "verdict_wrong",
        },
        {
            "rationale_field": "negative_unsupported",
            "rationale": str(sample["negative_unsupported"]).strip(),
            "label": gold_label,
            "target": 0,
            "verdict_correct": 1,
            "grounded": 0,
            "negative_mode": "ungrounded",
        },
    ]


def expand_classification_records(sample: dict, label_mode: str) -> list[dict]:
    gold_label = str(sample["label"]).strip().upper()
    records = []
    for spec in build_specs(sample, label_mode):
        instance_id = build_instance_id(sample["id"], spec["rationale_field"])
        records.append(
            {
                "instance_id": instance_id,
                "sample_id": sample["id"],
                "claim": sample["claim"],
                "label": spec["label"],
                "gold_label": gold_label,
                "evidence_text": sample["evidence_text"],
                "rationale": spec["rationale"],
                "rationale_field": spec["rationale_field"],
                "target": spec["target"],
                "quality_target": spec["target"],
                "verdict_correct": spec["verdict_correct"],
                "grounded": spec["grounded"],
                "negative_mode": spec["negative_mode"],
                "packed_input": pack_verifier_input(
                    claim=sample["claim"],
                    evidence_text=sample["evidence_text"],
                    label=spec["label"],
                    rationale=spec["rationale"],
                    input_mode="full",
                ),
            }
        )
    return records


def expand_pair_records(sample: dict) -> list[dict]:
    gold_label = str(sample["label"]).strip().upper()
    return [
        {
            "pair_id": f"{sample['id']}::negative_contradiction",
            "sample_id": sample["id"],
            "gold_label": gold_label,
            "negative_field": "negative_contradiction",
            "negative_mode": "verdict_wrong",
            "positive_instance_id": build_instance_id(sample["id"], "positive_rationale"),
            "negative_instance_id": build_instance_id(sample["id"], "negative_contradiction"),
        },
        {
            "pair_id": f"{sample['id']}::negative_unsupported",
            "sample_id": sample["id"],
            "gold_label": gold_label,
            "negative_field": "negative_unsupported",
            "negative_mode": "ungrounded",
            "positive_instance_id": build_instance_id(sample["id"], "positive_rationale"),
            "negative_instance_id": build_instance_id(sample["id"], "negative_unsupported"),
        },
    ]


def main() -> None:
    args = parse_args()
    classification_dir = args.output_dir / "classification"
    pair_dir = args.output_dir / "pairs"
    classification_dir.mkdir(parents=True, exist_ok=True)
    pair_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "input_dir": str(args.input_dir),
        "schema": "grounded_decoupled",
        "label_mode": args.label_mode,
        "splits": {},
    }

    for split_name in ["train", "dev", "test"]:
        input_path = args.input_dir / f"{split_name}.jsonl"
        source_records = list(read_jsonl(input_path))

        classification_records = []
        pair_records = []
        negative_mode_counts: Counter[str] = Counter()
        grounded_counts: Counter[int] = Counter()
        verdict_correct_counts: Counter[int] = Counter()
        for sample in source_records:
            validate_sample(sample)
            new_records = expand_classification_records(sample, label_mode=args.label_mode)
            classification_records.extend(new_records)
            pair_records.extend(expand_pair_records(sample))
            for record in new_records:
                grounded_counts[int(record["grounded"])] += 1
                verdict_correct_counts[int(record["verdict_correct"])] += 1
                if record["negative_mode"] is not None:
                    negative_mode_counts[str(record["negative_mode"])] += 1

        write_jsonl(classification_dir / f"{split_name}.jsonl", classification_records)
        write_jsonl(pair_dir / f"{split_name}.jsonl", pair_records)

        summary["splits"][split_name] = {
            "source_samples": len(source_records),
            "classification_examples": len(classification_records),
            "pair_examples": len(pair_records),
            "classification_label_counts": dict(
                Counter(item["target"] for item in classification_records)
            ),
            "grounded_counts": dict(grounded_counts),
            "verdict_correct_counts": dict(verdict_correct_counts),
            "negative_mode_counts": dict(negative_mode_counts),
        }

    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved grounded decoupled verifier dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
