import argparse
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.verifier_dataset import pack_verifier_input
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "averitec_firstpass_multi_v3_api7b_full_binary_official"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "verifier_dataset_averitec_firstpass_multi_v3_old_candidate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the old-style verifier dataset from accepted AVeriTeC multi_v3 candidates."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def build_instance_id(sample_id: str, candidate_index: int) -> str:
    return f"{sample_id}::candidate_{candidate_index}"


def validate_candidate(sample: dict, candidate: dict) -> None:
    required = [
        "candidate_index",
        "predicted_label",
        "is_correct",
        "rationale",
    ]
    missing = [field for field in required if field not in candidate]
    if missing:
        raise ValueError(
            f"Sample {sample.get('id', 'unknown')} candidate missing fields: {missing}"
        )


def expand_classification_records(sample: dict) -> list[dict]:
    gold_label = str(sample["label"]).strip().upper()
    records = []
    for candidate in sample.get("candidates", []):
        validate_candidate(sample, candidate)
        instance_id = build_instance_id(sample["id"], int(candidate["candidate_index"]))
        rationale = str(candidate["rationale"]).strip()
        predicted_label = str(candidate["predicted_label"]).strip().upper()
        target = 1 if bool(candidate["is_correct"]) else 0
        records.append(
            {
                "instance_id": instance_id,
                "sample_id": sample["id"],
                "claim": sample["claim"],
                "label": predicted_label,
                "gold_label": gold_label,
                "evidence_text": sample["evidence_text"],
                "rationale": rationale,
                "rationale_field": f"candidate_{candidate['candidate_index']}",
                "target": target,
                "candidate_index": int(candidate["candidate_index"]),
                "attempt_index": candidate.get("attempt_index"),
                "view_name": candidate.get("view_name"),
                "prompt_category": candidate.get("prompt_category"),
                "is_correct": bool(candidate["is_correct"]),
                "negative_mode": None if target == 1 else "verdict_wrong",
                "packed_input": pack_verifier_input(
                    claim=sample["claim"],
                    evidence_text=sample["evidence_text"],
                    label=predicted_label,
                    rationale=rationale,
                    input_mode="full",
                ),
            }
        )
    return records


def expand_pair_records(sample: dict) -> list[dict]:
    gold_label = str(sample["label"]).strip().upper()
    correct_candidates = [
        candidate for candidate in sample.get("candidates", []) if bool(candidate.get("is_correct"))
    ]
    wrong_candidates = [
        candidate for candidate in sample.get("candidates", []) if not bool(candidate.get("is_correct"))
    ]

    pairs = []
    for positive in correct_candidates:
        for negative in wrong_candidates:
            pairs.append(
                {
                    "pair_id": (
                        f"{sample['id']}::candidate_{positive['candidate_index']}"
                        f"__candidate_{negative['candidate_index']}"
                    ),
                    "sample_id": sample["id"],
                    "gold_label": gold_label,
                    "negative_field": f"candidate_{negative['candidate_index']}",
                    "negative_mode": "verdict_wrong",
                    "positive_instance_id": build_instance_id(
                        sample["id"], int(positive["candidate_index"])
                    ),
                    "negative_instance_id": build_instance_id(
                        sample["id"], int(negative["candidate_index"])
                    ),
                }
            )
    return pairs


def main() -> None:
    args = parse_args()
    classification_dir = args.output_dir / "classification"
    pair_dir = args.output_dir / "pairs"
    classification_dir.mkdir(parents=True, exist_ok=True)
    pair_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "input_dir": str(args.input_dir),
        "schema": "multi_v3_old",
        "splits": {},
    }

    for split_name in ["train", "dev", "test"]:
        input_path = args.input_dir / f"{split_name}.jsonl"
        source_records = list(read_jsonl(input_path))

        classification_records = []
        pair_records = []
        label_counts: Counter[str] = Counter()
        target_counts: Counter[int] = Counter()
        disagreement_samples = 0
        for sample in source_records:
            records = expand_classification_records(sample)
            classification_records.extend(records)
            pair_records.extend(expand_pair_records(sample))
            label_counts.update(str(record["label"]) for record in records)
            target_counts.update(int(record["target"]) for record in records)
            num_pos = sum(1 for record in records if int(record["target"]) == 1)
            num_neg = sum(1 for record in records if int(record["target"]) == 0)
            if num_pos > 0 and num_neg > 0:
                disagreement_samples += 1

        write_jsonl(classification_dir / f"{split_name}.jsonl", classification_records)
        write_jsonl(pair_dir / f"{split_name}.jsonl", pair_records)

        summary["splits"][split_name] = {
            "source_samples": len(source_records),
            "classification_examples": len(classification_records),
            "pair_examples": len(pair_records),
            "classification_label_counts": dict(target_counts),
            "predicted_label_counts": dict(label_counts),
            "disagreement_samples": disagreement_samples,
        }

    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved multi_v3 old-style verifier dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
