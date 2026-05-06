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


DEFAULT_BASE_INPUT_DIR = (
    REPO_ROOT / "data" / "processed_rationales_averitec_decoupled_v1_api7b_full_binary_official"
)
DEFAULT_CONTRADICTION_INPUT_DIR = (
    REPO_ROOT
    / "data"
    / "processed_rationales_averitec_decoupled_verdictwrong_v1_api7b_full_binary_official"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "data"
    / "processed_rationales_averitec_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a hybrid AVeriTeC rationale dataset using the base decoupled positives/"
            "unsupported negatives and verdictwrong-focus contradiction negatives."
        )
    )
    parser.add_argument("--base-input-dir", type=Path, default=DEFAULT_BASE_INPUT_DIR)
    parser.add_argument(
        "--contradiction-input-dir",
        type=Path,
        default=DEFAULT_CONTRADICTION_INPUT_DIR,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def validate_sample(sample: dict, source_name: str) -> None:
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
        raise ValueError(
            f"{source_name} sample {sample.get('id', 'unknown')} missing fields: {missing}"
        )


def build_hybrid_sample(base_sample: dict, contradiction_sample: dict | None) -> tuple[dict, str]:
    merged = dict(base_sample)
    merged["generation_strategy"] = "hybrid_decoupled_verdictwrong_focus"
    merged["positive_rationale_source"] = "base_decoupled"
    merged["negative_unsupported_source"] = "base_decoupled"

    if contradiction_sample is None:
        merged["negative_contradiction_source"] = "base_fallback"
        return merged, "base_fallback"

    contradiction_text = str(contradiction_sample.get("negative_contradiction", "")).strip()
    if not contradiction_text:
        merged["negative_contradiction_source"] = "base_fallback"
        return merged, "base_fallback"

    merged["negative_contradiction"] = contradiction_text
    if str(contradiction_sample.get("altered_fact", "")).strip():
        merged["altered_fact"] = contradiction_sample["altered_fact"]
    merged["negative_contradiction_source"] = "verdictwrong_focus"
    return merged, "verdictwrong_focus"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "base_input_dir": str(args.base_input_dir),
        "contradiction_input_dir": str(args.contradiction_input_dir),
        "output_dir": str(args.output_dir),
        "hybrid_strategy": "base_positive_unsupported + verdictwrong_contradiction",
        "splits": {},
    }

    for split_name in ["train", "dev", "test"]:
        base_records = list(read_jsonl(args.base_input_dir / f"{split_name}.jsonl"))
        contradiction_records = list(read_jsonl(args.contradiction_input_dir / f"{split_name}.jsonl"))
        contradiction_map = {}
        for sample in contradiction_records:
            validate_sample(sample, source_name="contradiction")
            contradiction_map[str(sample["id"])] = sample

        output_records = []
        source_counts: Counter[str] = Counter()
        missing_ids = []
        for base_sample in base_records:
            validate_sample(base_sample, source_name="base")
            sample_id = str(base_sample["id"])
            contradiction_sample = contradiction_map.get(sample_id)
            if contradiction_sample is None:
                missing_ids.append(sample_id)
            merged_sample, contradiction_source = build_hybrid_sample(base_sample, contradiction_sample)
            output_records.append(merged_sample)
            source_counts[contradiction_source] += 1

        write_jsonl(args.output_dir / f"{split_name}.jsonl", output_records)
        summary["splits"][split_name] = {
            "base_samples": len(base_records),
            "contradiction_source_samples": len(contradiction_records),
            "output_samples": len(output_records),
            "contradiction_source_counts": dict(source_counts),
            "missing_contradiction_ids": len(missing_ids),
            "missing_contradiction_id_examples": missing_ids[:10],
        }

    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved hybrid rationale dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
