import argparse
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generation.formatting import build_generator_input
from src.generation.formatting import build_generator_target
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_rationales"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "generator_sft" / "base"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a minimal SFT dataset for verdict+rationale generation."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--rationale-field",
        choices=["positive_rationale", "negative_unsupported", "negative_contradiction"],
        default="positive_rationale",
    )
    parser.add_argument(
        "--input-mode",
        choices=["claim_evidence", "claim_only"],
        default="claim_evidence",
    )
    return parser.parse_args()


def build_record(sample: dict, rationale_field: str, input_mode: str) -> dict:
    target_verdict = str(sample["label"]).strip().upper()
    if rationale_field == "negative_contradiction":
        target_verdict = "REFUTES" if target_verdict == "SUPPORTS" else "SUPPORTS"

    rationale = str(sample[rationale_field]).strip()
    return {
        "id": sample["id"],
        "sample_id": sample["id"],
        "claim": sample["claim"],
        "evidence_text": sample["evidence_text"],
        "gold_label": str(sample["label"]).strip().upper(),
        "target_verdict": target_verdict,
        "target_rationale": rationale,
        "source_rationale_field": rationale_field,
        "prompt": build_generator_input(
            claim=sample["claim"],
            evidence_text=sample["evidence_text"],
            input_mode=input_mode,
        ),
        "target_text": build_generator_target(
            predicted_verdict=target_verdict,
            rationale=rationale,
        ),
    }


def main() -> None:
    args = parse_args()
    summary = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "rationale_field": args.rationale_field,
        "input_mode": args.input_mode,
        "splits": {},
    }

    for split_name in ["train", "dev", "test"]:
        source_records = list(read_jsonl(args.input_dir / f"{split_name}.jsonl"))
        records = [
            build_record(sample, args.rationale_field, args.input_mode)
            for sample in source_records
        ]
        write_jsonl(args.output_dir / f"{split_name}.jsonl", records)
        summary["splits"][split_name] = {
            "num_examples": len(records),
            "target_verdict_counts": dict(Counter(item["target_verdict"] for item in records)),
        }

    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved generator SFT dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
