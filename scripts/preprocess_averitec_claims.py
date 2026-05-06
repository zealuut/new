import argparse
import json
import random
import site
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
vendor_dir = REPO_ROOT / ".vendor"
if vendor_dir.is_dir() and str(vendor_dir) not in sys.path:
    sys.path.insert(0, str(vendor_dir))
user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from huggingface_hub import hf_hub_download

from src.utils.io import save_json
from src.utils.io import write_jsonl


LABEL_MAP = {
    "Supported": "SUPPORTS",
    "Refuted": "REFUTES",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess a balanced AVeriTeC subset for claim-screening experiments."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed_base_averitec",
    )
    parser.add_argument("--train-size", type=int, default=500)
    parser.add_argument("--dev-size", type=int, default=100)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_evidence_text(sample: dict) -> str:
    parts = []
    justification = str(sample.get("justification") or "").strip()
    if justification:
        parts.append(justification)

    for question_block in sample.get("questions") or []:
        question = str(question_block.get("question") or "").strip()
        for answer in question_block.get("answers") or []:
            answer_text = str(answer.get("boolean_explanation") or answer.get("answer") or "").strip()
            if question and answer_text:
                parts.append(f"Q: {question} A: {answer_text}")
            elif answer_text:
                parts.append(answer_text)

    return " ".join(part for part in parts if part)


def load_labeled_records() -> list[dict]:
    train_path = hf_hub_download("chenxwh/AVeriTeC", "data/train.json")
    dev_path = hf_hub_download("chenxwh/AVeriTeC", "data/dev.json")

    records = []
    for source_split, path in [("train", train_path), ("dev", dev_path)]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for index, sample in enumerate(data):
            label = sample.get("label")
            if label not in LABEL_MAP:
                continue
            evidence_text = build_evidence_text(sample)
            if not evidence_text:
                continue
            records.append(
                {
                    "id": f"averitec::{source_split}::{index}",
                    "claim": str(sample["claim"]).strip(),
                    "label": LABEL_MAP[label],
                    "evidence_text": evidence_text,
                    "source": "averitec",
                }
            )
    return records


def sample_balanced(records: list[dict], size: int, rng: random.Random) -> list[dict]:
    by_label = {"SUPPORTS": [], "REFUTES": []}
    for record in records:
        by_label[record["label"]].append(record)

    for items in by_label.values():
        rng.shuffle(items)

    half = size // 2
    if len(by_label["SUPPORTS"]) < half or len(by_label["REFUTES"]) < half:
        raise ValueError("Not enough labeled AVeriTeC samples to build balanced split.")

    selected = by_label["SUPPORTS"][:half] + by_label["REFUTES"][:half]
    rng.shuffle(selected)
    return selected


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    all_records = load_labeled_records()
    rng.shuffle(all_records)

    split_sizes = {
        "train": args.train_size,
        "dev": args.dev_size,
        "test": args.test_size,
    }

    remaining = list(all_records)
    outputs = {}
    summary = {"seed": args.seed, "source": "averitec", "splits": {}}

    for split_name, split_size in split_sizes.items():
        sampled = sample_balanced(remaining, split_size, rng)
        sampled_ids = {record["id"] for record in sampled}
        remaining = [record for record in remaining if record["id"] not in sampled_ids]
        outputs[split_name] = sampled
        summary["splits"][split_name] = {
            "num_records": len(sampled),
            "label_counts": dict(Counter(item["label"] for item in sampled)),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, records in outputs.items():
        write_jsonl(args.output_dir / f"{split_name}.jsonl", records)
    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved AVeriTeC claim subset to {args.output_dir}")


if __name__ == "__main__":
    main()
