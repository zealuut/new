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
    "true statement": "SUPPORTS",
    "false statement": "REFUTES",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess a balanced LIAR subset for claim-screening experiments."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed_base_liar",
    )
    parser.add_argument("--train-size", type=int, default=500)
    parser.add_argument("--dev-size", type=int, default=100)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_split(split_name: str) -> list[dict]:
    raw_name = {"dev": "val"}.get(split_name, split_name)
    path = hf_hub_download("UKPLab/liar", f"{raw_name}.jsonl", repo_type="dataset")
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            sample = json.loads(line)
            label_text = sample.get("label_text")
            if label_text not in LABEL_MAP:
                continue
            records.append(
                {
                    "id": f"liar::{split_name}::{index}",
                    "claim": str(sample["text"]).strip(),
                    "label": LABEL_MAP[label_text],
                    "evidence_text": "",
                    "source": "liar",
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
        raise ValueError("Not enough LIAR samples to build balanced split.")

    selected = by_label["SUPPORTS"][:half] + by_label["REFUTES"][:half]
    rng.shuffle(selected)
    return selected


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    outputs = {}
    summary = {"seed": args.seed, "source": "liar", "splits": {}}
    split_sizes = {"train": args.train_size, "dev": args.dev_size, "test": args.test_size}

    for split_name, split_size in split_sizes.items():
        raw_records = load_split(split_name)
        sampled = sample_balanced(raw_records, split_size, rng)
        outputs[split_name] = sampled
        summary["splits"][split_name] = {
            "num_records": len(sampled),
            "label_counts": dict(Counter(item["label"] for item in sampled)),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, records in outputs.items():
        write_jsonl(args.output_dir / f"{split_name}.jsonl", records)
    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved LIAR claim subset to {args.output_dir}")


if __name__ == "__main__":
    main()
