import argparse
import json
import random
from collections import Counter
from pathlib import Path


SOURCE_NAME = "fever_gold_evidence"
ALLOWED_LABELS = {"SUPPORTS", "REFUTES"}
SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a small balanced FEVER subset with normalized JSONL schema."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/fever"),
        help="Directory containing train.jsonl, valid.jsonl, test.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/fever_small_balanced"),
        help="Directory to save normalized subset files",
    )
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--dev-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=200)
    return parser.parse_args()


def normalize_evidence(evidence):
    texts = []
    seen = set()
    for item in evidence or []:
        if not isinstance(item, list) or len(item) < 3:
            continue
        text = str(item[2]).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        texts.append(text)
    return " ".join(texts)


def normalize_record(record):
    return {
        "id": str(record["id"]),
        "claim": record["claim"].strip(),
        "label": record["label"],
        "evidence_text": normalize_evidence(record.get("evidence", [])),
        "source": SOURCE_NAME,
    }


def load_candidates(path):
    candidates = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("label") not in ALLOWED_LABELS:
                continue
            normalized = normalize_record(record)
            if not normalized["evidence_text"]:
                continue
            candidates.append(normalized)
    return candidates


def sample_balanced(records, total_size, rng):
    by_label = {"SUPPORTS": [], "REFUTES": []}
    for record in records:
        by_label[record["label"]].append(record)

    for label_records in by_label.values():
        rng.shuffle(label_records)

    half = total_size // 2
    selection = []

    supports_take = min(half, len(by_label["SUPPORTS"]))
    refutes_take = min(half, len(by_label["REFUTES"]))
    selection.extend(by_label["SUPPORTS"][:supports_take])
    selection.extend(by_label["REFUTES"][:refutes_take])

    remaining = total_size - len(selection)
    if remaining > 0:
        leftovers = (
            by_label["SUPPORTS"][supports_take:] + by_label["REFUTES"][refutes_take:]
        )
        if len(leftovers) < remaining:
            raise ValueError(
                f"Not enough samples to build split of size {total_size}. "
                f"Have {len(selection) + len(leftovers)} usable records."
            )
        rng.shuffle(leftovers)
        selection.extend(leftovers[:remaining])

    rng.shuffle(selection)
    return selection


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    rng = random.Random(SEED)

    split_config = {
        "train": ("train.jsonl", args.train_size),
        "dev": ("valid.jsonl", args.dev_size),
        "test": ("test.jsonl", args.test_size),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seed": SEED, "source": SOURCE_NAME, "splits": {}}

    for output_name, (input_file, size) in split_config.items():
        input_path = args.input_dir / input_file
        records = load_candidates(input_path)
        sampled = sample_balanced(records, size, rng)
        output_path = args.output_dir / f"{output_name}.jsonl"
        write_jsonl(output_path, sampled)
        summary["splits"][output_name] = {
            "input_file": input_file,
            "requested_size": size,
            "actual_size": len(sampled),
            "label_counts": dict(Counter(record["label"] for record in sampled)),
        }

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
