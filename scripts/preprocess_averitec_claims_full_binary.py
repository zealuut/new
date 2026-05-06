import argparse
import json
import random
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "averitec_raw"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_base_averitec_full_binary_official"

LABEL_MAP = {
    "Supported": "SUPPORTS",
    "Refuted": "REFUTES",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a full binary AVeriTeC split using all Supported/Refuted official samples."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--dev-test-ratio",
        type=float,
        default=0.5,
        help="Fraction of official dev binary samples assigned to dev; the rest go to test.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_jsonl(path: Path, records: list[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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


def load_binary_records(path: Path, source_split: str) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = []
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
                "official_split": source_split,
            }
        )
    return records


def stratified_split(records: list[dict], first_ratio: float, rng: random.Random) -> tuple[list[dict], list[dict]]:
    by_label = {"SUPPORTS": [], "REFUTES": []}
    for record in records:
        by_label[record["label"]].append(record)

    first: list[dict] = []
    second: list[dict] = []
    for label, items in by_label.items():
        rng.shuffle(items)
        boundary = int(round(len(items) * first_ratio))
        first.extend(items[:boundary])
        second.extend(items[boundary:])

    rng.shuffle(first)
    rng.shuffle(second)
    return first, second


def summarize(records: list[dict]) -> dict:
    return {
        "num_records": len(records),
        "label_counts": dict(Counter(record["label"] for record in records)),
        "official_split_counts": dict(Counter(record["official_split"] for record in records)),
    }


def main() -> None:
    args = parse_args()
    if not 0.0 < args.dev_test_ratio < 1.0:
        raise ValueError("--dev-test-ratio must be between 0 and 1.")

    train_path = args.input_dir / "train.json"
    dev_path = args.input_dir / "dev.json"
    if not train_path.exists() or not dev_path.exists():
        raise FileNotFoundError(
            f"Expected official AVeriTeC files in {args.input_dir}: train.json and dev.json"
        )

    rng = random.Random(args.seed)
    official_train_records = load_binary_records(train_path, "train")
    official_dev_records = load_binary_records(dev_path, "dev")
    dev_records, test_records = stratified_split(official_dev_records, args.dev_test_ratio, rng)

    summary = {
        "seed": args.seed,
        "source": "averitec",
        "mode": "full_binary_official",
        "dev_test_ratio": args.dev_test_ratio,
        "binary_labeled_total": len(official_train_records) + len(official_dev_records),
        "official_binary_counts": {
            "train": summarize(official_train_records),
            "dev_all": summarize(official_dev_records),
        },
        "splits": {
            "train": summarize(official_train_records),
            "dev": summarize(dev_records),
            "test": summarize(test_records),
        },
    }

    ensure_dir(args.output_dir)
    write_jsonl(args.output_dir / "train.jsonl", official_train_records)
    write_jsonl(args.output_dir / "dev.jsonl", dev_records)
    write_jsonl(args.output_dir / "test.jsonl", test_records)
    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved full binary AVeriTeC split to {args.output_dir}")


if __name__ == "__main__":
    main()
