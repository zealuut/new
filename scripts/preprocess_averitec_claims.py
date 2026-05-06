import argparse
import base64
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "averitec_raw"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_base_averitec"
GITHUB_API_DATA_URL = "https://api.github.com/repos/MichSchli/AVeriTeC/contents/data?ref=main"
DOWNLOAD_FILES = {
    "train.json",
    "dev.json",
    "filtered_parallel_src.json",
    "filtered_parallel_tgt.json",
    "misinfo_list.txt",
}
REQUIRED_FILES = {"train.json", "dev.json"}


LABEL_MAP = {
    "Supported": "SUPPORTS",
    "Refuted": "REFUTES",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess a balanced AVeriTeC subset for claim-screening experiments."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing raw AVeriTeC files. Missing official files are auto-downloaded by default.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--train-size", type=int, default=500)
    parser.add_argument("--dev-size", type=int, default=100)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of auto-downloading official raw files when train/dev JSON is missing.",
    )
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


def download_official_averitec_files(input_dir: Path) -> None:
    ensure_dir(input_dir)
    print(f"Downloading official AVeriTeC files to {input_dir}")
    with urllib.request.urlopen(GITHUB_API_DATA_URL, timeout=30) as response:
        entries = json.load(response)

    by_name = {entry["name"]: entry for entry in entries}
    missing = DOWNLOAD_FILES - set(by_name)
    if missing:
        raise RuntimeError(f"Official AVeriTeC listing is missing expected files: {sorted(missing)}")

    for filename in sorted(DOWNLOAD_FILES):
        target_path = input_dir / filename
        if target_path.exists():
            continue
        blob_url = by_name[filename]["git_url"]
        with urllib.request.urlopen(blob_url, timeout=60) as response:
            blob = json.load(response)
        if blob.get("encoding") != "base64":
            raise RuntimeError(f"Unexpected encoding for {filename}: {blob.get('encoding')}")
        target_path.write_bytes(base64.b64decode(blob["content"]))
        print(f"Saved {filename} -> {target_path}")


def resolve_source_paths(input_dir: Path, allow_download: bool) -> list[tuple[str, Path]]:
    train_path = input_dir / "train.json"
    dev_path = input_dir / "dev.json"
    if train_path.exists() and dev_path.exists():
        return [("train", train_path), ("dev", dev_path)]

    if not allow_download:
        raise FileNotFoundError(
            f"Missing raw AVeriTeC files in {input_dir}. Expected train.json and dev.json."
        )

    download_official_averitec_files(input_dir)
    if train_path.exists() and dev_path.exists():
        return [("train", train_path), ("dev", dev_path)]

    raise FileNotFoundError(
        f"AVeriTeC download finished but train/dev JSON is still missing in {input_dir}."
    )


def load_labeled_records(input_dir: Path, allow_download: bool) -> list[dict]:
    source_paths = resolve_source_paths(input_dir=input_dir, allow_download=allow_download)

    records = []
    for source_split, path in source_paths:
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
    all_records = load_labeled_records(
        input_dir=args.input_dir,
        allow_download=not args.no_download,
    )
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
