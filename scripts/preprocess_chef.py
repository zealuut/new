import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.external_data_utils import download_gdrive
from src.data.external_data_utils import extract_archive
from src.data.external_data_utils import find_first_file
from src.data.external_data_utils import sample_balanced_binary
from src.data.external_data_utils import split_records
from src.utils.io import ensure_dir
from src.utils.io import save_json
from src.utils.io import write_jsonl


CHEF_FILE_ID = "1QKe9i-yXDKh87p4ukRFSnzE03-hAzMto"
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "chef_raw"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_base_chef_binary_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess CHEF into normalized binary JSONL splits.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--dev-size", type=int, default=250)
    parser.add_argument("--test-size", type=int, default=250)
    parser.add_argument("--max-per-split", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download-if-missing", action="store_true")
    return parser.parse_args()


def ensure_chef_files(input_dir: Path, download_if_missing: bool) -> tuple[Path, Path | None, Path | None]:
    candidate_train = find_first_file(input_dir, "train.json")
    candidate_dev = find_first_file(input_dir, "dev.json")
    candidate_test = find_first_file(input_dir, "test.json")
    if candidate_train is not None:
        return candidate_train, candidate_dev, candidate_test

    if not download_if_missing:
        raise FileNotFoundError(
            f"Missing CHEF train.json under {input_dir}. Re-run with --download-if-missing."
        )

    ensure_dir(input_dir)
    archive_path = input_dir / "chef_dataset_archive"
    if not archive_path.exists():
        download_gdrive(CHEF_FILE_ID, archive_path)
    extract_dir = input_dir / "extracted"
    ensure_dir(extract_dir)
    extract_archive(archive_path, extract_dir)

    candidate_train = find_first_file(extract_dir, "train.json")
    candidate_dev = find_first_file(extract_dir, "dev.json")
    candidate_test = find_first_file(extract_dir, "test.json")
    if candidate_train is None:
        raise FileNotFoundError("Could not find CHEF train.json after extraction.")
    return candidate_train, candidate_dev, candidate_test


def load_json_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    payload = json.loads(text)
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ["data", "records", "examples"]:
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    raise ValueError(f"Unsupported CHEF JSON structure: {path}")


def canonicalize_label(value) -> str | None:
    normalized = str(value).strip().upper()
    if normalized in {"SUPPORTS", "SUPPORT", "TRUE"}:
        return "SUPPORTS"
    if normalized in {"REFUTES", "REFUTE", "FALSE", "CONTRADICT", "CONTRADICTS"}:
        return "REFUTES"
    if normalized in {"0", "1"}:
        return "SUPPORTS" if normalized == "1" else "REFUTES"
    return None


def flatten_evidence(value) -> list[str]:
    snippets: list[str] = []
    if isinstance(value, str):
        text = value.strip()
        if text:
            snippets.append(text)
        return snippets

    if isinstance(value, dict):
        for key in ["text", "content", "sentence", "snippet", "evidence", "title"]:
            if key in value:
                snippets.extend(flatten_evidence(value[key]))
        for item in value.values():
            if isinstance(item, (list, dict)):
                snippets.extend(flatten_evidence(item))
        return snippets

    if isinstance(value, list):
        for item in value:
            snippets.extend(flatten_evidence(item))
        return snippets

    return snippets


def build_evidence_text(record: dict) -> str:
    candidate_fields = [
        "gold evidence",
        "gold_evidence",
        "evidence",
        "evidence_list",
        "supporting_evidence",
        "supporting_sentences",
        "documents",
        "context",
    ]
    seen = set()
    snippets: list[str] = []
    for field in candidate_fields:
        if field not in record:
            continue
        for snippet in flatten_evidence(record[field]):
            normalized = snippet.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            snippets.append(normalized)
    return " ".join(snippets)


def extract_claim(record: dict) -> str:
    for key in ["claim", "statement", "text", "content", "question"]:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def normalize_record(record: dict, split_name: str, index: int) -> dict | None:
    label = None
    for key in ["label", "gold_label", "verdict", "claim_label"]:
        label = canonicalize_label(record.get(key))
        if label is not None:
            break
    if label is None:
        return None
    claim = extract_claim(record)
    evidence_text = build_evidence_text(record)
    if not claim or not evidence_text:
        return None
    raw_id = record.get("id") or record.get("claimId") or index
    return {
        "id": f"chef::{split_name}::{raw_id}",
        "claim": claim,
        "label": label,
        "evidence_text": evidence_text,
        "source": "chef_gold_evidence",
    }


def maybe_sample(records: list[dict], mode: str, size: int, seed: int, max_per_split: int | None) -> list[dict]:
    output = list(records)
    if mode == "sample":
        output = sample_balanced_binary(output, total_size=min(size, len(output)), seed=seed)
    if max_per_split is not None:
        output = output[:max_per_split]
    return output


def normalize_split(path: Path, split_name: str) -> list[dict]:
    normalized_records = []
    for index, record in enumerate(load_json_records(path)):
        normalized = normalize_record(record, split_name, index)
        if normalized is not None:
            normalized_records.append(normalized)
    return normalized_records


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    train_path, dev_path, test_path = ensure_chef_files(args.input_dir, args.download_if_missing)

    train_records = normalize_split(train_path, "train")
    dev_records = normalize_split(dev_path, "dev") if dev_path is not None and dev_path.exists() else []
    test_records = normalize_split(test_path, "test") if test_path is not None and test_path.exists() else []

    if dev_records and not test_records:
        dev_records, test_records = split_records(dev_records, seed=args.seed, dev_ratio=0.5)
    elif not dev_records and test_records:
        dev_records, test_records = split_records(test_records, seed=args.seed, dev_ratio=0.5)
    elif not dev_records and not test_records:
        train_records, held_out = split_records(train_records, seed=args.seed, dev_ratio=0.8)
        dev_records, test_records = split_records(held_out, seed=args.seed, dev_ratio=0.5)

    train_records = maybe_sample(train_records, args.mode, args.train_size, args.seed, args.max_per_split)
    dev_records = maybe_sample(dev_records, args.mode, args.dev_size, args.seed, args.max_per_split)
    test_records = maybe_sample(test_records, args.mode, args.test_size, args.seed, args.max_per_split)

    ensure_dir(args.output_dir)
    write_jsonl(args.output_dir / "train.jsonl", train_records)
    write_jsonl(args.output_dir / "dev.jsonl", dev_records)
    write_jsonl(args.output_dir / "test.jsonl", test_records)

    summary = {
        "dataset": "chef",
        "mode": args.mode,
        "seed": args.seed,
        "splits": {
            "train": {
                "num_records": len(train_records),
                "label_counts": dict(Counter(item["label"] for item in train_records)),
            },
            "dev": {
                "num_records": len(dev_records),
                "label_counts": dict(Counter(item["label"] for item in dev_records)),
            },
            "test": {
                "num_records": len(test_records),
                "label_counts": dict(Counter(item["label"] for item in test_records)),
            },
        },
        "raw_files": {
            "train": str(train_path),
            "dev": str(dev_path) if dev_path is not None else None,
            "test": str(test_path) if test_path is not None else None,
        },
        "notes": (
            "CHEF preprocessing uses flexible field extraction because upstream archives vary. "
            "Only samples with binary-mappable labels and non-empty direct evidence text are kept."
        ),
    }
    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved processed CHEF splits to {args.output_dir}")


if __name__ == "__main__":
    main()
