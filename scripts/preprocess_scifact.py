import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.external_data_utils import download_url
from src.data.external_data_utils import extract_archive
from src.data.external_data_utils import find_first_file
from src.data.external_data_utils import sample_balanced_binary
from src.data.external_data_utils import split_records
from src.utils.io import ensure_dir
from src.utils.io import save_json
from src.utils.io import write_jsonl


SCIFACT_DATA_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "scifact_raw"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_base_scifact_binary_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess SciFact into normalized binary JSONL splits.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mode", choices=["sample", "full"], default="full")
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--dev-size", type=int, default=250)
    parser.add_argument("--test-size", type=int, default=250)
    parser.add_argument("--max-per-split", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download-if-missing", action="store_true")
    return parser.parse_args()


def ensure_scifact_files(input_dir: Path, download_if_missing: bool) -> tuple[Path, Path, Path]:
    corpus_path = input_dir / "corpus.jsonl"
    train_path = input_dir / "claims_train.jsonl"
    dev_path = input_dir / "claims_dev.jsonl"
    if corpus_path.exists() and train_path.exists() and dev_path.exists():
        return corpus_path, train_path, dev_path

    if not download_if_missing:
        raise FileNotFoundError(
            f"Missing SciFact raw files under {input_dir}. Re-run with --download-if-missing."
        )

    ensure_dir(input_dir)
    archive_path = input_dir / "scifact_data.tar.gz"
    if not archive_path.exists():
        download_url(SCIFACT_DATA_URL, archive_path)
    extract_dir = input_dir / "extracted"
    ensure_dir(extract_dir)
    extract_archive(archive_path, extract_dir)

    for filename in ["corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl"]:
        source_path = find_first_file(extract_dir, filename)
        if source_path is None:
            raise FileNotFoundError(f"Could not find {filename} after extracting SciFact archive.")
        target_path = input_dir / filename
        if not target_path.exists():
            target_path.write_bytes(source_path.read_bytes())

    return corpus_path, train_path, dev_path


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def canonicalize_label(value) -> str | None:
    normalized = str(value).strip().upper()
    if normalized in {"SUPPORT", "SUPPORTS"}:
        return "SUPPORTS"
    if normalized in {"CONTRADICT", "CONTRADICTS", "REFUTE", "REFUTES"}:
        return "REFUTES"
    return None


def derive_claim_label(record: dict) -> str | None:
    explicit = canonicalize_label(record.get("label"))
    if explicit is not None:
        return explicit

    evidence = record.get("evidence") or {}
    if not isinstance(evidence, dict):
        return None
    for entries in evidence.values():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            entry_label = extract_entry_label(entry)
            if entry_label is not None:
                return entry_label
    return None


def build_corpus_map(corpus_path: Path) -> dict[str, dict]:
    corpus = {}
    for record in read_jsonl(corpus_path):
        doc_id = str(record.get("doc_id") or record.get("_id") or record.get("id"))
        corpus[doc_id] = record
    return corpus


def extract_sentence_indices(entry) -> list[int]:
    if isinstance(entry, dict):
        raw = entry.get("sentences") or entry.get("sentence_ids") or entry.get("evidence") or []
        return [int(item) for item in raw if isinstance(item, int)]
    if isinstance(entry, list):
        return [int(item) for item in entry if isinstance(item, int)]
    return []


def extract_entry_label(entry) -> str | None:
    if isinstance(entry, dict):
        return canonicalize_label(entry.get("label"))
    return None


def build_evidence_text(claim_record: dict, corpus_map: dict[str, dict], target_label: str) -> str:
    evidence = claim_record.get("evidence") or {}
    pieces: list[str] = []
    seen = set()

    if not isinstance(evidence, dict):
        return ""

    for doc_id, entries in evidence.items():
        doc = corpus_map.get(str(doc_id))
        if doc is None:
            continue
        title = str(doc.get("title", "")).strip()
        abstract = doc.get("abstract") or []
        if not isinstance(entries, list):
            continue
        for entry in entries:
            entry_label = extract_entry_label(entry)
            if entry_label is not None and entry_label != target_label:
                continue
            for sentence_index in extract_sentence_indices(entry):
                if sentence_index < 0 or sentence_index >= len(abstract):
                    continue
                sentence = str(abstract[sentence_index]).strip()
                key = (title, sentence_index, sentence)
                if not sentence or key in seen:
                    continue
                seen.add(key)
                if title:
                    pieces.append(f"{title}: {sentence}")
                else:
                    pieces.append(sentence)

    return " ".join(pieces)


def normalize_claim_record(record: dict, corpus_map: dict[str, dict], split_name: str) -> dict | None:
    label = derive_claim_label(record)
    if label is None:
        return None
    evidence_text = build_evidence_text(record, corpus_map, label)
    if not evidence_text:
        return None
    claim_id = record.get("id")
    return {
        "id": f"scifact::{split_name}::{claim_id}",
        "claim": str(record.get("claim", "")).strip(),
        "label": label,
        "evidence_text": evidence_text,
        "source": "scifact_gold_abstract",
    }


def maybe_sample(records: list[dict], mode: str, size: int, seed: int, max_per_split: int | None) -> list[dict]:
    output = list(records)
    if mode == "sample":
        output = sample_balanced_binary(output, total_size=min(size, len(output)), seed=seed)
    if max_per_split is not None:
        output = output[:max_per_split]
    return output


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    corpus_path, train_path, dev_path = ensure_scifact_files(args.input_dir, args.download_if_missing)
    corpus_map = build_corpus_map(corpus_path)

    train_records = [
        normalized
        for record in read_jsonl(train_path)
        if (normalized := normalize_claim_record(record, corpus_map, "train")) is not None
    ]
    dev_source_records = [
        normalized
        for record in read_jsonl(dev_path)
        if (normalized := normalize_claim_record(record, corpus_map, "dev")) is not None
    ]
    dev_records, test_records = split_records(dev_source_records, seed=args.seed, dev_ratio=0.5)

    train_records = maybe_sample(train_records, args.mode, args.train_size, args.seed, args.max_per_split)
    dev_records = maybe_sample(dev_records, args.mode, args.dev_size, args.seed, args.max_per_split)
    test_records = maybe_sample(test_records, args.mode, args.test_size, args.seed, args.max_per_split)

    ensure_dir(args.output_dir)
    write_jsonl(args.output_dir / "train.jsonl", train_records)
    write_jsonl(args.output_dir / "dev.jsonl", dev_records)
    write_jsonl(args.output_dir / "test.jsonl", test_records)

    summary = {
        "dataset": "scifact",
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
            "corpus": str(corpus_path),
            "train": str(train_path),
            "dev": str(dev_path),
        },
        "notes": "Official SciFact train kept as train; official dev was split into local dev/test for a fully labeled pipeline run.",
    }
    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved processed SciFact splits to {args.output_dir}")


if __name__ == "__main__":
    main()
