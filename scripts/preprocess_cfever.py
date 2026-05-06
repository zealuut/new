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
from src.data.external_data_utils import download_url
from src.data.external_data_utils import extract_archive
from src.data.external_data_utils import sample_balanced_binary
from src.data.external_data_utils import split_records
from src.utils.io import ensure_dir
from src.utils.io import save_json
from src.utils.io import write_jsonl


CFEVER_TRAIN_URL = "https://raw.githubusercontent.com/IKMLab/CFEVER-data/main/data/train.jsonl"
CFEVER_DEV_URL = "https://raw.githubusercontent.com/IKMLab/CFEVER-data/main/data/dev.jsonl"
CFEVER_TEST_URL = "https://raw.githubusercontent.com/IKMLab/CFEVER-data/main/data/test.jsonl"
CFEVER_WIKI_FILE_ID = "1uFkoHbJ2iqm2pMR3rHHBTym3Q7pukKm8"
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "cfever_raw"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_base_cfever_binary_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess CFEVER into normalized binary JSONL splits.")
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


def ensure_cfever_files(input_dir: Path, download_if_missing: bool) -> tuple[Path, Path, Path, Path]:
    train_path = input_dir / "train.jsonl"
    dev_path = input_dir / "dev.jsonl"
    test_path = input_dir / "test.jsonl"
    wiki_zip_path = input_dir / "wiki-pages.zip"
    wiki_dir = input_dir / "wiki-pages"

    if not train_path.exists() and download_if_missing:
        ensure_dir(input_dir)
        download_url(CFEVER_TRAIN_URL, train_path)
    if not dev_path.exists() and download_if_missing:
        download_url(CFEVER_DEV_URL, dev_path)
    if not test_path.exists() and download_if_missing:
        try:
            download_url(CFEVER_TEST_URL, test_path)
        except Exception:
            pass
    if not wiki_dir.exists() and download_if_missing:
        if not wiki_zip_path.exists():
            download_gdrive(CFEVER_WIKI_FILE_ID, wiki_zip_path)
        extract_archive(wiki_zip_path, input_dir)

    if not train_path.exists() or not dev_path.exists():
        raise FileNotFoundError(
            f"Missing CFEVER train/dev raw files under {input_dir}. Re-run with --download-if-missing."
        )
    if not wiki_dir.exists():
        raise FileNotFoundError(
            f"Missing CFEVER wiki-pages under {input_dir}. Re-run with --download-if-missing."
        )
    return train_path, dev_path, test_path, wiki_dir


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
    if normalized in {"SUPPORTS", "SUPPORT", "TRUE"}:
        return "SUPPORTS"
    if normalized in {"REFUTES", "REFUTE", "CONTRADICT", "CONTRADICTS", "FALSE"}:
        return "REFUTES"
    return None


def parse_lines_field(lines_value) -> dict[int, str]:
    sentence_map: dict[int, str] = {}
    if isinstance(lines_value, str):
        for raw_line in lines_value.split("\n"):
            raw_line = raw_line.strip()
            if not raw_line or "\t" not in raw_line:
                continue
            index_text, sentence = raw_line.split("\t", 1)
            try:
                sentence_map[int(index_text)] = sentence.strip()
            except ValueError:
                continue
        return sentence_map

    if isinstance(lines_value, list):
        for item in lines_value:
            if isinstance(item, dict):
                idx = item.get("line_num") or item.get("id") or item.get("index")
                text = item.get("text") or item.get("sentence")
                if isinstance(idx, int) and isinstance(text, str) and text.strip():
                    sentence_map[idx] = text.strip()
        return sentence_map

    return sentence_map


def build_wiki_sentence_map(wiki_dir: Path) -> dict[str, dict[int, str]]:
    page_map: dict[str, dict[int, str]] = {}
    for path in wiki_dir.rglob("*.jsonl"):
        for record in read_jsonl(path):
            page_id = str(record.get("id") or record.get("title") or "").strip()
            if not page_id:
                continue
            sentence_map = parse_lines_field(record.get("lines"))
            if sentence_map:
                page_map[page_id] = sentence_map
    return page_map


def iter_evidence_refs(evidence_field):
    if not isinstance(evidence_field, list):
        return
    for group in evidence_field:
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, list):
                continue
            page = None
            line = None
            if len(item) >= 4 and isinstance(item[2], str) and isinstance(item[3], int):
                page = item[2]
                line = item[3]
            elif len(item) >= 2 and isinstance(item[0], str) and isinstance(item[1], int):
                page = item[0]
                line = item[1]
            elif len(item) >= 2 and isinstance(item[-2], str) and isinstance(item[-1], int):
                page = item[-2]
                line = item[-1]
            if page is not None and line is not None:
                yield str(page).strip(), int(line)


def build_evidence_text(record: dict, wiki_map: dict[str, dict[int, str]]) -> str:
    pieces: list[str] = []
    seen = set()
    for page, line_number in iter_evidence_refs(record.get("evidence")):
        page_lines = wiki_map.get(page)
        if not page_lines:
            continue
        sentence = str(page_lines.get(line_number, "")).strip()
        key = (page, line_number, sentence)
        if not sentence or key in seen:
            continue
        seen.add(key)
        pieces.append(f"{page}: {sentence}")
    return " ".join(pieces)


def normalize_record(record: dict, wiki_map: dict[str, dict[int, str]], split_name: str) -> dict | None:
    label = canonicalize_label(record.get("label"))
    if label is None:
        return None
    evidence_text = build_evidence_text(record, wiki_map)
    if not evidence_text:
        return None
    return {
        "id": f"cfever::{split_name}::{record.get('id')}",
        "claim": str(record.get("claim", "")).strip(),
        "label": label,
        "evidence_text": evidence_text,
        "source": "cfever_gold_wiki",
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
    train_path, dev_path, test_path, wiki_dir = ensure_cfever_files(args.input_dir, args.download_if_missing)
    wiki_map = build_wiki_sentence_map(wiki_dir)

    train_records = [
        normalized
        for record in read_jsonl(train_path)
        if (normalized := normalize_record(record, wiki_map, "train")) is not None
    ]
    dev_source_records = [
        normalized
        for record in read_jsonl(dev_path)
        if (normalized := normalize_record(record, wiki_map, "dev")) is not None
    ]
    test_source_records = []
    if test_path.exists():
        test_source_records = [
            normalized
            for record in read_jsonl(test_path)
            if (normalized := normalize_record(record, wiki_map, "test")) is not None
        ]

    if test_source_records:
        dev_records = dev_source_records
        test_records = test_source_records
    else:
        dev_records, test_records = split_records(dev_source_records, seed=args.seed, dev_ratio=0.5)

    train_records = maybe_sample(train_records, args.mode, args.train_size, args.seed, args.max_per_split)
    dev_records = maybe_sample(dev_records, args.mode, args.dev_size, args.seed, args.max_per_split)
    test_records = maybe_sample(test_records, args.mode, args.test_size, args.seed, args.max_per_split)

    ensure_dir(args.output_dir)
    write_jsonl(args.output_dir / "train.jsonl", train_records)
    write_jsonl(args.output_dir / "dev.jsonl", dev_records)
    write_jsonl(args.output_dir / "test.jsonl", test_records)

    summary = {
        "dataset": "cfever",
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
            "dev": str(dev_path),
            "test": str(test_path),
            "wiki_dir": str(wiki_dir),
        },
        "notes": (
            "Evidence sentences were recovered from CFEVER wiki-pages. "
            "If official test labels are unavailable, official dev is split into local dev/test."
        ),
    }
    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved processed CFEVER splits to {args.output_dir}")


if __name__ == "__main__":
    main()
