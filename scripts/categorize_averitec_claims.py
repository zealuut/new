#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prompting.averitec_rationale_v1 import infer_averitec_prompt_category

BAD_NEGATIVE_MARKERS = (
    "supported, not contradicted",
    "claim is supported",
    "supports the claim",
    "is supported by the evidence",
    "not contradicted",
    "still supports the gold label",
    "not applicable in this case",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Categorize AVeriTeC claims into few-shot friendly claim types."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/processed_rationales_averitec_server"),
        help="Directory containing split jsonl files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed_rationales_averitec_categorized"),
        help="Directory for categorized jsonl files and summaries.",
    )
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def classify_claim(claim: str) -> str:
    return infer_averitec_prompt_category(claim)


def rationale_quality_score(record: dict[str, Any]) -> int:
    positive = record.get("positive_rationale", "").strip()
    neg_contra = record.get("negative_contradiction", "").strip()
    neg_unsup = record.get("negative_unsupported", "").strip()
    evidence = record.get("evidence_text", "")

    score = 0
    if positive and neg_contra and neg_unsup:
        score += 1
    if positive != neg_contra and positive != neg_unsup and neg_contra != neg_unsup:
        score += 1
    if not any(marker in neg_contra.lower() for marker in BAD_NEGATIVE_MARKERS):
        score += 1
    if not any(marker in neg_unsup.lower() for marker in BAD_NEGATIVE_MARKERS):
        score += 1

    pos_len = len(tokenize(positive))
    neg_len = len(tokenize(neg_contra)) + len(tokenize(neg_unsup))
    evidence_len = len(tokenize(evidence))
    if 18 <= pos_len <= 90:
        score += 1
    if 30 <= neg_len <= 180:
        score += 1
    if evidence_len <= 220:
        score += 1
    return score


def load_split(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_seed_candidates(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        label = record.get("label", "UNKNOWN")
        category = record["claim_category"]
        grouped[category][label].append(record)

    output: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for category, label_groups in grouped.items():
        output[category] = {}
        for label, items in label_groups.items():
            ranked = sorted(
                items,
                key=lambda item: (
                    -item["fewshot_quality_score"],
                    len(tokenize(item.get("evidence_text", ""))),
                    len(tokenize(item.get("claim", ""))),
                    item.get("id", ""),
                ),
            )
            output[category][label] = [
                {
                    "id": item.get("id"),
                    "claim": item.get("claim"),
                    "label": item.get("label"),
                    "evidence_text": item.get("evidence_text"),
                    "positive_rationale": item.get("positive_rationale"),
                    "negative_contradiction": item.get("negative_contradiction"),
                    "negative_unsupported": item.get("negative_unsupported"),
                    "fewshot_quality_score": item["fewshot_quality_score"],
                }
                for item in ranked[:3]
            ]
    return output


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"input_dir": str(args.input_dir), "splits": {}}
    train_records_for_seeds: list[dict[str, Any]] = []

    for split in ("train", "dev", "test"):
        input_path = args.input_dir / f"{split}.jsonl"
        if not input_path.exists():
            continue

        records = load_split(input_path)
        category_counts: Counter[str] = Counter()
        category_label_counts: dict[str, Counter[str]] = defaultdict(Counter)

        for record in records:
            category = classify_claim(record.get("claim", ""))
            record["claim_category"] = category
            record["rationale_prompt_category"] = category
            record["fewshot_quality_score"] = rationale_quality_score(record)
            category_counts[category] += 1
            category_label_counts[category][record.get("label", "UNKNOWN")] += 1

        write_jsonl(args.output_dir / f"{split}.jsonl", records)
        summary["splits"][split] = {
            "count": len(records),
            "category_counts": dict(sorted(category_counts.items())),
            "category_label_counts": {
                category: dict(sorted(counter.items()))
                for category, counter in sorted(category_label_counts.items())
            },
        }

        if split == "train":
            train_records_for_seeds = records

    fewshot_seed_candidates = build_seed_candidates(train_records_for_seeds)

    with (args.output_dir / "category_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    with (args.output_dir / "fewshot_seed_candidates.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(fewshot_seed_candidates, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
