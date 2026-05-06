import argparse
import re
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
TOKEN_PATTERN = re.compile(r"\b\w+\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a lightweight automatic evidence-attribution audit over rationale text."
    )
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rationale-field", type=str, default="predicted_rationale")
    parser.add_argument("--evidence-field", type=str, default="evidence_text")
    parser.add_argument("--id-field", type=str, default="id")
    parser.add_argument("--sentence-threshold", type=float, default=0.2)
    parser.add_argument("--max-examples", type=int, default=None)
    return parser.parse_args()


def split_sentences(text: str) -> list[str]:
    cleaned = " ".join(str(text).replace("\n", " ").split())
    if not cleaned:
        return []
    parts = [part.strip() for part in SENTENCE_SPLIT_PATTERN.split(cleaned) if part.strip()]
    return parts or [cleaned]


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(str(text).lower())


def token_f1(text_a: str, text_b: str) -> float:
    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)
    if not tokens_a or not tokens_b:
        return 0.0

    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    overlap = sum((counts_a & counts_b).values())
    if overlap <= 0:
        return 0.0

    precision = overlap / len(tokens_a)
    recall = overlap / len(tokens_b)
    return 2.0 * precision * recall / max(precision + recall, 1e-8)


def score_sample(
    sample: dict,
    rationale_field: str,
    evidence_field: str,
    sentence_threshold: float,
    id_field: str,
) -> dict:
    rationale_text = str(sample.get(rationale_field, "") or "").strip()
    evidence_text = str(sample.get(evidence_field, "") or "").strip()
    rationale_sentences = split_sentences(rationale_text)
    evidence_sentences = split_sentences(evidence_text)

    sentence_scores = []
    covered_evidence_indices = set()
    for rationale_sentence in rationale_sentences:
        best_index = -1
        best_score = 0.0
        best_evidence_sentence = ""
        for evidence_index, evidence_sentence in enumerate(evidence_sentences):
            score = token_f1(rationale_sentence, evidence_sentence)
            if score > best_score:
                best_score = score
                best_index = evidence_index
                best_evidence_sentence = evidence_sentence

        is_supported = best_score >= sentence_threshold
        if is_supported and best_index >= 0:
            covered_evidence_indices.add(best_index)

        sentence_scores.append(
            {
                "rationale_sentence": rationale_sentence,
                "best_evidence_index": best_index,
                "best_evidence_sentence": best_evidence_sentence,
                "best_evidence_f1": round(best_score, 6),
                "is_supported": is_supported,
            }
        )

    supported_sentences = sum(1 for item in sentence_scores if item["is_supported"])
    unsupported_sentences = len(sentence_scores) - supported_sentences
    mean_best_sentence_f1 = (
        sum(item["best_evidence_f1"] for item in sentence_scores) / len(sentence_scores)
        if sentence_scores
        else 0.0
    )
    evidence_coverage = (
        len(covered_evidence_indices) / len(evidence_sentences)
        if evidence_sentences
        else 0.0
    )
    attribution_precision = (
        supported_sentences / len(sentence_scores)
        if sentence_scores
        else 0.0
    )

    return {
        "id": sample.get(id_field),
        "rationale_field": rationale_field,
        "rationale_sentence_count": len(rationale_sentences),
        "evidence_sentence_count": len(evidence_sentences),
        "supported_sentence_count": supported_sentences,
        "unsupported_sentence_count": unsupported_sentences,
        "attribution_precision": round(attribution_precision, 6),
        "mean_best_sentence_f1": round(mean_best_sentence_f1, 6),
        "evidence_coverage": round(evidence_coverage, 6),
        "sentence_threshold": sentence_threshold,
        "sentence_scores": sentence_scores,
    }


def build_summary(sample_scores: list[dict], rationale_field: str, evidence_field: str, sentence_threshold: float) -> dict:
    total_rationale_sentences = sum(item["rationale_sentence_count"] for item in sample_scores)
    total_supported_sentences = sum(item["supported_sentence_count"] for item in sample_scores)
    return {
        "num_samples": len(sample_scores),
        "rationale_field": rationale_field,
        "evidence_field": evidence_field,
        "sentence_threshold": sentence_threshold,
        "mean_attribution_precision": (
            sum(item["attribution_precision"] for item in sample_scores) / len(sample_scores)
            if sample_scores
            else 0.0
        ),
        "mean_best_sentence_f1": (
            sum(item["mean_best_sentence_f1"] for item in sample_scores) / len(sample_scores)
            if sample_scores
            else 0.0
        ),
        "mean_evidence_coverage": (
            sum(item["evidence_coverage"] for item in sample_scores) / len(sample_scores)
            if sample_scores
            else 0.0
        ),
        "micro_supported_sentence_ratio": (
            total_supported_sentences / total_rationale_sentences
            if total_rationale_sentences
            else 0.0
        ),
        "num_empty_rationales": sum(1 for item in sample_scores if item["rationale_sentence_count"] == 0),
        "num_empty_evidence": sum(1 for item in sample_scores if item["evidence_sentence_count"] == 0),
    }


def main() -> None:
    args = parse_args()
    records = list(read_jsonl(args.input_path))
    if args.max_examples is not None:
        records = records[: args.max_examples]

    sample_scores = [
        score_sample(
            sample=record,
            rationale_field=args.rationale_field,
            evidence_field=args.evidence_field,
            sentence_threshold=float(args.sentence_threshold),
            id_field=args.id_field,
        )
        for record in records
    ]

    sample_scores_sorted = sorted(
        sample_scores,
        key=lambda item: (
            item["attribution_precision"],
            item["mean_best_sentence_f1"],
            -item["rationale_sentence_count"],
        ),
    )
    summary = build_summary(
        sample_scores=sample_scores,
        rationale_field=args.rationale_field,
        evidence_field=args.evidence_field,
        sentence_threshold=float(args.sentence_threshold),
    )

    write_jsonl(args.output_dir / "sample_scores.jsonl", sample_scores)
    write_jsonl(args.output_dir / "lowest_attribution_examples.jsonl", sample_scores_sorted[:50])
    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved evidence attribution audit to {args.output_dir}")


if __name__ == "__main__":
    main()
