import argparse
import json
import logging
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_rationales import append_jsonl
from scripts.generate_rationales import build_generator
from scripts.generate_rationales import load_existing_ids
from scripts.generate_rationales import save_raw_response
from scripts.generate_rationales import iter_jsonl
from scripts.generate_rationales_decoupled import build_generator_args
from scripts.generate_rationales_decoupled import configure_logging
from scripts.generate_rationales_decoupled import run_stage
from src.prompting.averitec_rationale_v1 import build_averitec_self_error_negative_prompt
from src.prompting.averitec_rationale_v1 import build_averitec_self_error_positive_prompt
from src.prompting.averitec_rationale_v1 import infer_averitec_prompt_category
from src.utils.io import read_jsonl
from src.utils.io import save_json


DEFAULT_BACKEND = "api"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DEFAULT_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_base_averitec_server"
DEFAULT_FIRSTPASS_DIR = REPO_ROOT / "data" / "averitec_firstpass_v1_api7b"
DEFAULT_SEED_DIR = REPO_ROOT / "data" / "processed_rationales_averitec_decoupled_v1_api7b"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_rationales_averitec_self_error_retrieval_binary_v1_api7b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build binary AVeriTeC rationale pairs from the model's own correct/wrong first-pass rationales plus retrieval prompts."
    )
    parser.add_argument("--backend", choices=["api", "local"], default=DEFAULT_BACKEND)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-url", default=os.environ.get("RATIONALE_API_URL", DEFAULT_API_URL))
    parser.add_argument("--api-key", default=os.environ.get("RATIONALE_API_KEY"))
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--firstpass-dir", type=Path, default=DEFAULT_FIRSTPASS_DIR)
    parser.add_argument("--seed-dir", type=Path, default=DEFAULT_SEED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--retrieval-split", choices=["train"], default="train")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--request-timeout", type=int, default=120)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "dev", "test"],
        default=["train", "dev", "test"],
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args()


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def normalize_for_compare(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def is_high_quality_firstpass(record: dict[str, Any]) -> bool:
    fact_anchor = str(record.get("fact_anchor", "")).strip()
    rationale = str(record.get("rationale", "")).strip()
    predicted_label = str(record.get("predicted_label", "")).strip().upper()
    if not fact_anchor or not rationale:
        return False
    if "Q:" in rationale or "A:" in rationale:
        return False
    if len(rationale) > 480:
        return False

    sentences = split_sentences(rationale)
    if len(sentences) < 2 or len(sentences) > 4:
        return False
    normalized_sentences = [normalize_for_compare(sentence) for sentence in sentences]
    if len(set(normalized_sentences)) != len(normalized_sentences):
        return False

    has_match = "That matches the claim because" in rationale
    has_conflict = "That conflicts with the claim because" in rationale
    if predicted_label == "SUPPORTS":
        if not has_match or has_conflict:
            return False
    elif predicted_label == "REFUTES":
        if not has_conflict or has_match:
            return False
    else:
        return False
    return True


def build_retrieval_text(record: dict[str, Any]) -> str:
    return "\n".join(
        [
            str(record.get("claim", "")).strip(),
            str(record.get("evidence_text", "")).strip(),
            str(record.get("fact_anchor", "")).strip(),
        ]
    )


def normalize_firstpass_record(record: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(record)
    normalized["gold_label"] = str(record.get("gold_label", "")).strip().upper()
    normalized["predicted_label"] = str(record.get("predicted_label", "")).strip().upper()
    normalized["is_correct"] = bool(record.get("is_correct"))
    normalized["prompt_category"] = record.get("prompt_category") or infer_averitec_prompt_category(
        normalized.get("claim", ""),
        normalized.get("evidence_text", ""),
    )
    normalized["quality_ok"] = is_high_quality_firstpass(normalized)
    return normalized


def load_firstpass_map(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {
        record["id"]: normalize_firstpass_record(record)
        for record in read_jsonl(path)
    }


def load_seed_map(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {record["id"]: record for record in read_jsonl(path)}


def build_retrieval_store(firstpass_path: Path) -> dict[str, Any]:
    records = [normalize_firstpass_record(record) for record in read_jsonl(firstpass_path)]
    quality_records = [record for record in records if record["quality_ok"]]
    if not quality_records:
        raise ValueError(f"No quality first-pass records found in {firstpass_path}")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        strip_accents="unicode",
        max_features=50000,
    )
    matrix = vectorizer.fit_transform(build_retrieval_text(record) for record in quality_records)

    indices_by_pool = {"correct": [], "wrong": []}
    indices_by_pool_category: dict[tuple[str, str], list[int]] = {}

    for index, record in enumerate(quality_records):
        pool_name = "correct" if record["is_correct"] else "wrong"
        indices_by_pool[pool_name].append(index)
        indices_by_pool_category.setdefault((pool_name, record["prompt_category"]), []).append(index)

    return {
        "records": quality_records,
        "vectorizer": vectorizer,
        "matrix": matrix,
        "indices_by_pool": indices_by_pool,
        "indices_by_pool_category": indices_by_pool_category,
        "counts": {
            "total_records": len(records),
            "quality_records": len(quality_records),
            "quality_correct": len(indices_by_pool["correct"]),
            "quality_wrong": len(indices_by_pool["wrong"]),
        },
    }


def retrieve_exemplars(
    sample_id: str,
    query_record: dict[str, Any],
    store: dict[str, Any],
    target_pool: str,
    top_k: int,
) -> tuple[list[dict[str, Any]], str]:
    prompt_category = query_record["prompt_category"]
    pool_name_used = f"{target_pool}::same_category"
    candidate_indices = list(store["indices_by_pool_category"].get((target_pool, prompt_category), []))
    if len(candidate_indices) < top_k:
        candidate_indices = list(store["indices_by_pool"].get(target_pool, []))
        pool_name_used = target_pool

    filtered_indices = [
        index
        for index in candidate_indices
        if store["records"][index]["id"] != sample_id
    ]
    if not filtered_indices:
        return [], pool_name_used

    query_vector = store["vectorizer"].transform([build_retrieval_text(query_record)])
    scores = cosine_similarity(query_vector, store["matrix"][filtered_indices]).ravel()
    ranked_offsets = scores.argsort()[::-1][: min(top_k, len(filtered_indices))]

    exemplars: list[dict[str, Any]] = []
    for offset in ranked_offsets:
        index = filtered_indices[int(offset)]
        exemplar = dict(store["records"][index])
        exemplar["retrieval_score"] = float(scores[int(offset)])
        exemplars.append(exemplar)
    return exemplars, pool_name_used


def opposite_label(label: str) -> str:
    gold = label.strip().upper()
    if gold == "SUPPORTS":
        return "REFUTES"
    if gold == "REFUTES":
        return "SUPPORTS"
    raise ValueError(f"Unsupported label: {label}")


def build_seed_fallback_record(seed_record: dict[str, Any], reason: str) -> dict[str, Any]:
    gold_label = str(seed_record["label"]).strip().upper()
    return {
        "id": seed_record["id"],
        "claim": seed_record["claim"],
        "label": gold_label,
        "evidence_text": seed_record["evidence_text"],
        "positive_rationale": seed_record["positive_rationale"],
        "negative_rationale": seed_record["negative_contradiction"],
        "negative_label": opposite_label(gold_label),
        "negative_mode": "seed_contradiction_fallback",
        "pairs": [["positive_rationale", "negative_rationale"]],
        "generation_strategy": "self_error_retrieval_binary_v1_seed_fallback",
        "fallback_reason": reason,
    }


def build_output_record(
    sample: dict[str, Any],
    firstpass_record: dict[str, Any],
    positive_rationale: str,
    positive_source: str,
    negative_rationale: str,
    negative_label: str,
    negative_source: str,
    retrieval_pool_name: str,
    exemplars: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "id": sample["id"],
        "claim": sample["claim"],
        "label": str(sample["label"]).strip().upper(),
        "evidence_text": sample["evidence_text"],
        "positive_rationale": positive_rationale.strip(),
        "negative_rationale": negative_rationale.strip(),
        "negative_label": negative_label.strip().upper(),
        "negative_mode": "self_error_retrieval_binary",
        "pairs": [["positive_rationale", "negative_rationale"]],
        "generation_strategy": "self_error_retrieval_binary_v1",
        "firstpass_predicted_label": firstpass_record["predicted_label"],
        "firstpass_is_correct": bool(firstpass_record["is_correct"]),
        "firstpass_quality_ok": bool(firstpass_record["quality_ok"]),
        "firstpass_fact_anchor": firstpass_record["fact_anchor"],
        "firstpass_rationale": firstpass_record["rationale"],
        "prompt_category": firstpass_record["prompt_category"],
        "positive_source": positive_source,
        "negative_source": negative_source,
        "retrieval_pool_name": retrieval_pool_name,
        "retrieval_exemplar_ids": [item["id"] for item in exemplars],
        "retrieval_exemplar_scores": [round(float(item["retrieval_score"]), 6) for item in exemplars],
    }


def generate_for_split(
    split_name: str,
    input_path: Path,
    output_path: Path,
    raw_dir: Path,
    firstpass_records: dict[str, dict[str, Any]],
    seed_records: dict[str, dict[str, Any]],
    retrieval_store: dict[str, Any],
    generator,
    args: argparse.Namespace,
) -> dict[str, int]:
    existing_ids = set() if args.overwrite else load_existing_ids(output_path)
    stats = {
        "seen": 0,
        "processed": 0,
        "skipped_existing": 0,
        "seed_fallback": 0,
        "missing_firstpass": 0,
        "low_quality_firstpass": 0,
        "empty_retrieval": 0,
        "generation_failures": 0,
        "missing_seed": 0,
        "natural_correct_kept": 0,
        "natural_wrong_kept": 0,
        "generated_positive": 0,
        "generated_negative": 0,
    }

    if args.overwrite and output_path.exists():
        output_path.unlink()

    for index, sample in enumerate(iter_jsonl(input_path), start=1):
        if args.max_samples is not None and stats["seen"] >= args.max_samples:
            break

        stats["seen"] += 1
        sample_id = sample["id"]
        if sample_id in existing_ids:
            stats["skipped_existing"] += 1
            continue

        firstpass_record = firstpass_records.get(sample_id)
        seed_record = seed_records.get(sample_id)
        if firstpass_record is None:
            if seed_record is None:
                stats["missing_seed"] += 1
                stats["missing_firstpass"] += 1
                continue
            append_jsonl(output_path, build_seed_fallback_record(seed_record, "missing_firstpass"))
            stats["seed_fallback"] += 1
            stats["missing_firstpass"] += 1
            continue

        if not firstpass_record["quality_ok"]:
            if seed_record is None:
                stats["missing_seed"] += 1
                stats["low_quality_firstpass"] += 1
                continue
            append_jsonl(output_path, build_seed_fallback_record(seed_record, "low_quality_firstpass"))
            stats["seed_fallback"] += 1
            stats["low_quality_firstpass"] += 1
            continue

        target_pool = "wrong" if firstpass_record["is_correct"] else "correct"
        exemplars, retrieval_pool_name = retrieve_exemplars(
            sample_id=sample_id,
            query_record=firstpass_record,
            store=retrieval_store,
            target_pool=target_pool,
            top_k=args.top_k,
        )
        if not exemplars:
            if seed_record is None:
                stats["missing_seed"] += 1
                stats["empty_retrieval"] += 1
                continue
            append_jsonl(output_path, build_seed_fallback_record(seed_record, "empty_retrieval"))
            stats["seed_fallback"] += 1
            stats["empty_retrieval"] += 1
            continue

        try:
            if firstpass_record["is_correct"]:
                negative_payload, raw_payload = run_stage(
                    stage_name="self_error_negative",
                    generator=generator,
                    args=args,
                    sample=sample,
                    builder=build_averitec_self_error_negative_prompt,
                    required_keys=["mistaken_anchor", "rationale"],
                    firstpass_record=firstpass_record,
                    exemplars=exemplars,
                    retrieval_pool_name=retrieval_pool_name,
                )
                output_record = build_output_record(
                    sample=sample,
                    firstpass_record=firstpass_record,
                    positive_rationale=firstpass_record["rationale"],
                    positive_source="firstpass_correct",
                    negative_rationale=negative_payload["rationale"],
                    negative_label=opposite_label(sample["label"]),
                    negative_source="retrieved_wrong_examples",
                    retrieval_pool_name=retrieval_pool_name,
                    exemplars=exemplars,
                )
                stats["natural_correct_kept"] += 1
                stats["generated_negative"] += 1
            else:
                positive_payload, raw_payload = run_stage(
                    stage_name="self_error_positive",
                    generator=generator,
                    args=args,
                    sample=sample,
                    builder=build_averitec_self_error_positive_prompt,
                    required_keys=["fact_anchor", "rationale"],
                    firstpass_record=firstpass_record,
                    exemplars=exemplars,
                    retrieval_pool_name=retrieval_pool_name,
                )
                output_record = build_output_record(
                    sample=sample,
                    firstpass_record=firstpass_record,
                    positive_rationale=positive_payload["rationale"],
                    positive_source="retrieved_correct_examples",
                    negative_rationale=firstpass_record["rationale"],
                    negative_label=firstpass_record["predicted_label"],
                    negative_source="firstpass_wrong",
                    retrieval_pool_name=retrieval_pool_name,
                    exemplars=exemplars,
                )
                stats["natural_wrong_kept"] += 1
                stats["generated_positive"] += 1

            save_raw_response(
                raw_dir,
                sample_id,
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "backend": args.backend,
                    "model": args.model,
                    "generation_strategy": "self_error_retrieval_binary_v1",
                    "stage": raw_payload,
                    "firstpass_record": firstpass_record,
                    "retrieved_exemplars": exemplars,
                },
            )
            append_jsonl(output_path, output_record)
            stats["processed"] += 1
            if stats["processed"] % max(args.log_every, 1) == 0 or stats["processed"] <= 3:
                logging.info(
                    "Split=%s sample=%s processed (%d)",
                    split_name,
                    sample_id,
                    index,
                )
        except Exception as exc:  # noqa: BLE001
            if seed_record is None:
                stats["missing_seed"] += 1
                stats["generation_failures"] += 1
                append_jsonl(
                    args.output_dir / "raw_responses" / "failures.jsonl",
                    {
                        "split": split_name,
                        "sample_id": sample_id,
                        "error": str(exc),
                        "claim": sample.get("claim", ""),
                        "retrieval_pool": retrieval_pool_name,
                        "exemplar_ids": [item["id"] for item in exemplars],
                    },
                )
                continue
            append_jsonl(
                args.output_dir / "raw_responses" / "failures.jsonl",
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "error": str(exc),
                    "claim": sample.get("claim", ""),
                    "retrieval_pool": retrieval_pool_name,
                    "exemplar_ids": [item["id"] for item in exemplars],
                },
            )
            append_jsonl(output_path, build_seed_fallback_record(seed_record, "generation_failure"))
            stats["seed_fallback"] += 1
            stats["generation_failures"] += 1
            logging.warning("Split=%s sample=%s fell back to seed pair: %s", split_name, sample_id, exc)

    logging.info(
        "Split=%s progress seen=%d processed=%d skipped=%d seed_fallback=%d",
        split_name,
        stats["seen"],
        stats["processed"],
        stats["skipped_existing"],
        stats["seed_fallback"],
    )
    return stats


def main() -> None:
    args = parse_args()
    configure_logging(args.output_dir)
    generator = build_generator(build_generator_args(args))

    retrieval_path = args.firstpass_dir / f"{args.retrieval_split}.jsonl"
    retrieval_store = build_retrieval_store(retrieval_path)

    summary = {
        "backend": args.backend,
        "model": args.model,
        "generation_strategy": "self_error_retrieval_binary_v1",
        "input_dir": str(args.input_dir),
        "firstpass_dir": str(args.firstpass_dir),
        "seed_dir": str(args.seed_dir),
        "retrieval_split": args.retrieval_split,
        "top_k": args.top_k,
        "retrieval_counts": retrieval_store["counts"],
        "retries": args.retries,
        "request_timeout": args.request_timeout,
        "max_output_tokens": args.max_output_tokens,
        "splits": {},
    }

    for split_name in args.splits:
        input_path = args.input_dir / f"{split_name}.jsonl"
        output_path = args.output_dir / f"{split_name}.jsonl"
        raw_dir = args.output_dir / "raw_responses" / split_name
        firstpass_records = load_firstpass_map(args.firstpass_dir / f"{split_name}.jsonl")
        seed_records = load_seed_map(args.seed_dir / f"{split_name}.jsonl")
        stats = generate_for_split(
            split_name=split_name,
            input_path=input_path,
            output_path=output_path,
            raw_dir=raw_dir,
            firstpass_records=firstpass_records,
            seed_records=seed_records,
            retrieval_store=retrieval_store,
            generator=generator,
            args=args,
        )
        summary["splits"][split_name] = stats

    save_json(args.output_dir / "generation_summary.json", summary)
    logging.info("Saved generation summary to %s", args.output_dir / "generation_summary.json")


if __name__ == "__main__":
    main()
