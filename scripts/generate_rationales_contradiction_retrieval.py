import argparse
import logging
import os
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
from src.prompting.averitec_rationale_v1 import build_averitec_contradiction_retrieval_prompt
from src.prompting.averitec_rationale_v1 import infer_averitec_prompt_category
from src.utils.io import read_jsonl
from src.utils.io import save_json


DEFAULT_BACKEND = "api"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DEFAULT_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_SEED_DIR = REPO_ROOT / "data" / "processed_rationales_averitec_decoupled_v1_api7b"
DEFAULT_FIRSTPASS_DIR = REPO_ROOT / "data" / "averitec_firstpass_v1_api7b"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_rationales_averitec_contradiction_retrieval_v1_api7b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replace only the AVeriTeC contradiction hard negatives using retrieval-guided prompting."
    )
    parser.add_argument("--backend", choices=["api", "local"], default=DEFAULT_BACKEND)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-url", default=os.environ.get("RATIONALE_API_URL", DEFAULT_API_URL))
    parser.add_argument("--api-key", default=os.environ.get("RATIONALE_API_KEY"))
    parser.add_argument("--seed-dir", type=Path, default=DEFAULT_SEED_DIR)
    parser.add_argument("--firstpass-dir", type=Path, default=DEFAULT_FIRSTPASS_DIR)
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
    return normalized


def build_retrieval_store(firstpass_path: Path) -> dict[str, Any]:
    records = [normalize_firstpass_record(record) for record in read_jsonl(firstpass_path)]
    if not records:
        raise ValueError(f"No first-pass records found in {firstpass_path}")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        strip_accents="unicode",
        max_features=50000,
    )
    matrix = vectorizer.fit_transform(build_retrieval_text(record) for record in records)

    indices_by_pool = {
        "correct": [],
        "wrong": [],
        "all": list(range(len(records))),
    }
    indices_by_pool_category: dict[tuple[str, str], list[int]] = {}

    for index, record in enumerate(records):
        pool_name = "correct" if record["is_correct"] else "wrong"
        indices_by_pool[pool_name].append(index)
        indices_by_pool_category.setdefault((pool_name, record["prompt_category"]), []).append(index)

    return {
        "records": records,
        "vectorizer": vectorizer,
        "matrix": matrix,
        "indices_by_pool": indices_by_pool,
        "indices_by_pool_category": indices_by_pool_category,
        "counts": Counter("correct" if record["is_correct"] else "wrong" for record in records),
    }


def retrieve_exemplars(
    sample_id: str,
    query_record: dict[str, Any],
    store: dict[str, Any],
    top_k: int,
) -> tuple[list[dict[str, Any]], str]:
    target_pool = "wrong" if query_record["is_correct"] else "correct"
    prompt_category = query_record["prompt_category"]
    pool_name_used = f"{target_pool}::same_category"
    candidate_indices = list(store["indices_by_pool_category"].get((target_pool, prompt_category), []))

    if len(candidate_indices) < top_k:
        candidate_indices = list(store["indices_by_pool"].get(target_pool, []))
        pool_name_used = target_pool
    if len(candidate_indices) < top_k:
        candidate_indices = list(store["indices_by_pool"]["all"])
        pool_name_used = "all"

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


def build_updated_record(
    seed_record: dict[str, Any],
    contradiction: dict[str, str],
    firstpass_record: dict[str, Any],
    exemplars: list[dict[str, Any]],
    retrieval_pool_name: str,
) -> dict[str, Any]:
    updated = dict(seed_record)
    updated["original_negative_contradiction"] = seed_record.get("negative_contradiction", "")
    updated["negative_contradiction"] = contradiction["rationale"].strip()
    updated["altered_fact"] = contradiction["altered_fact"].strip()
    updated["generation_strategy"] = "decoupled_v1_contradiction_retrieval_v1"
    updated["firstpass_predicted_label"] = firstpass_record["predicted_label"]
    updated["firstpass_is_correct"] = bool(firstpass_record["is_correct"])
    updated["firstpass_fact_anchor"] = firstpass_record["fact_anchor"]
    updated["firstpass_rationale"] = firstpass_record["rationale"]
    updated["contradiction_retrieval_pool"] = retrieval_pool_name
    updated["contradiction_retrieval_exemplar_ids"] = [item["id"] for item in exemplars]
    updated["contradiction_retrieval_exemplar_scores"] = [
        round(float(item["retrieval_score"]), 6) for item in exemplars
    ]
    updated["prompt_category"] = firstpass_record["prompt_category"]
    return updated


def build_seed_fallback_record(seed_record: dict[str, Any], reason: str) -> dict[str, Any]:
    fallback = dict(seed_record)
    fallback["original_negative_contradiction"] = seed_record.get("negative_contradiction", "")
    fallback["generation_strategy"] = "decoupled_v1_contradiction_retrieval_v1_seed_fallback"
    fallback["contradiction_fallback_reason"] = reason
    return fallback


def load_firstpass_map(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {
        record["id"]: normalize_firstpass_record(record)
        for record in read_jsonl(path)
    }


def generate_for_split(
    split_name: str,
    seed_path: Path,
    output_path: Path,
    raw_dir: Path,
    firstpass_records: dict[str, dict[str, Any]],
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
        "empty_retrieval": 0,
        "generation_failures": 0,
    }

    if args.overwrite and output_path.exists():
        output_path.unlink()

    for index, sample in enumerate(iter_jsonl(seed_path), start=1):
        if args.max_samples is not None and stats["seen"] >= args.max_samples:
            break

        stats["seen"] += 1
        sample_id = sample["id"]
        if sample_id in existing_ids:
            stats["skipped_existing"] += 1
            continue

        firstpass_record = firstpass_records.get(sample_id)
        if firstpass_record is None:
            append_jsonl(output_path, build_seed_fallback_record(sample, "missing_firstpass"))
            stats["seed_fallback"] += 1
            stats["missing_firstpass"] += 1
            continue

        exemplars, retrieval_pool_name = retrieve_exemplars(
            sample_id=sample_id,
            query_record=firstpass_record,
            store=retrieval_store,
            top_k=args.top_k,
        )
        if not exemplars:
            append_jsonl(output_path, build_seed_fallback_record(sample, "empty_retrieval"))
            stats["seed_fallback"] += 1
            stats["empty_retrieval"] += 1
            continue

        fact_anchor = str(sample.get("fact_anchor") or firstpass_record.get("fact_anchor", "")).strip()
        if not fact_anchor:
            append_jsonl(output_path, build_seed_fallback_record(sample, "missing_fact_anchor"))
            stats["seed_fallback"] += 1
            continue

        try:
            contradiction, raw_payload = run_stage(
                stage_name="negative_contradiction_retrieval",
                generator=generator,
                args=args,
                sample=sample,
                builder=build_averitec_contradiction_retrieval_prompt,
                required_keys=["altered_fact", "rationale"],
                fact_anchor=fact_anchor,
                positive_rationale=str(sample["positive_rationale"]).strip(),
                firstpass_record=firstpass_record,
                exemplars=exemplars,
                retrieval_pool_name=retrieval_pool_name,
            )
            updated_record = build_updated_record(
                seed_record=sample,
                contradiction=contradiction,
                firstpass_record=firstpass_record,
                exemplars=exemplars,
                retrieval_pool_name=retrieval_pool_name,
            )
            save_raw_response(
                raw_dir,
                sample_id,
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "backend": args.backend,
                    "model": args.model,
                    "generation_strategy": "decoupled_v1_contradiction_retrieval_v1",
                    "stage": raw_payload,
                    "firstpass_record": firstpass_record,
                    "retrieved_exemplars": exemplars,
                },
            )
            append_jsonl(output_path, updated_record)
            stats["processed"] += 1
            if stats["processed"] % max(args.log_every, 1) == 0 or stats["processed"] <= 3:
                logging.info(
                    "Split=%s sample=%s processed (%d)",
                    split_name,
                    sample_id,
                    index,
                )
        except Exception as exc:  # noqa: BLE001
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
            append_jsonl(output_path, build_seed_fallback_record(sample, "generation_failure"))
            stats["seed_fallback"] += 1
            stats["generation_failures"] += 1
            logging.warning("Split=%s sample=%s fell back to seed contradiction: %s", split_name, sample_id, exc)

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
        "generation_strategy": "decoupled_v1_contradiction_retrieval_v1",
        "seed_dir": str(args.seed_dir),
        "firstpass_dir": str(args.firstpass_dir),
        "retrieval_split": args.retrieval_split,
        "top_k": args.top_k,
        "retrieval_pool_counts": dict(retrieval_store["counts"]),
        "retries": args.retries,
        "request_timeout": args.request_timeout,
        "max_output_tokens": args.max_output_tokens,
        "splits": {},
    }

    for split_name in args.splits:
        seed_path = args.seed_dir / f"{split_name}.jsonl"
        output_path = args.output_dir / f"{split_name}.jsonl"
        raw_dir = args.output_dir / "raw_responses" / split_name
        firstpass_records = load_firstpass_map(args.firstpass_dir / f"{split_name}.jsonl")
        stats = generate_for_split(
            split_name=split_name,
            seed_path=seed_path,
            output_path=output_path,
            raw_dir=raw_dir,
            firstpass_records=firstpass_records,
            retrieval_store=retrieval_store,
            generator=generator,
            args=args,
        )
        summary["splits"][split_name] = stats

    save_json(args.output_dir / "generation_summary.json", summary)
    logging.info("Saved generation summary to %s", args.output_dir / "generation_summary.json")


if __name__ == "__main__":
    main()
