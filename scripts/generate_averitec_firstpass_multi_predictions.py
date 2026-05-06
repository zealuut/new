import argparse
import json
import logging
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any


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
from src.prompting.averitec_rationale_v1 import FIRSTPASS_MULTI_VIEW_SPECS
from src.prompting.averitec_rationale_v1 import build_averitec_multi_firstpass_prompt
from src.utils.io import save_json


DEFAULT_BACKEND = "api"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DEFAULT_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_base_averitec_full_binary_official"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "averitec_firstpass_multi_v3_api7b_full_binary_official"

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
ANCHOR_META_RE = re.compile(
    r"\b(the claim|this claim|the evidence|evidence says|evidence shows|the post|the article|the statement)\b",
    re.IGNORECASE,
)
ANCHOR_VERDICT_RE = re.compile(
    r"\b(matches|conflicts|refutes|refuted|supported|true|false|correct|incorrect)\b",
    re.IGNORECASE,
)
EVIDENCE_META_RE = re.compile(
    r"\b(the evidence|evidence shows|evidence states|evidence says|the article|the post)\b",
    re.IGNORECASE,
)
UNCERTAINTY_RE = re.compile(r"\b(maybe|perhaps|possibly|likely|unlikely|unclear|not sure|cannot tell|can't tell)\b", re.IGNORECASE)
SUPPORTS_PREFIX = "That matches the claim because"
REFUTES_PREFIX = "That conflicts with the claim because"
OVERLAP_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "be",
    "because",
    "been",
    "being",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "with",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate K valid unique first-pass AVeriTeC verdict+rationale candidates per sample."
    )
    parser.add_argument("--backend", choices=["api", "local"], default=DEFAULT_BACKEND)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-url", default=os.environ.get("RATIONALE_API_URL", DEFAULT_API_URL))
    parser.add_argument("--api-key", default=os.environ.get("RATIONALE_API_KEY"))
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-k", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=12)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.65)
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


def normalize_binary_label(value: str) -> str:
    normalized = value.strip().upper()
    direct_map = {
        "SUPPORTS": "SUPPORTS",
        "SUPPORT": "SUPPORTS",
        "SUPPORTED": "SUPPORTS",
        "MATCHES": "SUPPORTS",
        "REFUTES": "REFUTES",
        "REFUTE": "REFUTES",
        "REFUTED": "REFUTES",
        "CONFLICTS": "REFUTES",
        "INCORRECT": "REFUTES",
    }
    if normalized in direct_map:
        return direct_map[normalized]
    if "SUPPORT" in normalized or "MATCH" in normalized:
        return "SUPPORTS"
    if "REFUT" in normalized or "CONFLICT" in normalized or "INCORRECT" in normalized:
        return "REFUTES"
    raise ValueError(f"Unsupported predicted label: {value}")


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    return [part.strip() for part in SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def strip_reasoning_prefix(sentence: str) -> str:
    trimmed = sentence.strip()
    for prefix in [SUPPORTS_PREFIX, REFUTES_PREFIX]:
        if trimmed.startswith(prefix):
            return trimmed[len(prefix) :].strip(" ,.:;")
    return trimmed


def ensure_terminal_punctuation(text: str) -> str:
    trimmed = text.strip()
    if not trimmed:
        return trimmed
    if trimmed[-1] in ".!?":
        return trimmed
    return f"{trimmed}."


def content_overlap_ratio(left: str, right: str) -> float:
    left_tokens = {
        token for token in re.findall(r"\b\w+\b", normalize_text(left)) if token not in OVERLAP_STOPWORDS
    }
    right_tokens = {
        token for token in re.findall(r"\b\w+\b", normalize_text(right)) if token not in OVERLAP_STOPWORDS
    }
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / min(len(left_tokens), len(right_tokens))


def validate_candidate(payload: dict[str, str]) -> tuple[dict[str, str] | None, str | None]:
    try:
        predicted_label = normalize_binary_label(payload["predicted_label"])
    except Exception:
        return None, "invalid_label"

    fact_anchor = str(payload.get("fact_anchor", "")).strip()
    fact_sentence = ensure_terminal_punctuation(str(payload.get("fact_sentence", "")).strip())
    verdict_sentence = ensure_terminal_punctuation(str(payload.get("verdict_sentence", "")).strip())

    if not fact_anchor:
        return None, "empty_fact_anchor"
    if not fact_sentence:
        return None, "empty_fact_sentence"
    if not verdict_sentence:
        return None, "empty_verdict_sentence"
    if (
        "Q:" in fact_anchor
        or "A:" in fact_anchor
        or "Q:" in fact_sentence
        or "A:" in fact_sentence
        or "Q:" in verdict_sentence
        or "A:" in verdict_sentence
    ):
        return None, "qa_markers"
    if ANCHOR_META_RE.search(fact_anchor):
        return None, "fact_anchor_meta_language"
    if ANCHOR_VERDICT_RE.search(fact_anchor):
        return None, "fact_anchor_has_verdict_language"
    if UNCERTAINTY_RE.search(fact_sentence) or UNCERTAINTY_RE.search(verdict_sentence):
        return None, "uncertainty_language"
    if count_words(fact_anchor) > 28:
        return None, "fact_anchor_too_long"
    if count_words(fact_sentence) > 24:
        return None, "fact_sentence_too_long"
    if count_words(verdict_sentence) > 24:
        return None, "verdict_sentence_too_long"

    fact_sentences = split_sentences(fact_sentence)
    verdict_sentences = split_sentences(verdict_sentence)
    if len(fact_sentences) != 1:
        return None, "fact_sentence_not_single"
    if len(verdict_sentences) != 1:
        return None, "verdict_sentence_not_single"

    sentence1 = fact_sentences[0]
    sentence2 = verdict_sentences[0]
    normalized_sentences = [normalize_text(sentence1), normalize_text(sentence2)]
    if normalized_sentences[0] == normalized_sentences[1]:
        return None, "duplicate_sentences"
    if sentence1.startswith(SUPPORTS_PREFIX) or sentence1.startswith(REFUTES_PREFIX):
        return None, "sentence1_is_verdict"

    has_match = SUPPORTS_PREFIX in sentence2
    has_conflict = REFUTES_PREFIX in sentence2
    if has_match and has_conflict:
        return None, "mixed_prefixes"

    expected_prefix = SUPPORTS_PREFIX if predicted_label == "SUPPORTS" else REFUTES_PREFIX
    if not sentence2.startswith(expected_prefix):
        return None, "prefix_mismatch"

    second_core = normalize_text(strip_reasoning_prefix(sentence2))
    if EVIDENCE_META_RE.search(sentence1) or EVIDENCE_META_RE.search(second_core):
        return None, "evidence_meta_language"
    if second_core == normalize_text(sentence1):
        return None, "sentence2_repeats_sentence1"
    if content_overlap_ratio(sentence1, second_core) >= 0.8:
        return None, "sentence2_copies_fact"

    return {
        "predicted_label": predicted_label,
        "fact_anchor": fact_anchor,
        "fact_sentence": sentence1,
        "verdict_sentence": sentence2,
        "rationale": f"{sentence1} {sentence2}",
        "sentence1": sentence1,
        "sentence2": sentence2,
    }, None


def build_uniqueness_key(candidate: dict[str, str]) -> str:
    return " || ".join(
        [
            candidate["predicted_label"],
            normalize_text(candidate["sentence1"]),
            normalize_text(strip_reasoning_prefix(candidate["sentence2"])),
        ]
    )


def build_candidate_record(
    sample: dict[str, Any],
    validated: dict[str, str],
    prompt_meta: dict[str, Any],
    attempt_index: int,
    accepted_index: int,
) -> dict[str, Any]:
    gold_label = str(sample["label"]).strip().upper()
    predicted_label = validated["predicted_label"]
    return {
        "candidate_index": accepted_index,
        "attempt_index": attempt_index,
        "view_name": prompt_meta.get("view_name"),
        "prompt_category": prompt_meta.get("prompt_category", "unknown"),
        "predicted_label": predicted_label,
        "is_correct": predicted_label == gold_label,
        "fact_anchor": validated["fact_anchor"],
        "rationale": validated["rationale"],
    }


def build_sample_record(
    sample: dict[str, Any],
    candidates: list[dict[str, Any]],
    attempts_used: int,
    args: argparse.Namespace,
    discard_counts: Counter,
) -> dict[str, Any]:
    label_counts = Counter(candidate["predicted_label"] for candidate in candidates)
    distinct_labels = sorted(label_counts)
    normalized_anchor_to_labels: dict[str, set[str]] = {}
    for candidate in candidates:
        key = normalize_text(candidate["fact_anchor"])
        normalized_anchor_to_labels.setdefault(key, set()).add(candidate["predicted_label"])
    has_anchor_level_diversity = len(normalized_anchor_to_labels) > 1
    has_same_anchor_cross_label = any(len(labels) > 1 for labels in normalized_anchor_to_labels.values())
    disagreement_mode = "no_label_disagreement"
    if len(distinct_labels) > 1:
        disagreement_mode = "label_and_anchor_disagreement" if has_anchor_level_diversity else "label_only_disagreement"
    return {
        "id": sample["id"],
        "claim": sample["claim"],
        "label": str(sample["label"]).strip().upper(),
        "evidence_text": sample["evidence_text"],
        "generation_strategy": "firstpass_multi_v3",
        "target_k": args.target_k,
        "max_attempts": args.max_attempts,
        "attempts_used": attempts_used,
        "num_valid_outputs": len(candidates),
        "num_unique_labels": len(distinct_labels),
        "num_unique_fact_anchors": len(normalized_anchor_to_labels),
        "has_natural_disagreement": len(distinct_labels) > 1,
        "has_anchor_level_diversity": has_anchor_level_diversity,
        "has_same_anchor_cross_label": has_same_anchor_cross_label,
        "has_strong_natural_disagreement": disagreement_mode == "label_and_anchor_disagreement",
        "natural_disagreement_mode": disagreement_mode,
        "label_counts": dict(label_counts),
        "discard_reason_counts": dict(discard_counts),
        "candidates": candidates,
    }


def generate_for_split(
    split_name: str,
    input_path: Path,
    output_path: Path,
    raw_dir: Path,
    generator,
    args: argparse.Namespace,
) -> dict[str, Any]:
    existing_ids = set() if args.overwrite else load_existing_ids(output_path)
    stats: dict[str, Any] = {
        "seen": 0,
        "processed": 0,
        "skipped_existing": 0,
        "samples_reaching_target_k": 0,
        "samples_with_natural_disagreement": 0,
        "samples_with_strong_natural_disagreement": 0,
        "samples_with_anchor_level_disagreement": 0,
        "samples_with_label_only_disagreement": 0,
        "samples_with_zero_valid_outputs": 0,
        "total_attempts": 0,
        "total_valid_outputs": 0,
        "discard_reason_counts": Counter(),
    }

    if args.overwrite and output_path.exists():
        output_path.unlink()

    view_names = [item["name"] for item in FIRSTPASS_MULTI_VIEW_SPECS]

    for index, sample in enumerate(iter_jsonl(input_path), start=1):
        if args.max_samples is not None and stats["seen"] >= args.max_samples:
            break

        stats["seen"] += 1
        sample_id = sample["id"]
        if sample_id in existing_ids:
            stats["skipped_existing"] += 1
            continue

        candidates: list[dict[str, Any]] = []
        uniqueness_keys: set[str] = set()
        discard_counts: Counter = Counter()
        attempts_used = 0

        while len(candidates) < args.target_k and attempts_used < args.max_attempts:
            attempts_used += 1
            view_name = view_names[(attempts_used - 1) % len(view_names)]
            try:
                result, raw_payload = run_stage(
                    stage_name="firstpass_multi",
                    generator=generator,
                    args=args,
                    sample=sample,
                    builder=build_averitec_multi_firstpass_prompt,
                    required_keys=["predicted_label", "fact_anchor", "fact_sentence", "verdict_sentence"],
                    view_name=view_name,
                    attempt_index=attempts_used,
                )
            except Exception as exc:  # noqa: BLE001
                discard_counts["generation_failure"] += 1
                append_jsonl(
                    args.output_dir / "raw_responses" / "failures.jsonl",
                    {
                        "split": split_name,
                        "sample_id": sample_id,
                        "attempt_index": attempts_used,
                        "view_name": view_name,
                        "error": str(exc),
                        "claim": sample.get("claim", ""),
                    },
                )
                continue

            save_raw_response(
                raw_dir,
                f"{sample_id}::attempt_{attempts_used}",
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "attempt_index": attempts_used,
                    "backend": args.backend,
                    "model": args.model,
                    "generation_strategy": "firstpass_multi_v3",
                    "stage": raw_payload,
                },
            )

            validated, reject_reason = validate_candidate(result)
            if validated is None:
                discard_counts[reject_reason or "invalid_candidate"] += 1
                continue

            uniqueness_key = build_uniqueness_key(validated)
            if uniqueness_key in uniqueness_keys:
                discard_counts["duplicate_output"] += 1
                continue

            uniqueness_keys.add(uniqueness_key)
            candidates.append(
                build_candidate_record(
                    sample=sample,
                    validated=validated,
                    prompt_meta=raw_payload,
                    attempt_index=attempts_used,
                    accepted_index=len(candidates),
                )
            )

        record = build_sample_record(
            sample=sample,
            candidates=candidates,
            attempts_used=attempts_used,
            args=args,
            discard_counts=discard_counts,
        )
        append_jsonl(output_path, record)

        stats["processed"] += 1
        stats["total_attempts"] += attempts_used
        stats["total_valid_outputs"] += len(candidates)
        stats["discard_reason_counts"].update(discard_counts)
        if len(candidates) >= args.target_k:
            stats["samples_reaching_target_k"] += 1
        if record["has_natural_disagreement"]:
            stats["samples_with_natural_disagreement"] += 1
        if record["has_strong_natural_disagreement"]:
            stats["samples_with_strong_natural_disagreement"] += 1
        if record["natural_disagreement_mode"] == "label_and_anchor_disagreement":
            stats["samples_with_anchor_level_disagreement"] += 1
        if record["natural_disagreement_mode"] == "label_only_disagreement":
            stats["samples_with_label_only_disagreement"] += 1
        if not candidates:
            stats["samples_with_zero_valid_outputs"] += 1

        if stats["processed"] % max(args.log_every, 1) == 0 or stats["processed"] <= 3:
            logging.info(
                "Split=%s sample=%s valid=%d attempts=%d disagreement=%s mode=%s processed (%d)",
                split_name,
                sample_id,
                len(candidates),
                attempts_used,
                record["has_natural_disagreement"],
                record["natural_disagreement_mode"],
                index,
            )

    stats["discard_reason_counts"] = dict(stats["discard_reason_counts"])
    logging.info(
        "Split=%s progress seen=%d processed=%d target_k=%d disagreement=%d anchor_disagreement=%d avg_valid=%.3f avg_attempts=%.3f",
        split_name,
        stats["seen"],
        stats["processed"],
        stats["samples_reaching_target_k"],
        stats["samples_with_natural_disagreement"],
        stats["samples_with_anchor_level_disagreement"],
        stats["total_valid_outputs"] / max(stats["processed"], 1),
        stats["total_attempts"] / max(stats["processed"], 1),
    )
    return stats


def main() -> None:
    args = parse_args()
    if args.overwrite and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    configure_logging(args.output_dir)
    generator = build_generator(build_generator_args(args))

    summary = {
        "backend": args.backend,
        "model": args.model,
        "generation_strategy": "firstpass_multi_v3",
        "target_k": args.target_k,
        "max_attempts": args.max_attempts,
        "retries": args.retries,
        "temperature": args.temperature,
        "request_timeout": args.request_timeout,
        "max_output_tokens": args.max_output_tokens,
        "view_names": [item["name"] for item in FIRSTPASS_MULTI_VIEW_SPECS],
        "splits": {},
    }

    for split_name in args.splits:
        input_path = args.input_dir / f"{split_name}.jsonl"
        output_path = args.output_dir / f"{split_name}.jsonl"
        raw_dir = args.output_dir / "raw_responses" / split_name
        stats = generate_for_split(
            split_name=split_name,
            input_path=input_path,
            output_path=output_path,
            raw_dir=raw_dir,
            generator=generator,
            args=args,
        )
        summary["splits"][split_name] = stats

    save_json(args.output_dir / "generation_summary.json", summary)
    logging.info("Saved generation summary to %s", args.output_dir / "generation_summary.json")


if __name__ == "__main__":
    main()
