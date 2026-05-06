import argparse
import json
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_averitec_firstpass_multi_predictions import ensure_terminal_punctuation
from scripts.generate_averitec_firstpass_multi_predictions import normalize_binary_label
from scripts.generate_averitec_firstpass_multi_predictions import normalize_text
from scripts.generate_averitec_firstpass_multi_predictions import validate_candidate
from scripts.generate_rationales_decoupled import parse_json_payload
from src.data.verifier_dataset import pack_verifier_input
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "averitec_firstpass_multi_v3_api7b_full_binary_official"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "verifier_dataset_averitec_firstpass_multi_v3_grounded_candidate"
VISIBLE_UNGROUNDED_REASONS = [
    "evidence_meta_language",
    "sentence2_copies_fact",
    "sentence2_repeats_sentence1",
    "uncertainty_language",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a groundedness-aware verifier dataset from AVeriTeC multi_v3 accepted and rejected attempts."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-ungrounded-per-sample", type=int, default=2)
    return parser.parse_args()


def build_instance_id(sample_id: str, source_name: str) -> str:
    return f"{sample_id}::{source_name}"


def accepted_record_to_classification(sample: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    gold_label = str(sample["label"]).strip().upper()
    predicted_label = str(candidate["predicted_label"]).strip().upper()
    is_correct = bool(candidate["is_correct"])
    target = 1 if is_correct else 0
    source_name = f"candidate_{int(candidate['candidate_index'])}"
    return {
        "instance_id": build_instance_id(sample["id"], source_name),
        "sample_id": sample["id"],
        "claim": sample["claim"],
        "label": predicted_label,
        "gold_label": gold_label,
        "evidence_text": sample["evidence_text"],
        "rationale": str(candidate["rationale"]).strip(),
        "rationale_field": source_name,
        "target": target,
        "quality_target": target,
        "verdict_correct": 1 if is_correct else 0,
        "grounded": 1 if is_correct else None,
        "negative_mode": None if is_correct else "verdict_wrong",
        "source_kind": "accepted_correct" if is_correct else "accepted_wrong",
        "candidate_index": int(candidate["candidate_index"]),
        "attempt_index": candidate.get("attempt_index"),
        "view_name": candidate.get("view_name"),
        "prompt_category": candidate.get("prompt_category"),
        "packed_input": pack_verifier_input(
            claim=sample["claim"],
            evidence_text=sample["evidence_text"],
            label=predicted_label,
            rationale=str(candidate["rationale"]).strip(),
            input_mode="full",
        ),
    }


def parse_rejected_payload(raw_attempt: dict[str, Any]) -> tuple[dict[str, str] | None, str | None]:
    stage = raw_attempt.get("stage", {})
    response = stage.get("response", {})
    try:
        content = response["choices"][0]["message"]["content"]
    except Exception:
        return None, None

    try:
        payload = parse_json_payload(
            text=content,
            required_keys=["predicted_label", "fact_anchor", "fact_sentence", "verdict_sentence"],
        )
    except Exception:
        return None, None

    _, reject_reason = validate_candidate(payload)
    if reject_reason is None:
        return None, None
    return payload, reject_reason


def build_ungrounded_record(
    sample: dict[str, Any],
    raw_attempt: dict[str, Any],
    payload: dict[str, str],
    reject_reason: str,
) -> dict[str, Any]:
    predicted_label = normalize_binary_label(payload["predicted_label"])
    attempt_index = int(raw_attempt["attempt_index"])
    fact_sentence = ensure_terminal_punctuation(str(payload["fact_sentence"]).strip())
    verdict_sentence = ensure_terminal_punctuation(str(payload["verdict_sentence"]).strip())
    rationale = f"{fact_sentence} {verdict_sentence}".strip()
    source_name = f"ungrounded_attempt_{attempt_index}"
    return {
        "instance_id": build_instance_id(sample["id"], source_name),
        "sample_id": sample["id"],
        "claim": sample["claim"],
        "label": predicted_label,
        "gold_label": str(sample["label"]).strip().upper(),
        "evidence_text": sample["evidence_text"],
        "rationale": rationale,
        "rationale_field": source_name,
        "target": 0,
        "quality_target": 0,
        "verdict_correct": 1,
        "grounded": 0,
        "negative_mode": "ungrounded",
        "source_kind": "rejected_ungrounded",
        "reject_reason": reject_reason,
        "attempt_index": attempt_index,
        "view_name": raw_attempt.get("stage", {}).get("view_name"),
        "prompt_category": raw_attempt.get("stage", {}).get("prompt_category"),
        "packed_input": pack_verifier_input(
            claim=sample["claim"],
            evidence_text=sample["evidence_text"],
            label=predicted_label,
            rationale=rationale,
            input_mode="full",
        ),
    }


def load_raw_attempt_map(raw_dir: Path) -> dict[str, list[dict[str, Any]]]:
    attempts_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in raw_dir.glob("*.json"):
        raw_attempt = json.loads(path.read_text(encoding="utf-8"))
        attempts_by_sample[str(raw_attempt["sample_id"])].append(raw_attempt)
    for sample_id in attempts_by_sample:
        attempts_by_sample[sample_id].sort(key=lambda item: int(item["attempt_index"]))
    return attempts_by_sample


def select_ungrounded_rejects(
    sample: dict[str, Any],
    raw_attempts: list[dict[str, Any]],
    accepted_attempts: set[int],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    gold_label = str(sample["label"]).strip().upper()
    selected: list[dict[str, Any]] = []
    seen_rationales: set[str] = {
        normalize_text(str(candidate["rationale"]).strip())
        for candidate in sample.get("candidates", [])
    }
    reason_priority = {reason: index for index, reason in enumerate(VISIBLE_UNGROUNDED_REASONS)}

    pool: list[tuple[tuple[int, int], dict[str, Any]]] = []
    for raw_attempt in raw_attempts:
        attempt_index = int(raw_attempt["attempt_index"])
        if attempt_index in accepted_attempts:
            continue

        payload, reject_reason = parse_rejected_payload(raw_attempt)
        if payload is None or reject_reason not in reason_priority:
            continue

        try:
            predicted_label = normalize_binary_label(payload["predicted_label"])
        except Exception:
            continue
        if predicted_label != gold_label:
            continue

        fact_sentence = ensure_terminal_punctuation(str(payload["fact_sentence"]).strip())
        verdict_sentence = ensure_terminal_punctuation(str(payload["verdict_sentence"]).strip())
        rationale = f"{fact_sentence} {verdict_sentence}".strip()
        rationale_key = normalize_text(rationale)
        if rationale_key in seen_rationales:
            continue

        pool.append(
            (
                (reason_priority[reject_reason], attempt_index),
                {
                    "raw_attempt": raw_attempt,
                    "payload": payload,
                    "reject_reason": reject_reason,
                    "rationale_key": rationale_key,
                },
            )
        )

    pool.sort(key=lambda item: item[0])

    for _, item in pool:
        if len(selected) >= args.max_ungrounded_per_sample:
            break
        rationale_key = item["rationale_key"]
        if rationale_key in seen_rationales:
            continue
        seen_rationales.add(rationale_key)
        selected.append(
            build_ungrounded_record(
                sample=sample,
                raw_attempt=item["raw_attempt"],
                payload=item["payload"],
                reject_reason=item["reject_reason"],
            )
        )
    return selected


def expand_pair_records(
    sample: dict[str, Any],
    accepted_records: list[dict[str, Any]],
    ungrounded_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    positives = [record for record in accepted_records if int(record["target"]) == 1]
    verdict_wrong = [
        record
        for record in accepted_records
        if int(record["target"]) == 0 and record.get("negative_mode") == "verdict_wrong"
    ]
    negatives = verdict_wrong + ungrounded_records
    pairs: list[dict[str, Any]] = []
    for positive in positives:
        for negative in negatives:
            pairs.append(
                {
                    "pair_id": f"{positive['instance_id']}__{negative['instance_id']}",
                    "sample_id": sample["id"],
                    "gold_label": str(sample["label"]).strip().upper(),
                    "negative_field": str(negative["rationale_field"]),
                    "negative_mode": negative.get("negative_mode"),
                    "reject_reason": negative.get("reject_reason"),
                    "positive_instance_id": positive["instance_id"],
                    "negative_instance_id": negative["instance_id"],
                }
            )
    return pairs


def main() -> None:
    args = parse_args()
    classification_dir = args.output_dir / "classification"
    pair_dir = args.output_dir / "pairs"
    classification_dir.mkdir(parents=True, exist_ok=True)
    pair_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "input_dir": str(args.input_dir),
        "schema": "multi_v3_grounded",
        "max_ungrounded_per_sample": args.max_ungrounded_per_sample,
        "visible_ungrounded_reasons": VISIBLE_UNGROUNDED_REASONS,
        "splits": {},
    }

    for split_name in ["train", "dev", "test"]:
        input_path = args.input_dir / f"{split_name}.jsonl"
        raw_dir = args.input_dir / "raw_responses" / split_name
        source_records = list(read_jsonl(input_path))
        raw_attempt_map = load_raw_attempt_map(raw_dir)

        classification_records: list[dict[str, Any]] = []
        pair_records: list[dict[str, Any]] = []
        target_counts: Counter[int] = Counter()
        source_kind_counts: Counter[str] = Counter()
        negative_mode_counts: Counter[str] = Counter()
        reject_reason_counts: Counter[str] = Counter()
        samples_with_pairs = 0
        samples_with_ungrounded = 0

        for sample in source_records:
            accepted_records = [
                accepted_record_to_classification(sample, candidate)
                for candidate in sample.get("candidates", [])
            ]
            accepted_attempts = {int(candidate["attempt_index"]) for candidate in sample.get("candidates", [])}
            ungrounded_records = select_ungrounded_rejects(
                sample=sample,
                raw_attempts=raw_attempt_map.get(str(sample["id"]), []),
                accepted_attempts=accepted_attempts,
                args=args,
            )
            sample_pair_records = expand_pair_records(sample, accepted_records, ungrounded_records)

            classification_records.extend(accepted_records)
            classification_records.extend(ungrounded_records)
            pair_records.extend(sample_pair_records)

            if ungrounded_records:
                samples_with_ungrounded += 1
            if sample_pair_records:
                samples_with_pairs += 1

            for record in accepted_records + ungrounded_records:
                target_counts[int(record["target"])] += 1
                source_kind_counts[str(record["source_kind"])] += 1
                if record.get("negative_mode") is not None:
                    negative_mode_counts[str(record["negative_mode"])] += 1
                if record.get("reject_reason") is not None:
                    reject_reason_counts[str(record["reject_reason"])] += 1

        write_jsonl(classification_dir / f"{split_name}.jsonl", classification_records)
        write_jsonl(pair_dir / f"{split_name}.jsonl", pair_records)

        summary["splits"][split_name] = {
            "source_samples": len(source_records),
            "classification_examples": len(classification_records),
            "pair_examples": len(pair_records),
            "classification_label_counts": dict(target_counts),
            "source_kind_counts": dict(source_kind_counts),
            "negative_mode_counts": dict(negative_mode_counts),
            "reject_reason_counts": dict(reject_reason_counts),
            "samples_with_pairs": samples_with_pairs,
            "samples_with_ungrounded": samples_with_ungrounded,
        }

    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved multi_v3 grounded verifier dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
