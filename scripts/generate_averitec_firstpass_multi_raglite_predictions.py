import argparse
import logging
import os
import shutil
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.averitec_generation_variants import with_selected_evidence
from scripts.generate_averitec_firstpass_multi_predictions import build_candidate_record
from scripts.generate_averitec_firstpass_multi_predictions import build_sample_record
from scripts.generate_averitec_firstpass_multi_predictions import build_uniqueness_key
from scripts.generate_averitec_firstpass_multi_predictions import validate_candidate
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
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "averitec_firstpass_multi_raglite_v1_api7b_full_binary_official"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate K valid unique first-pass AVeriTeC candidates with claim-aware evidence selection.")
    parser.add_argument("--backend", choices=["api", "local"], default=DEFAULT_BACKEND)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-url", default=os.environ.get("RATIONALE_API_URL", DEFAULT_API_URL))
    parser.add_argument("--api-key", default=os.environ.get("RATIONALE_API_KEY"))
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-k", type=int, default=6)
    parser.add_argument("--max-attempts", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--request-timeout", type=int, default=120)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--max-evidence-units", type=int, default=4)
    parser.add_argument("--max-evidence-chars", type=int, default=1800)
    parser.add_argument("--splits", nargs="+", choices=["train", "dev", "test"], default=["train", "dev", "test"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args()


def generate_for_split(
    split_name: str,
    input_path: Path,
    output_path: Path,
    raw_dir: Path,
    generator,
    args: argparse.Namespace,
) -> dict[str, object]:
    existing_ids = set() if args.overwrite else load_existing_ids(output_path)
    stats: dict[str, object] = {
        "seen": 0,
        "processed": 0,
        "skipped_existing": 0,
        "samples_reaching_target_k": 0,
        "samples_with_natural_disagreement": 0,
        "samples_with_strong_natural_disagreement": 0,
        "samples_with_zero_valid_outputs": 0,
        "total_attempts": 0,
        "total_valid_outputs": 0,
        "discard_reason_counts": Counter(),
    }

    if args.overwrite and output_path.exists():
        output_path.unlink()

    view_names = [item["name"] for item in FIRSTPASS_MULTI_VIEW_SPECS]

    for index, sample in enumerate(iter_jsonl(input_path), start=1):
        if args.max_samples is not None and int(stats["seen"]) >= args.max_samples:
            break

        stats["seen"] = int(stats["seen"]) + 1
        sample_id = sample["id"]
        if sample_id in existing_ids:
            stats["skipped_existing"] = int(stats["skipped_existing"]) + 1
            continue

        prompt_sample, selected_units = with_selected_evidence(
            sample,
            max_units=args.max_evidence_units,
            max_chars=args.max_evidence_chars,
        )
        candidates = []
        uniqueness_keys = set()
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
                    sample=prompt_sample,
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
                        "generation_strategy": "firstpass_multi_raglite_v1",
                        "error": str(exc),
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
                    "generation_strategy": "firstpass_multi_raglite_v1",
                    "selected_evidence_text": prompt_sample["evidence_text"],
                    "selected_evidence_units": selected_units,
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
        record["generation_strategy"] = "firstpass_multi_raglite_v1"
        record["selected_evidence_text"] = prompt_sample["evidence_text"]
        record["selected_evidence_unit_count"] = len(selected_units)
        append_jsonl(output_path, record)

        stats["processed"] = int(stats["processed"]) + 1
        stats["total_attempts"] = int(stats["total_attempts"]) + attempts_used
        stats["total_valid_outputs"] = int(stats["total_valid_outputs"]) + len(candidates)
        stats["discard_reason_counts"].update(discard_counts)
        if len(candidates) >= args.target_k:
            stats["samples_reaching_target_k"] = int(stats["samples_reaching_target_k"]) + 1
        if record["has_natural_disagreement"]:
            stats["samples_with_natural_disagreement"] = int(stats["samples_with_natural_disagreement"]) + 1
        if record["has_strong_natural_disagreement"]:
            stats["samples_with_strong_natural_disagreement"] = int(stats["samples_with_strong_natural_disagreement"]) + 1
        if not candidates:
            stats["samples_with_zero_valid_outputs"] = int(stats["samples_with_zero_valid_outputs"]) + 1

        if int(stats["processed"]) % max(args.log_every, 1) == 0 or int(stats["processed"]) <= 3:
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
        "Split=%s progress seen=%d processed=%d target_k=%d disagreement=%d strong=%d avg_valid=%.3f avg_attempts=%.3f",
        split_name,
        stats["seen"],
        stats["processed"],
        stats["samples_reaching_target_k"],
        stats["samples_with_natural_disagreement"],
        stats["samples_with_strong_natural_disagreement"],
        int(stats["total_valid_outputs"]) / max(int(stats["processed"]), 1),
        int(stats["total_attempts"]) / max(int(stats["processed"]), 1),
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
        "generation_strategy": "firstpass_multi_raglite_v1",
        "target_k": args.target_k,
        "max_attempts": args.max_attempts,
        "max_evidence_units": args.max_evidence_units,
        "max_evidence_chars": args.max_evidence_chars,
        "retries": args.retries,
        "temperature": args.temperature,
        "request_timeout": args.request_timeout,
        "max_output_tokens": args.max_output_tokens,
        "view_names": [item["name"] for item in FIRSTPASS_MULTI_VIEW_SPECS],
        "splits": {},
    }

    for split_name in args.splits:
        stats = generate_for_split(
            split_name=split_name,
            input_path=args.input_dir / f"{split_name}.jsonl",
            output_path=args.output_dir / f"{split_name}.jsonl",
            raw_dir=args.output_dir / "raw_responses" / split_name,
            generator=generator,
            args=args,
        )
        summary["splits"][split_name] = stats

    save_json(args.output_dir / "generation_summary.json", summary)
    logging.info("Saved generation summary to %s", args.output_dir / "generation_summary.json")


if __name__ == "__main__":
    main()
