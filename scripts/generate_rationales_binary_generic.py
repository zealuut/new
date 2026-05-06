import argparse
import json
import logging
import os
import socket
import sys
import time
import urllib.error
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
from src.prompting.averitec_rationale_v1 import build_averitec_binary_generic_negative_prompt
from src.prompting.averitec_rationale_v1 import build_averitec_decoupled_positive_prompt
from src.prompting.averitec_rationale_v1 import infer_averitec_prompt_category
from src.utils.io import save_json


DEFAULT_BACKEND = "api"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DEFAULT_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_base_averitec_server"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_rationales_averitec_binary_generic_v1_api7b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate AVeriTeC rationales with one positive and one generic hard negative."
    )
    parser.add_argument("--backend", choices=["api", "local"], default=DEFAULT_BACKEND)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-url", default=os.environ.get("RATIONALE_API_URL", DEFAULT_API_URL))
    parser.add_argument("--api-key", default=os.environ.get("RATIONALE_API_KEY"))
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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


def _normalize_generic_negative(
    sample: dict[str, Any],
    payload: dict[str, str],
) -> dict[str, str]:
    rationale = payload["rationale"].strip()
    sentence_two = rationale.split(".", 1)[1].strip() if "." in rationale else rationale
    if sentence_two.startswith("That reasoning only works if"):
        inferred_mode = "unsupported"
        inferred_label = None
    elif sentence_two.startswith("That matches the claim because"):
        inferred_mode = "contradiction"
        inferred_label = "SUPPORTS"
    elif sentence_two.startswith("That conflicts with the claim because"):
        inferred_mode = "contradiction"
        inferred_label = "REFUTES"
    else:
        inferred_mode = None
        inferred_label = None

    error_mode = payload["error_mode"].strip().lower()
    if inferred_mode is not None:
        error_mode = inferred_mode
    if error_mode not in {"contradiction", "unsupported"}:
        raise ValueError(f"Unsupported error_mode: {payload['error_mode']}")

    candidate_label = payload["candidate_label"].strip().upper()
    if inferred_label is not None:
        candidate_label = inferred_label
    gold_label = str(sample["label"]).strip().upper()
    opposite_label = "REFUTES" if gold_label == "SUPPORTS" else "SUPPORTS"

    if candidate_label not in {"SUPPORTS", "REFUTES"}:
        raise ValueError(f"Unsupported candidate_label: {payload['candidate_label']}")
    if error_mode == "contradiction" and candidate_label != opposite_label:
        raise ValueError(
            f"Contradiction hard negative must target {opposite_label}, got {candidate_label}"
        )
    if error_mode == "unsupported" and candidate_label != gold_label:
        raise ValueError(
            f"Unsupported hard negative must keep {gold_label}, got {candidate_label}"
        )

    return {
        "error_mode": error_mode,
        "candidate_label": candidate_label,
        "rationale": rationale,
    }


def build_training_record(
    sample: dict[str, Any],
    positive: dict[str, str],
    negative: dict[str, str],
) -> dict[str, Any]:
    return {
        "id": sample["id"],
        "claim": sample["claim"],
        "label": sample["label"],
        "evidence_text": sample["evidence_text"],
        "positive_rationale": positive["rationale"],
        "negative_rationale": negative["rationale"],
        "negative_label": negative["candidate_label"],
        "negative_mode": negative["error_mode"],
        "pairs": [["positive_rationale", "negative_rationale"]],
        "generation_strategy": "binary_generic_v1",
        "prompt_category": infer_averitec_prompt_category(
            sample.get("claim", ""),
            sample.get("evidence_text", ""),
        ),
        "fact_anchor": positive["fact_anchor"],
    }


def generate_for_split(
    split_name: str,
    input_path: Path,
    output_path: Path,
    raw_dir: Path,
    generator,
    args: argparse.Namespace,
) -> dict[str, int]:
    existing_ids = set() if args.overwrite else load_existing_ids(output_path)
    stats = {
        "seen": 0,
        "processed": 0,
        "skipped_existing": 0,
        "failed": 0,
        "negative_mode_contradiction": 0,
        "negative_mode_unsupported": 0,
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

        try:
            positive, positive_payload = run_stage(
                stage_name="positive",
                generator=generator,
                args=args,
                sample=sample,
                builder=build_averitec_decoupled_positive_prompt,
                required_keys=["fact_anchor", "rationale"],
            )
            negative_raw, negative_payload = run_stage(
                stage_name="negative_generic",
                generator=generator,
                args=args,
                sample=sample,
                builder=build_averitec_binary_generic_negative_prompt,
                required_keys=["error_mode", "candidate_label", "rationale"],
                fact_anchor=positive["fact_anchor"],
                positive_rationale=positive["rationale"],
            )
            negative = _normalize_generic_negative(sample, negative_raw)

            save_raw_response(
                raw_dir,
                sample_id,
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "backend": args.backend,
                    "model": args.model,
                    "generation_strategy": "binary_generic_v1",
                    "stages": {
                        "positive": positive_payload,
                        "negative_generic": negative_payload,
                    },
                },
            )
            append_jsonl(
                output_path,
                build_training_record(sample, positive, negative),
            )
            stats["processed"] += 1
            stats[f"negative_mode_{negative['error_mode']}"] += 1
            if stats["processed"] % max(args.log_every, 1) == 0 or stats["processed"] <= 3:
                logging.info(
                    "Split=%s sample=%s processed (%d)",
                    split_name,
                    sample_id,
                    index,
                )
        except Exception as exc:  # noqa: BLE001
            stats["failed"] += 1
            failure_payload = {
                "split": split_name,
                "sample_id": sample_id,
                "error": str(exc),
                "claim": sample.get("claim", ""),
                "label": sample.get("label", ""),
            }
            append_jsonl(args.output_dir / "raw_responses" / "failures.jsonl", failure_payload)
            logging.warning("Split=%s sample=%s failed permanently: %s", split_name, sample_id, exc)

    logging.info(
        "Split=%s progress seen=%d processed=%d skipped=%d failed=%d contradiction=%d unsupported=%d",
        split_name,
        stats["seen"],
        stats["processed"],
        stats["skipped_existing"],
        stats["failed"],
        stats["negative_mode_contradiction"],
        stats["negative_mode_unsupported"],
    )
    return stats


def main() -> None:
    args = parse_args()
    configure_logging(args.output_dir)
    generator = build_generator(build_generator_args(args))

    summary = {
        "backend": args.backend,
        "model": args.model,
        "generation_strategy": "binary_generic_v1",
        "retries": args.retries,
        "request_timeout": args.request_timeout,
        "max_output_tokens": args.max_output_tokens,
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
