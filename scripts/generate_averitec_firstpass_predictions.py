import argparse
import json
import logging
import os
import sys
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
from src.prompting.averitec_rationale_v1 import build_averitec_firstpass_prompt
from src.utils.io import save_json


DEFAULT_BACKEND = "api"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DEFAULT_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_base_averitec_server"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "averitec_firstpass_v1_api7b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate first-pass AVeriTeC verdict+rationale predictions without gold labels."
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


def build_firstpass_record(sample: dict[str, Any], payload: dict[str, str], prompt_meta: dict[str, Any]) -> dict[str, Any]:
    gold_label = str(sample["label"]).strip().upper()
    predicted_label = normalize_binary_label(payload["predicted_label"])
    return {
        "id": sample["id"],
        "claim": sample["claim"],
        "gold_label": gold_label,
        "predicted_label": predicted_label,
        "is_correct": predicted_label == gold_label,
        "evidence_text": sample["evidence_text"],
        "fact_anchor": payload["fact_anchor"].strip(),
        "rationale": payload["rationale"].strip(),
        "generation_strategy": "firstpass_v1",
        "prompt_category": prompt_meta.get("prompt_category", "unknown"),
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
    stats = {"seen": 0, "processed": 0, "skipped_existing": 0, "failed": 0}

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
            result, raw_payload = run_stage(
                stage_name="firstpass",
                generator=generator,
                args=args,
                sample=sample,
                builder=build_averitec_firstpass_prompt,
                required_keys=["predicted_label", "fact_anchor", "rationale"],
            )
            record = build_firstpass_record(sample, result, raw_payload)
            save_raw_response(
                raw_dir,
                sample_id,
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "backend": args.backend,
                    "model": args.model,
                    "generation_strategy": "firstpass_v1",
                    "stage": raw_payload,
                    "normalized_prediction": record["predicted_label"],
                    "is_correct": record["is_correct"],
                },
            )
            append_jsonl(output_path, record)
            stats["processed"] += 1
            if stats["processed"] % max(args.log_every, 1) == 0 or stats["processed"] <= 3:
                logging.info(
                    "Split=%s sample=%s processed (%d)",
                    split_name,
                    sample_id,
                    index,
                )
        except Exception as exc:  # noqa: BLE001
            stats["failed"] += 1
            append_jsonl(
                args.output_dir / "raw_responses" / "failures.jsonl",
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "error": str(exc),
                    "claim": sample.get("claim", ""),
                },
            )
            logging.warning("Split=%s sample=%s failed permanently: %s", split_name, sample_id, exc)

    logging.info(
        "Split=%s progress seen=%d processed=%d skipped=%d failed=%d",
        split_name,
        stats["seen"],
        stats["processed"],
        stats["skipped_existing"],
        stats["failed"],
    )
    return stats


def main() -> None:
    args = parse_args()
    configure_logging(args.output_dir)
    generator = build_generator(build_generator_args(args))

    summary = {
        "backend": args.backend,
        "model": args.model,
        "generation_strategy": "firstpass_v1",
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
