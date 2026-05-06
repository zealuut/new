import argparse
import logging
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.averitec_generation_variants import build_anchor_extraction_prompt
from scripts.averitec_generation_variants import build_two_stage_contradiction_prompt
from scripts.averitec_generation_variants import build_two_stage_positive_prompt
from scripts.averitec_generation_variants import build_two_stage_unsupported_prompt
from scripts.averitec_generation_variants import with_selected_evidence
from scripts.generate_rationales import append_jsonl
from scripts.generate_rationales import build_generator
from scripts.generate_rationales import load_existing_ids
from scripts.generate_rationales import save_raw_response
from scripts.generate_rationales import iter_jsonl
from scripts.generate_rationales_decoupled import build_generator_args
from scripts.generate_rationales_decoupled import build_training_record
from scripts.generate_rationales_decoupled import configure_logging
from scripts.generate_rationales_decoupled import run_stage
from src.utils.io import save_json


DEFAULT_BACKEND = "api"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DEFAULT_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_base_averitec_full_binary_official"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_rationales_averitec_two_stage_raglite_v1_api7b_full_binary_official"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate AVeriTeC rationales with claim-aware evidence selection and a two-stage anchor-first protocol.")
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
    parser.add_argument("--temperature", type=float, default=0.4)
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

        prompt_sample, selected_units = with_selected_evidence(
            sample,
            max_units=args.max_evidence_units,
            max_chars=args.max_evidence_chars,
        )

        try:
            anchor, anchor_payload = run_stage(
                stage_name="anchor_extraction",
                generator=generator,
                args=args,
                sample=prompt_sample,
                builder=build_anchor_extraction_prompt,
                required_keys=["fact_anchor"],
            )
            positive, positive_payload = run_stage(
                stage_name="positive",
                generator=generator,
                args=args,
                sample=prompt_sample,
                builder=build_two_stage_positive_prompt,
                required_keys=["fact_anchor", "rationale"],
                fact_anchor=anchor["fact_anchor"],
            )
            contradiction, contradiction_payload = run_stage(
                stage_name="negative_contradiction",
                generator=generator,
                args=args,
                sample=prompt_sample,
                builder=build_two_stage_contradiction_prompt,
                required_keys=["altered_fact", "rationale"],
                fact_anchor=positive["fact_anchor"],
                positive_rationale=positive["rationale"],
            )
            unsupported, unsupported_payload = run_stage(
                stage_name="negative_unsupported",
                generator=generator,
                args=args,
                sample=prompt_sample,
                builder=build_two_stage_unsupported_prompt,
                required_keys=["missing_assumption", "rationale"],
                fact_anchor=positive["fact_anchor"],
                positive_rationale=positive["rationale"],
            )

            record = build_training_record(sample, positive, contradiction, unsupported)
            record["generation_strategy"] = "two_stage_raglite_v1"
            record["selected_evidence_text"] = prompt_sample["evidence_text"]
            record["selected_evidence_unit_count"] = len(selected_units)
            record["anchor_stage_fact_anchor"] = anchor["fact_anchor"]
            save_raw_response(
                raw_dir,
                sample_id,
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "backend": args.backend,
                    "model": args.model,
                    "generation_strategy": "two_stage_raglite_v1",
                    "selected_evidence_text": prompt_sample["evidence_text"],
                    "selected_evidence_units": selected_units,
                    "stages": {
                        "anchor_extraction": anchor_payload,
                        "positive": positive_payload,
                        "negative_contradiction": contradiction_payload,
                        "negative_unsupported": unsupported_payload,
                    },
                },
            )
            append_jsonl(output_path, record)
            stats["processed"] += 1
            if stats["processed"] % max(args.log_every, 1) == 0 or stats["processed"] <= 3:
                logging.info("Split=%s sample=%s processed (%d)", split_name, sample_id, index)
        except Exception as exc:  # noqa: BLE001
            stats["failed"] += 1
            append_jsonl(
                args.output_dir / "raw_responses" / "failures.jsonl",
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "generation_strategy": "two_stage_raglite_v1",
                    "error": str(exc),
                    "claim": sample.get("claim", ""),
                    "label": sample.get("label", ""),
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
        "generation_strategy": "two_stage_raglite_v1",
        "max_evidence_units": args.max_evidence_units,
        "max_evidence_chars": args.max_evidence_chars,
        "retries": args.retries,
        "temperature": args.temperature,
        "request_timeout": args.request_timeout,
        "max_output_tokens": args.max_output_tokens,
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
