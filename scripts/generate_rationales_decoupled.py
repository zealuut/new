import argparse
import json
import logging
import os
import socket
import sys
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_rationales import append_jsonl
from scripts.generate_rationales import build_generator
from scripts.generate_rationales import get_finish_reason
from scripts.generate_rationales import iter_jsonl
from scripts.generate_rationales import load_existing_ids
from scripts.generate_rationales import save_raw_response
from src.prompting.averitec_rationale_v1 import build_averitec_decoupled_contradiction_prompt
from src.prompting.averitec_rationale_v1 import build_averitec_decoupled_positive_prompt
from src.prompting.averitec_rationale_v1 import build_averitec_decoupled_unsupported_prompt
from src.utils.io import save_json


DEFAULT_BACKEND = "api"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DEFAULT_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "processed_base_averitec_server"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_rationales_averitec_decoupled_v1_api7b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate AVeriTeC rationales with three decoupled API calls per sample."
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


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_dir / "generation.log", encoding="utf-8"),
        ],
    )


def parse_json_payload(text: str, required_keys: list[str]) -> dict[str, str]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        payload = json.loads(cleaned[start : end + 1])

    missing = [key for key in required_keys if key not in payload]
    if missing:
        raise ValueError(f"Missing keys: {missing}")
    return {key: str(payload[key]).strip() for key in required_keys}


def build_generator_args(args: argparse.Namespace) -> argparse.Namespace:
    return SimpleNamespace(
        backend=args.backend,
        api_url=args.api_url,
        api_key=args.api_key,
        model=args.model,
        request_timeout=args.request_timeout,
        max_output_tokens=args.max_output_tokens,
        temperature=getattr(args, "temperature", 0.4),
    )


def run_stage(
    stage_name: str,
    generator,
    args: argparse.Namespace,
    sample: dict[str, Any],
    builder,
    required_keys: list[str],
    **builder_kwargs,
) -> tuple[dict[str, str], dict[str, Any]]:
    last_error: Exception | None = None
    last_payload: dict[str, Any] | None = None
    system_prompt, prompt, prompt_meta = builder(sample=sample, **builder_kwargs)

    for attempt in range(1, args.retries + 1):
        result = None
        try:
            result = generator.generate(prompt=prompt, system_prompt=system_prompt)
            raw_payload = {
                "stage": stage_name,
                "attempt": attempt,
                "prompt": prompt,
                "system_prompt": system_prompt,
                **prompt_meta,
                "response": result.raw_response,
            }
            finish_reason = get_finish_reason(result.raw_response)
            if finish_reason in {"length", "max_tokens"}:
                raise ValueError(
                    f"Model output was truncated before completion (finish_reason={finish_reason})"
                )
            parsed = parse_json_payload(result.content, required_keys=required_keys)
            return parsed, raw_payload
        except (
            ValueError,
            json.JSONDecodeError,
            TimeoutError,
            socket.timeout,
            urllib.error.HTTPError,
            urllib.error.URLError,
            OSError,
        ) as exc:
            last_error = exc
            last_payload = {
                "stage": stage_name,
                "attempt": attempt,
                "prompt": prompt,
                "system_prompt": system_prompt,
                **prompt_meta,
                "error": str(exc),
            }
            if "result" in locals():
                last_payload["response"] = getattr(result, "raw_response", None)
            logging.warning(
                "sample=%s stage=%s attempt=%d failed: %s",
                sample["id"],
                stage_name,
                attempt,
                exc,
            )
            if attempt < args.retries:
                time.sleep(args.sleep_seconds)

    assert last_error is not None
    assert last_payload is not None
    raise RuntimeError(json.dumps(last_payload, ensure_ascii=False)) from last_error


def build_training_record(
    sample: dict[str, Any],
    positive: dict[str, str],
    contradiction: dict[str, str],
    unsupported: dict[str, str],
) -> dict[str, Any]:
    return {
        "id": sample["id"],
        "claim": sample["claim"],
        "label": sample["label"],
        "evidence_text": sample["evidence_text"],
        "positive_rationale": positive["rationale"],
        "negative_contradiction": contradiction["rationale"],
        "negative_unsupported": unsupported["rationale"],
        "pairs": [
            ["positive_rationale", "negative_contradiction"],
            ["positive_rationale", "negative_unsupported"],
        ],
        "generation_strategy": "decoupled_v1",
        "fact_anchor": positive["fact_anchor"],
        "altered_fact": contradiction["altered_fact"],
        "missing_assumption": unsupported["missing_assumption"],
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
            positive, positive_payload = run_stage(
                stage_name="positive",
                generator=generator,
                args=args,
                sample=sample,
                builder=build_averitec_decoupled_positive_prompt,
                required_keys=["fact_anchor", "rationale"],
            )
            contradiction, contradiction_payload = run_stage(
                stage_name="negative_contradiction",
                generator=generator,
                args=args,
                sample=sample,
                builder=build_averitec_decoupled_contradiction_prompt,
                required_keys=["altered_fact", "rationale"],
                fact_anchor=positive["fact_anchor"],
                positive_rationale=positive["rationale"],
            )
            unsupported, unsupported_payload = run_stage(
                stage_name="negative_unsupported",
                generator=generator,
                args=args,
                sample=sample,
                builder=build_averitec_decoupled_unsupported_prompt,
                required_keys=["missing_assumption", "rationale"],
                fact_anchor=positive["fact_anchor"],
                positive_rationale=positive["rationale"],
            )

            save_raw_response(
                raw_dir,
                sample_id,
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "backend": args.backend,
                    "model": args.model,
                    "generation_strategy": "decoupled_v1",
                    "stages": {
                        "positive": positive_payload,
                        "negative_contradiction": contradiction_payload,
                        "negative_unsupported": unsupported_payload,
                    },
                },
            )
            append_jsonl(
                output_path,
                build_training_record(sample, positive, contradiction, unsupported),
            )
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
        "generation_strategy": "decoupled_v1",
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
