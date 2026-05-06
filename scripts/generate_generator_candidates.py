import argparse
import site
import sys
from pathlib import Path

vendor_dir = Path(__file__).resolve().parents[1] / ".vendor"
if vendor_dir.is_dir() and str(vendor_dir) not in sys.path:
    sys.path.insert(0, str(vendor_dir))

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

import torch
from transformers import AutoModelForSeq2SeqLM
from transformers import AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generation.formatting import build_generator_input
from src.generation.formatting import parse_generator_output
from src.utils.io import load_json
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate N verdict+rationale candidates from a trained generator.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--input-mode",
        choices=["claim_evidence", "claim_only"],
        default="claim_evidence",
    )
    return parser.parse_args()


def chunked(items: list[dict], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def main() -> None:
    args = parse_args()
    config = load_json(args.run_dir / "resolved_config.json")
    tokenizer_path = args.run_dir / "tokenizer"
    model_path = args.run_dir / "best_model"
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path if tokenizer_path.exists() else config["model_name"],
        use_fast=True,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path if model_path.exists() else args.run_dir)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)
    model.eval()

    records = list(read_jsonl(args.input_path))
    if args.max_samples is not None:
        records = records[: args.max_samples]

    candidate_records = []
    num_parsed = 0
    num_total_candidates = 0

    with torch.no_grad():
        for batch_records in chunked(records, args.batch_size):
            prompts = [
                record.get("prompt")
                or build_generator_input(
                    claim=record["claim"],
                    evidence_text=record["evidence_text"],
                    input_mode=args.input_mode,
                )
                for record in batch_records
            ]
            encoded = tokenizer(
                prompts,
                truncation=True,
                padding=True,
                max_length=int(config["max_input_length"]),
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            generate_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "num_beams": args.num_beams,
                "do_sample": args.do_sample,
                "num_return_sequences": args.num_candidates,
            }
            if args.do_sample:
                generate_kwargs["temperature"] = args.temperature
                generate_kwargs["top_p"] = args.top_p

            outputs = model.generate(**encoded, **generate_kwargs)
            decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            stride = args.num_candidates

            for index, record in enumerate(batch_records):
                sample_candidates = []
                for candidate_offset in range(stride):
                    parsed = parse_generator_output(decoded[index * stride + candidate_offset])
                    sample_candidates.append(
                        {
                            "predicted_verdict": parsed["predicted_verdict"],
                            "rationale": parsed["rationale"],
                            "candidate_type": f"generator_sample_{candidate_offset}",
                            "raw_text": parsed["raw_text"],
                            "parsed_ok": parsed["parsed_ok"],
                        }
                    )
                    num_total_candidates += 1
                    if parsed["parsed_ok"]:
                        num_parsed += 1

                candidate_records.append(
                    {
                        "id": record["id"],
                        "claim": record["claim"],
                        "evidence_text": record["evidence_text"],
                        "gold_label": record.get("gold_label") or record.get("label"),
                        "candidates": sample_candidates,
                    }
                )

    write_jsonl(args.output_path, candidate_records)
    summary = {
        "run_dir": str(args.run_dir),
        "input_path": str(args.input_path),
        "output_path": str(args.output_path),
        "num_samples": len(candidate_records),
        "num_candidates_per_sample": args.num_candidates,
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_beams": args.num_beams,
        "input_mode": args.input_mode,
        "parse_rate": num_parsed / max(num_total_candidates, 1),
        "num_total_candidates": num_total_candidates,
    }
    save_json(args.summary_path or args.output_path.with_suffix(".summary.json"), summary)
    print(f"Saved generator candidates to {args.output_path}")


if __name__ == "__main__":
    main()
