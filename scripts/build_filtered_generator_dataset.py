import argparse
import math
import site
import sys
from pathlib import Path

vendor_dir = Path(__file__).resolve().parents[1] / ".vendor"
if vendor_dir.is_dir() and str(vendor_dir) not in sys.path:
    sys.path.insert(0, str(vendor_dir))

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generation.formatting import build_generator_target
from src.inference.verifier_scorer import VerifierScorer
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_TEMPLATE_DIR = REPO_ROOT / "data" / "generator_sft" / "base"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "generator_sft" / "filtered_top1"
DEFAULT_SCORER_RUN_DIR = REPO_ROOT / "outputs" / "verifier_runs" / "20260322_192522_roberta_full_candidate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a quality-filtered SFT dataset from generator candidates scored by the verifier."
    )
    parser.add_argument("--candidate-path", type=Path, required=True)
    parser.add_argument("--template-data-dir", type=Path, default=DEFAULT_TEMPLATE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--weighting", choices=["uniform", "score", "softmax"], default="uniform")
    parser.add_argument("--weight-temperature", type=float, default=0.2)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--require-correct-verdict", action="store_true")
    parser.add_argument("--dedupe-rationales", action="store_true")
    parser.add_argument("--scorer-run-dir", type=Path, default=DEFAULT_SCORER_RUN_DIR)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--config-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def normalize_rationale_key(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def assign_sample_weights(
    selected_candidates: list[dict],
    weighting: str,
    temperature: float,
) -> list[float]:
    if not selected_candidates:
        return []
    if weighting == "uniform":
        return [1.0 for _ in selected_candidates]

    scores = [max(float(candidate["score"]), 0.0) for candidate in selected_candidates]
    if weighting == "score":
        total_score = sum(scores)
        if total_score <= 0.0:
            return [1.0 / len(selected_candidates) for _ in selected_candidates]
        return [score / total_score for score in scores]

    safe_temperature = max(float(temperature), 1e-6)
    max_score = max(float(candidate["score"]) for candidate in selected_candidates)
    exponentials = [
        math.exp((float(candidate["score"]) - max_score) / safe_temperature)
        for candidate in selected_candidates
    ]
    total_mass = sum(exponentials)
    if total_mass <= 0.0:
        return [1.0 / len(selected_candidates) for _ in selected_candidates]
    return [value / total_mass for value in exponentials]


def select_top_candidates(
    sample: dict,
    score_outputs: list[dict],
    top_k: int,
    min_score: float,
    require_correct_verdict: bool,
    dedupe_rationales: bool,
) -> tuple[list[dict], dict]:
    filter_stats = {
        "num_candidates": len(sample["candidates"]),
        "num_invalid_label": 0,
        "num_empty_rationale": 0,
        "num_wrong_verdict": 0,
        "num_below_min_score": 0,
        "num_duplicate_rationale": 0,
    }

    ranked = []
    for candidate, score_output in zip(sample["candidates"], score_outputs):
        predicted_verdict = candidate.get("predicted_verdict")
        rationale = str(candidate.get("rationale", "")).strip()
        score = float(score_output["score"])
        logit = float(score_output["logit"])

        if predicted_verdict not in {"SUPPORTS", "REFUTES"}:
            filter_stats["num_invalid_label"] += 1
            continue
        if not rationale:
            filter_stats["num_empty_rationale"] += 1
            continue
        if require_correct_verdict and predicted_verdict != sample["gold_label"]:
            filter_stats["num_wrong_verdict"] += 1
            continue
        if score < min_score:
            filter_stats["num_below_min_score"] += 1
            continue

        ranked.append(
            {
                "predicted_verdict": predicted_verdict,
                "rationale": rationale,
                "score": score,
                "logit": logit,
            }
        )

    ranked.sort(key=lambda item: item["score"], reverse=True)

    selected = []
    seen_rationale_keys = set()
    for candidate in ranked:
        rationale_key = normalize_rationale_key(candidate["rationale"])
        if dedupe_rationales and rationale_key in seen_rationale_keys:
            filter_stats["num_duplicate_rationale"] += 1
            continue
        seen_rationale_keys.add(rationale_key)
        selected.append(
            {
                **candidate,
                "selection_rank": len(selected),
            }
        )
        if len(selected) >= top_k:
            break

    return selected, filter_stats


def build_filtered_records(
    train_candidates: list[dict],
    scorer: VerifierScorer,
    top_k: int,
    batch_size: int,
    template_train_map: dict,
    weighting: str,
    weight_temperature: float,
    min_score: float,
    require_correct_verdict: bool,
    dedupe_rationales: bool,
) -> tuple[list[dict], dict]:
    flat_records = []
    for sample_index, sample in enumerate(train_candidates):
        for candidate in sample["candidates"]:
            flat_records.append(
                {
                    "sample_index": sample_index,
                    "claim": sample["claim"],
                    "evidence_text": sample["evidence_text"],
                    "label": candidate.get("predicted_verdict"),
                    "rationale": candidate.get("rationale", ""),
                }
            )

    score_outputs = scorer.score_batch(flat_records, batch_size=batch_size)
    grouped_scores = [[] for _ in train_candidates]
    cursor = 0
    for sample_index, sample in enumerate(train_candidates):
        grouped_scores[sample_index] = score_outputs[cursor : cursor + len(sample["candidates"])]
        cursor += len(sample["candidates"])

    filtered_records = []
    num_fallback = 0
    num_selected = 0
    aggregate_filter_stats = {
        "num_candidates": 0,
        "num_invalid_label": 0,
        "num_empty_rationale": 0,
        "num_wrong_verdict": 0,
        "num_below_min_score": 0,
        "num_duplicate_rationale": 0,
    }
    selected_weight_values = []

    for sample_index, sample in enumerate(train_candidates):
        top_candidates, filter_stats = select_top_candidates(
            sample=sample,
            score_outputs=grouped_scores[sample_index],
            top_k=top_k,
            min_score=min_score,
            require_correct_verdict=require_correct_verdict,
            dedupe_rationales=dedupe_rationales,
        )
        for key, value in filter_stats.items():
            aggregate_filter_stats[key] += value

        if not top_candidates:
            fallback_record = dict(template_train_map[sample["id"]])
            fallback_record["selection_source"] = "base_fallback"
            fallback_record["sample_weight"] = 1.0
            fallback_record["sample_weight_mode"] = "fallback_uniform"
            filtered_records.append(fallback_record)
            num_fallback += 1
            continue

        base_record = template_train_map[sample["id"]]
        candidate_weights = assign_sample_weights(
            selected_candidates=top_candidates,
            weighting=weighting,
            temperature=weight_temperature,
        )
        for candidate, sample_weight in zip(top_candidates, candidate_weights):
            filtered_records.append(
                {
                    "id": f"{sample['id']}::filtered_{candidate['selection_rank']}",
                    "sample_id": sample["id"],
                    "claim": sample["claim"],
                    "evidence_text": sample["evidence_text"],
                    "gold_label": sample["gold_label"],
                    "target_verdict": candidate["predicted_verdict"],
                    "target_rationale": candidate["rationale"],
                    "source_rationale_field": "scorer_filtered_candidate",
                    "prompt": base_record["prompt"],
                    "target_text": build_generator_target(
                        predicted_verdict=candidate["predicted_verdict"],
                        rationale=candidate["rationale"],
                    ),
                    "selection_source": "scorer_topk",
                    "selection_rank": candidate["selection_rank"],
                    "selection_score": candidate["score"],
                    "selection_logit": candidate["logit"],
                    "sample_weight": float(sample_weight),
                    "sample_weight_mode": weighting,
                }
            )
            num_selected += 1
            selected_weight_values.append(float(sample_weight))

    summary = {
        "num_source_samples": len(train_candidates),
        "num_output_records": len(filtered_records),
        "num_selected_records": num_selected,
        "num_fallback_records": num_fallback,
        "top_k": top_k,
        "weighting": weighting,
        "weight_temperature": weight_temperature,
        "min_score": min_score,
        "require_correct_verdict": require_correct_verdict,
        "dedupe_rationales": dedupe_rationales,
        "filter_stats": aggregate_filter_stats,
        "mean_selected_sample_weight": (
            sum(selected_weight_values) / len(selected_weight_values)
            if selected_weight_values
            else 0.0
        ),
    }
    return filtered_records, summary


def main() -> None:
    args = parse_args()
    scorer = VerifierScorer.from_run_dir(
        run_dir=args.scorer_run_dir,
        checkpoint_path=args.checkpoint_path,
        config_path=args.config_path,
        device=args.device,
        eval_batch_size=args.batch_size,
    )

    template_train_map = {
        record["id"]: record
        for record in read_jsonl(args.template_data_dir / "train.jsonl")
    }
    train_candidates = list(read_jsonl(args.candidate_path))
    filtered_train_records, train_summary = build_filtered_records(
        train_candidates=train_candidates,
        scorer=scorer,
        top_k=args.top_k,
        batch_size=args.batch_size,
        template_train_map=template_train_map,
        weighting=args.weighting,
        weight_temperature=args.weight_temperature,
        min_score=args.min_score,
        require_correct_verdict=args.require_correct_verdict,
        dedupe_rationales=args.dedupe_rationales,
    )

    write_jsonl(args.output_dir / "train.jsonl", filtered_train_records)
    for split_name in ["dev", "test"]:
        write_jsonl(
            args.output_dir / f"{split_name}.jsonl",
            list(read_jsonl(args.template_data_dir / f"{split_name}.jsonl")),
        )

    summary = {
        "candidate_path": str(args.candidate_path),
        "template_data_dir": str(args.template_data_dir),
        "output_dir": str(args.output_dir),
        "scorer_run_dir": str(args.scorer_run_dir),
        "top_k": args.top_k,
        "weighting": args.weighting,
        "weight_temperature": args.weight_temperature,
        "min_score": args.min_score,
        "require_correct_verdict": args.require_correct_verdict,
        "dedupe_rationales": args.dedupe_rationales,
        "train_summary": train_summary,
    }
    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved filtered generator dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
