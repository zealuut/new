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
        description="Build a filtered SFT dataset from generator candidates scored by the verifier."
    )
    parser.add_argument("--candidate-path", type=Path, required=True)
    parser.add_argument("--template-data-dir", type=Path, default=DEFAULT_TEMPLATE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--scorer-run-dir", type=Path, default=DEFAULT_SCORER_RUN_DIR)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--config-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--selection-mode",
        choices=["gold_consistent", "score_only"],
        default="gold_consistent",
        help="Whether to only admit candidates whose predicted verdict matches the gold label.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Minimum verifier score required for a selected candidate.",
    )
    parser.add_argument(
        "--min-score-margin",
        type=float,
        default=None,
        help="Minimum score gap between the selected candidate and the next eligible candidate.",
    )
    parser.add_argument(
        "--max-label-mismatch-advantage",
        type=float,
        default=None,
        help=(
            "If using gold_consistent selection, fallback when the best label-mismatched candidate "
            "beats the best eligible candidate by more than this amount."
        ),
    )
    parser.add_argument(
        "--append-base-record-for-selected",
        action="store_true",
        help="Keep the original baseline record alongside each selected filtered record.",
    )
    parser.add_argument(
        "--require-label-disagreement-for-selected",
        action="store_true",
        help=(
            "Only add filtered records when the valid candidate set contains both SUPPORTS and REFUTES. "
            "Otherwise keep only the baseline/fallback record."
        ),
    )
    return parser.parse_args()


def build_ranked_candidates(sample: dict, score_outputs: list[dict]) -> list[dict]:
    gold_label = str(sample["gold_label"]).strip().upper()
    ranked = []
    for candidate, score_output in zip(sample["candidates"], score_outputs):
        predicted_verdict = str(candidate.get("predicted_verdict", "")).strip().upper()
        rationale = str(candidate.get("rationale", "")).strip()
        parsed_ok = bool(candidate.get("parsed_ok", True))
        if predicted_verdict not in {"SUPPORTS", "REFUTES"}:
            continue
        if not rationale or not parsed_ok:
            continue
        ranked.append(
            {
                "predicted_verdict": predicted_verdict,
                "rationale": rationale,
                "score": float(score_output["score"]),
                "logit": (
                    None if score_output["logit"] is None else float(score_output["logit"])
                ),
                "candidate_type": candidate.get("candidate_type"),
                "parsed_ok": parsed_ok,
                "matches_gold_label": predicted_verdict == gold_label,
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked


def select_top_candidates(
    sample: dict,
    score_outputs: list[dict],
    top_k: int,
    selection_mode: str,
    min_score: float | None,
    min_score_margin: float | None,
    max_label_mismatch_advantage: float | None,
    require_label_disagreement_for_selected: bool,
) -> tuple[list[dict], str]:
    ranked = build_ranked_candidates(sample, score_outputs)
    if not ranked:
        return [], "no_valid_candidates"

    if require_label_disagreement_for_selected:
        verdicts = {item["predicted_verdict"] for item in ranked}
        if len(verdicts) < 2:
            return [], "no_label_disagreement"

    if selection_mode == "gold_consistent":
        eligible = [item for item in ranked if item["matches_gold_label"]]
        ineligible = [item for item in ranked if not item["matches_gold_label"]]
    else:
        eligible = ranked
        ineligible = []

    if not eligible:
        return [], "no_gold_consistent_candidate"

    best_candidate = eligible[0]
    if min_score is not None and best_candidate["score"] < min_score:
        return [], "below_min_score"

    if min_score_margin is not None and len(eligible) > 1:
        score_margin = best_candidate["score"] - eligible[1]["score"]
        if score_margin < min_score_margin:
            return [], "below_min_score_margin"

    if max_label_mismatch_advantage is not None and ineligible:
        mismatch_advantage = ineligible[0]["score"] - best_candidate["score"]
        if mismatch_advantage > max_label_mismatch_advantage:
            return [], "label_mismatch_advantage_too_high"

    selected = []
    for rank_index, candidate in enumerate(eligible[:top_k]):
        selected.append(
            {
                **candidate,
                "selection_rank": rank_index,
            }
        )
    return selected, "selected"


def build_filtered_records(
    train_candidates: list[dict],
    scorer: VerifierScorer,
    top_k: int,
    batch_size: int,
    template_train_map: dict,
    selection_mode: str,
    min_score: float | None,
    min_score_margin: float | None,
    max_label_mismatch_advantage: float | None,
    append_base_record_for_selected: bool,
    require_label_disagreement_for_selected: bool,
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
    num_base_appended = 0
    fallback_reason_counts = {}

    for sample_index, sample in enumerate(train_candidates):
        top_candidates, selection_status = select_top_candidates(
            sample=sample,
            score_outputs=grouped_scores[sample_index],
            top_k=top_k,
            selection_mode=selection_mode,
            min_score=min_score,
            min_score_margin=min_score_margin,
            max_label_mismatch_advantage=max_label_mismatch_advantage,
            require_label_disagreement_for_selected=require_label_disagreement_for_selected,
        )
        if not top_candidates:
            fallback_record = dict(template_train_map[sample["id"]])
            fallback_record["selection_source"] = f"base_fallback::{selection_status}"
            filtered_records.append(fallback_record)
            num_fallback += 1
            fallback_reason_counts[selection_status] = fallback_reason_counts.get(selection_status, 0) + 1
            continue

        base_record = template_train_map[sample["id"]]
        if append_base_record_for_selected:
            mixed_base_record = dict(base_record)
            mixed_base_record["selection_source"] = "base_mixed_with_filtered"
            filtered_records.append(mixed_base_record)
            num_base_appended += 1

        for candidate in top_candidates:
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
                    "selection_mode": selection_mode,
                    "candidate_type": candidate["candidate_type"],
                    "matches_gold_label": candidate["matches_gold_label"],
                }
            )
            num_selected += 1

    summary = {
        "num_source_samples": len(train_candidates),
        "num_output_records": len(filtered_records),
        "num_selected_records": num_selected,
        "num_fallback_records": num_fallback,
        "num_base_records_appended_for_selected": num_base_appended,
        "top_k": top_k,
        "selection_mode": selection_mode,
        "min_score": min_score,
        "min_score_margin": min_score_margin,
        "max_label_mismatch_advantage": max_label_mismatch_advantage,
        "append_base_record_for_selected": append_base_record_for_selected,
        "require_label_disagreement_for_selected": require_label_disagreement_for_selected,
        "fallback_reason_counts": fallback_reason_counts,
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
        selection_mode=args.selection_mode,
        min_score=args.min_score,
        min_score_margin=args.min_score_margin,
        max_label_mismatch_advantage=args.max_label_mismatch_advantage,
        append_base_record_for_selected=args.append_base_record_for_selected,
        require_label_disagreement_for_selected=args.require_label_disagreement_for_selected,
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
        "selection_mode": args.selection_mode,
        "min_score": args.min_score,
        "min_score_margin": args.min_score_margin,
        "max_label_mismatch_advantage": args.max_label_mismatch_advantage,
        "append_base_record_for_selected": args.append_base_record_for_selected,
        "require_label_disagreement_for_selected": args.require_label_disagreement_for_selected,
        "train_summary": train_summary,
    }
    save_json(args.output_dir / "summary.json", summary)
    print(f"Saved filtered generator dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
