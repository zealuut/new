import argparse
import site
import sys
from collections import Counter
from pathlib import Path

vendor_dir = Path(__file__).resolve().parents[1] / ".vendor"
if vendor_dir.is_dir() and str(vendor_dir) not in sys.path:
    sys.path.insert(0, str(vendor_dir))

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_recall_fscore_support


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "rerank" / "eval"
LABELS = ["SUPPORTS", "REFUTES"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one or more rerank result files.")
    parser.add_argument("--result-paths", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-errors", type=int, default=100)
    return parser.parse_args()


def evaluate_result_file(result_path: Path, output_dir: Path, max_errors: int) -> dict:
    records = list(read_jsonl(result_path))
    if not records:
        raise ValueError(f"Result file is empty: {result_path}")

    gold_labels = [str(record["gold_label"]).strip().upper() for record in records]
    predicted_labels = [str(record["selected_verdict"]).strip().upper() for record in records]

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        gold_labels,
        predicted_labels,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    selection_counts = Counter(record["selected_candidate_type"] for record in records)
    error_records = [
        {
            "id": record["id"],
            "claim": record.get("claim"),
            "evidence_text": record.get("evidence_text"),
            "gold_label": record["gold_label"],
            "selected_verdict": record["selected_verdict"],
            "selected_candidate_type": record["selected_candidate_type"],
            "selected_score": record["selected_score"],
            "selected_rationale": record["selected_rationale"],
            "all_candidate_types": record.get("all_candidate_types"),
            "all_predicted_verdicts": record.get("all_predicted_verdicts"),
            "all_scores": record.get("all_scores"),
        }
        for record in records
        if str(record["gold_label"]).strip().upper() != str(record["selected_verdict"]).strip().upper()
    ]

    method_name = str(records[0].get("method") or result_path.stem)
    summary = {
        "method": method_name,
        "result_path": str(result_path),
        "num_samples": len(records),
        "accuracy": accuracy_score(gold_labels, predicted_labels),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "selected_candidate_type_counts": dict(selection_counts),
        "selected_candidate_type_ratios": {
            key: value / len(records)
            for key, value in sorted(selection_counts.items())
        },
        "num_errors": len(error_records),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "metrics.json", summary)
    write_jsonl(output_dir / "error_cases.jsonl", error_records[:max_errors])
    return summary


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    comparison = []
    for result_path in args.result_paths:
        method_dir = args.output_dir / result_path.stem
        comparison.append(
            evaluate_result_file(
                result_path=result_path,
                output_dir=method_dir,
                max_errors=args.max_errors,
            )
        )

    comparison = sorted(
        comparison,
        key=lambda item: (item["accuracy"], item["macro_f1"]),
        reverse=True,
    )
    save_json(args.output_dir / "comparison.json", comparison)
    print(f"Saved rerank evaluation outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
