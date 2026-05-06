import argparse
import math
import re
import site
import sys
from pathlib import Path

vendor_dir = Path(__file__).resolve().parents[1] / ".vendor"
if vendor_dir.is_dir() and str(vendor_dir) not in sys.path:
    sys.path.insert(0, str(vendor_dir))

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import roc_auc_score


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.metrics import build_prediction_map
from src.train.metrics import compute_pairwise_accuracy
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl


TOKEN_PATTERN = re.compile(r"\b\w+\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate weak verifier baselines.")
    parser.add_argument(
        "--classification-dir",
        type=Path,
        default=REPO_ROOT / "data" / "verifier_dataset" / "classification",
    )
    parser.add_argument(
        "--pair-dir",
        type=Path,
        default=REPO_ROOT / "data" / "verifier_dataset" / "pairs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "verifier_runs" / "weak_baselines",
    )
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def length_score(record: dict) -> float:
    return float(len(tokenize(record["rationale"])))


def overlap_score(record: dict) -> float:
    evidence_tokens = set(tokenize(record["evidence_text"]))
    rationale_tokens = tokenize(record["rationale"])
    if not rationale_tokens:
        return 0.0
    shared = sum(1 for token in rationale_tokens if token in evidence_tokens)
    return shared / len(rationale_tokens)


def compute_metrics(targets: list[int], scores: list[float], predictions: list[int]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets,
        predictions,
        average="binary",
        zero_division=0,
    )
    metrics = {
        "accuracy": accuracy_score(targets, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "num_examples": len(targets),
    }
    try:
        metrics["auroc"] = roc_auc_score(targets, scores)
    except ValueError:
        metrics["auroc"] = None
    return metrics


def candidate_thresholds(scores: list[float]) -> list[float]:
    unique_scores = sorted(set(scores))
    if len(unique_scores) <= 1:
        return unique_scores
    thresholds = []
    thresholds.append(unique_scores[0] - 1e-6)
    for left, right in zip(unique_scores, unique_scores[1:]):
        thresholds.append((left + right) / 2.0)
    thresholds.append(unique_scores[-1] + 1e-6)
    return thresholds


def tune_threshold(records: list[dict], scorer) -> dict:
    scores = [scorer(record) for record in records]
    targets = [int(record["target"]) for record in records]
    best = None

    for direction in ["ge", "le"]:
        for threshold in candidate_thresholds(scores):
            if direction == "ge":
                predictions = [1 if score >= threshold else 0 for score in scores]
            else:
                predictions = [1 if score <= threshold else 0 for score in scores]
            metrics = compute_metrics(targets, scores, predictions)
            candidate = {
                "threshold": threshold,
                "direction": direction,
                "metrics": metrics,
            }
            if best is None:
                best = candidate
                continue
            if candidate["metrics"]["f1"] > best["metrics"]["f1"]:
                best = candidate
                continue
            if (
                math.isclose(candidate["metrics"]["f1"], best["metrics"]["f1"])
                and candidate["metrics"]["accuracy"] > best["metrics"]["accuracy"]
            ):
                best = candidate
    return best


def build_predictions(records: list[dict], scorer, threshold: float, direction: str) -> list[dict]:
    predictions = []
    for record in records:
        score = scorer(record)
        prediction = 1 if (score >= threshold if direction == "ge" else score <= threshold) else 0
        predictions.append(
            {
                "instance_id": record["instance_id"],
                "sample_id": record["sample_id"],
                "claim": record["claim"],
                "label": record["label"],
                "evidence_text": record["evidence_text"],
                "rationale_field": record["rationale_field"],
                "rationale": record["rationale"],
                "target": int(record["target"]),
                "score": float(score),
                "prediction": prediction,
            }
        )
    return predictions


def evaluate_baseline(name: str, scorer, dev_records: list[dict], test_records: list[dict], pair_dir: Path, output_dir: Path) -> dict:
    tuned = tune_threshold(dev_records, scorer)
    dev_predictions = build_predictions(
        dev_records,
        scorer,
        tuned["threshold"],
        tuned["direction"],
    )
    test_predictions = build_predictions(
        test_records,
        scorer,
        tuned["threshold"],
        tuned["direction"],
    )

    dev_metrics = compute_metrics(
        [item["target"] for item in dev_predictions],
        [item["score"] for item in dev_predictions],
        [item["prediction"] for item in dev_predictions],
    )
    test_metrics = compute_metrics(
        [item["target"] for item in test_predictions],
        [item["score"] for item in test_predictions],
        [item["prediction"] for item in test_predictions],
    )

    dev_pair_metrics, _ = compute_pairwise_accuracy(
        list(read_jsonl(pair_dir / "dev.jsonl")),
        build_prediction_map(dev_predictions),
    )
    test_pair_metrics, _ = compute_pairwise_accuracy(
        list(read_jsonl(pair_dir / "test.jsonl")),
        build_prediction_map(test_predictions),
    )
    if dev_pair_metrics is not None:
        dev_metrics.update(dev_pair_metrics)
    if test_pair_metrics is not None:
        test_metrics.update(test_pair_metrics)

    baseline_dir = output_dir / name
    baseline_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(baseline_dir / "dev_predictions.jsonl", dev_predictions)
    write_jsonl(baseline_dir / "test_predictions.jsonl", test_predictions)
    save_json(
        baseline_dir / "summary.json",
        {
            "baseline": name,
            "selection": tuned,
            "dev_metrics": dev_metrics,
            "test_metrics": test_metrics,
        },
    )

    return {
        "baseline": name,
        "selection": tuned,
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dev_records = list(read_jsonl(args.classification_dir / "dev.jsonl"))
    test_records = list(read_jsonl(args.classification_dir / "test.jsonl"))

    summaries = []
    summaries.append(
        evaluate_baseline(
            name="length_only",
            scorer=length_score,
            dev_records=dev_records,
            test_records=test_records,
            pair_dir=args.pair_dir,
            output_dir=args.output_dir,
        )
    )
    summaries.append(
        evaluate_baseline(
            name="evidence_rationale_overlap",
            scorer=overlap_score,
            dev_records=dev_records,
            test_records=test_records,
            pair_dir=args.pair_dir,
            output_dir=args.output_dir,
        )
    )

    save_json(args.output_dir / "all_baselines_summary.json", summaries)
    print(f"Saved weak baseline results to {args.output_dir}")


if __name__ == "__main__":
    main()
