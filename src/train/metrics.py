import random

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import roc_auc_score


def compute_classification_metrics(
    targets: list[int],
    probabilities: list[float],
    threshold: float = 0.5,
) -> dict:
    predictions = [1 if prob >= threshold else 0 for prob in probabilities]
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
        metrics["auroc"] = roc_auc_score(targets, probabilities)
    except ValueError:
        metrics["auroc"] = None

    return metrics


def build_prediction_map(predictions: list[dict]) -> dict:
    return {item["instance_id"]: item for item in predictions}


def compute_pairwise_accuracy(
    pair_records: list[dict],
    prediction_map: dict,
) -> tuple[dict | None, dict[str, list[dict]]]:
    if not pair_records:
        return None, {
            "correctly_ranked_hard_negatives": [],
            "incorrectly_ranked_pairs": [],
        }

    correct = 0
    judged = 0
    correct_examples = []
    incorrect_examples = []

    for pair in pair_records:
        pos_prediction = prediction_map.get(pair["positive_instance_id"])
        neg_prediction = prediction_map.get(pair["negative_instance_id"])
        if pos_prediction is None or neg_prediction is None:
            continue

        pos_score = pos_prediction["score"]
        neg_score = neg_prediction["score"]
        example = {
            "pair_id": pair["pair_id"],
            "sample_id": pair["sample_id"],
            "label": pair.get("label", pair.get("gold_label")),
            "negative_field": pair["negative_field"],
            "positive_score": pos_score,
            "negative_score": neg_score,
            "positive_rationale": pos_prediction["rationale"],
            "negative_rationale": neg_prediction["rationale"],
            "claim": pos_prediction["claim"],
            "evidence_text": pos_prediction["evidence_text"],
        }
        judged += 1

        if pos_score > neg_score:
            correct += 1
            correct_examples.append(example)
        else:
            incorrect_examples.append(example)

    if judged == 0:
        return None, {
            "correctly_ranked_hard_negatives": [],
            "incorrectly_ranked_pairs": [],
        }

    return (
        {"pairwise_accuracy": correct / judged, "num_pairs": judged},
        {
            "correctly_ranked_hard_negatives": correct_examples,
            "incorrectly_ranked_pairs": incorrect_examples,
        },
    )


def sample_examples(
    examples: list[dict],
    limit: int = 50,
    seed: int = 42,
) -> list[dict]:
    if len(examples) <= limit:
        return examples
    rng = random.Random(seed)
    return rng.sample(examples, limit)


def build_classification_error_slices(
    predictions: list[dict],
    limit: int = 50,
    seed: int = 42,
) -> dict[str, list[dict]]:
    false_positives = []
    false_negatives = []

    for item in predictions:
        predicted_label = item["prediction"]
        gold_label = item["target"]
        if predicted_label == 1 and gold_label == 0:
            false_positives.append(item)
        elif predicted_label == 0 and gold_label == 1:
            false_negatives.append(item)

    return {
        "false_positive_rationales": sample_examples(false_positives, limit, seed),
        "false_negative_rationales": sample_examples(false_negatives, limit, seed),
    }
