import argparse
import math
import site
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

vendor_dir = Path(__file__).resolve().parents[1] / ".vendor"
if vendor_dir.is_dir() and str(vendor_dir) not in sys.path:
    sys.path.insert(0, str(vendor_dir))

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data import WeightedRandomSampler
from transformers import AutoTokenizer
from transformers import get_linear_schedule_with_warmup


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.verifier_dataset import JsonlClassificationDataset
from src.models.verifier_multitask_model import MultiTaskRationaleVerifier
from src.train.metrics import build_classification_error_slices
from src.train.metrics import build_prediction_map
from src.train.metrics import compute_classification_metrics
from src.train.metrics import compute_pairwise_accuracy
from src.train.metrics import sample_examples
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl
from src.utils.logging import configure_logging
from src.utils.seed import set_seed


DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "verifier_distilroberta_averitec_candidate_gpu.yaml"


class MultiTaskVerifierCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features: list[dict]) -> dict:
        texts = [feature["packed_input"] for feature in features]
        encoded = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["quality_labels"] = torch.tensor(
            [float(feature["quality_target"]) for feature in features],
            dtype=torch.float32,
        )
        encoded["verdict_labels"] = torch.tensor(
            [float(feature["verdict_correct"]) for feature in features],
            dtype=torch.float32,
        )
        encoded["grounded_labels"] = torch.tensor(
            [float(feature["grounded"]) for feature in features],
            dtype=torch.float32,
        )
        encoded["metadata"] = features
        return encoded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a multitask verdict+grounded verifier.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-dev-examples", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--pair-dir", type=str, default=None)
    parser.add_argument("--input-mode", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--verdict-loss-weight", type=float, default=1.0)
    parser.add_argument("--grounded-loss-weight", type=float, default=1.0)
    parser.add_argument("--positive-sample-weight", type=float, default=None)
    parser.add_argument("--ungrounded-sample-weight", type=float, default=None)
    parser.add_argument("--verdict-wrong-sample-weight", type=float, default=None)
    return parser.parse_args()


def load_config(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config is None:
        raise ValueError(f"Config file is empty: {config_path}")
    return config


def override_config(config: dict, args: argparse.Namespace) -> dict:
    config = dict(config)
    if args.run_name is not None:
        config["run_name"] = args.run_name
    if args.num_epochs is not None:
        config["num_epochs"] = args.num_epochs
    if args.max_train_examples is not None:
        config["max_train_examples"] = args.max_train_examples
    if args.max_dev_examples is not None:
        config["max_dev_examples"] = args.max_dev_examples
    if args.max_test_examples is not None:
        config["max_test_examples"] = args.max_test_examples
    if args.output_root is not None:
        config["output_root"] = args.output_root
    if args.data_dir is not None:
        config["data_dir"] = args.data_dir
    if args.pair_dir is not None:
        config["pair_dir"] = args.pair_dir
    if args.input_mode is not None:
        config["input_mode"] = args.input_mode
    if args.model_name is not None:
        config["model_name"] = args.model_name
    config["verdict_loss_weight"] = float(args.verdict_loss_weight)
    config["grounded_loss_weight"] = float(args.grounded_loss_weight)
    if args.positive_sample_weight is not None:
        config["positive_sample_weight"] = args.positive_sample_weight
    if args.ungrounded_sample_weight is not None:
        config["ungrounded_sample_weight"] = args.ungrounded_sample_weight
    if args.verdict_wrong_sample_weight is not None:
        config["verdict_wrong_sample_weight"] = args.verdict_wrong_sample_weight
    config["training_schema"] = "multitask_verdict_grounded"
    config["quality_score_combination"] = "product"
    return config


def resolve_output_dir(config: dict, args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir

    run_name = args.run_name or config.get("run_name") or "verifier_multitask"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return REPO_ROOT / config["output_root"] / f"{timestamp}_{run_name}"


def build_dataloader(
    dataset: JsonlClassificationDataset,
    tokenizer,
    batch_size: int,
    shuffle: bool,
    max_length: int,
    num_workers: int,
    pin_memory: bool,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    collator = MultiTaskVerifierCollator(tokenizer=tokenizer, max_length=max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )


def build_train_sampler(
    dataset: JsonlClassificationDataset,
    config: dict,
) -> WeightedRandomSampler | None:
    positive_weight = float(config.get("positive_sample_weight", 1.0))
    ungrounded_weight = float(config.get("ungrounded_sample_weight", 1.0))
    verdict_wrong_weight = float(config.get("verdict_wrong_sample_weight", 1.0))

    weights: list[float] = []
    has_non_default_weight = False
    for record in dataset.records:
        weight = 1.0
        if int(record["target"]) == 1:
            weight *= positive_weight
        else:
            negative_mode = record.get("negative_mode")
            if negative_mode == "ungrounded":
                weight *= ungrounded_weight
            elif negative_mode == "verdict_wrong":
                weight *= verdict_wrong_weight

        if abs(weight - 1.0) > 1e-8:
            has_non_default_weight = True
        weights.append(weight)

    if not has_non_default_weight:
        return None

    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )


def build_head_loss(dataset: JsonlClassificationDataset, field_name: str, device: torch.device) -> torch.nn.Module:
    positives = sum(int(record[field_name]) for record in dataset.records)
    negatives = len(dataset.records) - positives
    if positives == 0 or negatives == 0:
        return torch.nn.BCEWithLogitsLoss()
    pos_weight = torch.tensor([negatives / positives], dtype=torch.float32, device=device)
    return torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def save_checkpoint(path: Path, model: torch.nn.Module, extra: dict | None = None) -> None:
    payload = {"model_state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: Path, model: torch.nn.Module, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def split_batch(batch: dict, device: torch.device) -> tuple[dict, dict[str, torch.Tensor], list[dict]]:
    metadata = batch["metadata"]
    labels = {
        "quality": batch["quality_labels"].to(device),
        "verdict": batch["verdict_labels"].to(device),
        "grounded": batch["grounded_labels"].to(device),
    }
    model_inputs = {}
    for key, value in batch.items():
        if key in {"quality_labels", "verdict_labels", "grounded_labels", "metadata"}:
            continue
        model_inputs[key] = value.to(device)
    return model_inputs, labels, metadata


def combine_quality_scores(verdict_probs: torch.Tensor, grounded_probs: torch.Tensor) -> torch.Tensor:
    return verdict_probs * grounded_probs


def compute_joint_loss(
    outputs: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    verdict_loss_fn,
    grounded_loss_fn,
    verdict_loss_weight: float,
    grounded_loss_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    verdict_loss = verdict_loss_fn(outputs["verdict_logits"], labels["verdict"])
    grounded_loss = grounded_loss_fn(outputs["grounded_logits"], labels["grounded"])
    total_loss = verdict_loss_weight * verdict_loss + grounded_loss_weight * grounded_loss
    return total_loss, {
        "verdict_loss": float(verdict_loss.item()),
        "grounded_loss": float(grounded_loss.item()),
    }


def run_multitask_evaluation(
    model: torch.nn.Module,
    dataloader: DataLoader,
    verdict_loss_fn,
    grounded_loss_fn,
    verdict_loss_weight: float,
    grounded_loss_weight: float,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[dict, list[dict]]:
    model.eval()
    total_loss = 0.0
    total_verdict_loss = 0.0
    total_grounded_loss = 0.0
    total_batches = 0
    predictions = []

    with torch.no_grad():
        for batch in dataloader:
            model_inputs, labels, metadata = split_batch(batch, device)
            outputs = model(**model_inputs)
            total_batch_loss, loss_parts = compute_joint_loss(
                outputs=outputs,
                labels=labels,
                verdict_loss_fn=verdict_loss_fn,
                grounded_loss_fn=grounded_loss_fn,
                verdict_loss_weight=verdict_loss_weight,
                grounded_loss_weight=grounded_loss_weight,
            )
            verdict_probs = torch.sigmoid(outputs["verdict_logits"])
            grounded_probs = torch.sigmoid(outputs["grounded_logits"])
            quality_probs = combine_quality_scores(verdict_probs, grounded_probs)
            quality_logits = torch.logit(quality_probs.clamp(1e-6, 1 - 1e-6))

            total_loss += float(total_batch_loss.item())
            total_verdict_loss += loss_parts["verdict_loss"]
            total_grounded_loss += loss_parts["grounded_loss"]
            total_batches += 1

            quality_list = quality_probs.detach().cpu().tolist()
            quality_logits_list = quality_logits.detach().cpu().tolist()
            verdict_list = verdict_probs.detach().cpu().tolist()
            grounded_list = grounded_probs.detach().cpu().tolist()
            quality_targets = labels["quality"].detach().cpu().tolist()
            verdict_targets = labels["verdict"].detach().cpu().tolist()
            grounded_targets = labels["grounded"].detach().cpu().tolist()

            for (
                meta,
                quality_target,
                verdict_target,
                grounded_target,
                quality_logit,
                quality_score,
                verdict_score,
                grounded_score,
            ) in zip(
                metadata,
                quality_targets,
                verdict_targets,
                grounded_targets,
                quality_logits_list,
                quality_list,
                verdict_list,
                grounded_list,
            ):
                predictions.append(
                    {
                        "instance_id": meta["instance_id"],
                        "sample_id": meta["sample_id"],
                        "claim": meta["claim"],
                        "label": meta["label"],
                        "gold_label": meta["gold_label"],
                        "evidence_text": meta["evidence_text"],
                        "rationale_field": meta["rationale_field"],
                        "rationale": meta["rationale"],
                        "negative_mode": meta.get("negative_mode"),
                        "target": int(quality_target),
                        "quality_target": int(quality_target),
                        "verdict_correct_target": int(verdict_target),
                        "grounded_target": int(grounded_target),
                        "logit": float(quality_logit),
                        "score": float(quality_score),
                        "verdict_score": float(verdict_score),
                        "grounded_score": float(grounded_score),
                        "prediction": 1 if quality_score >= threshold else 0,
                    }
                )

    quality_metrics = compute_classification_metrics(
        targets=[item["quality_target"] for item in predictions],
        probabilities=[item["score"] for item in predictions],
        threshold=threshold,
    )
    verdict_metrics = compute_classification_metrics(
        targets=[item["verdict_correct_target"] for item in predictions],
        probabilities=[item["verdict_score"] for item in predictions],
        threshold=threshold,
    )
    grounded_metrics = compute_classification_metrics(
        targets=[item["grounded_target"] for item in predictions],
        probabilities=[item["grounded_score"] for item in predictions],
        threshold=threshold,
    )
    quality_metrics["loss"] = total_loss / max(total_batches, 1)
    quality_metrics["verdict_loss"] = total_verdict_loss / max(total_batches, 1)
    quality_metrics["grounded_loss"] = total_grounded_loss / max(total_batches, 1)
    quality_metrics["verdict_head_metrics"] = verdict_metrics
    quality_metrics["grounded_head_metrics"] = grounded_metrics
    return quality_metrics, predictions


def save_error_analysis(
    output_dir: Path,
    predictions: list[dict],
    pair_records: list[dict],
    seed: int,
) -> None:
    error_dir = output_dir / "error_analysis"
    error_dir.mkdir(parents=True, exist_ok=True)

    classification_slices = build_classification_error_slices(
        predictions=predictions,
        limit=50,
        seed=seed,
    )
    prediction_map = build_prediction_map(predictions)
    _, pair_slices = compute_pairwise_accuracy(pair_records, prediction_map)

    write_jsonl(
        error_dir / "false_positive_rationales.jsonl",
        classification_slices["false_positive_rationales"],
    )
    write_jsonl(
        error_dir / "false_negative_rationales.jsonl",
        classification_slices["false_negative_rationales"],
    )
    write_jsonl(
        error_dir / "correctly_ranked_hard_negatives.jsonl",
        sample_examples(pair_slices["correctly_ranked_hard_negatives"], limit=50, seed=seed),
    )
    write_jsonl(
        error_dir / "incorrectly_ranked_pairs.jsonl",
        sample_examples(pair_slices["incorrectly_ranked_pairs"], limit=50, seed=seed),
    )


def evaluate_split(
    model: torch.nn.Module,
    dataset: JsonlClassificationDataset,
    pair_records: list[dict],
    tokenizer,
    config: dict,
    device: torch.device,
    verdict_loss_fn,
    grounded_loss_fn,
    split_name: str,
    output_dir: Path,
) -> dict:
    dataloader = build_dataloader(
        dataset=dataset,
        tokenizer=tokenizer,
        batch_size=config["eval_batch_size"],
        shuffle=False,
        max_length=config["max_length"],
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
    )
    metrics, predictions = run_multitask_evaluation(
        model=model,
        dataloader=dataloader,
        verdict_loss_fn=verdict_loss_fn,
        grounded_loss_fn=grounded_loss_fn,
        verdict_loss_weight=float(config.get("verdict_loss_weight", 1.0)),
        grounded_loss_weight=float(config.get("grounded_loss_weight", 1.0)),
        device=device,
        threshold=config.get("threshold", 0.5),
    )
    prediction_map = build_prediction_map(predictions)
    pair_metrics, _ = compute_pairwise_accuracy(pair_records, prediction_map)
    if pair_metrics is not None:
        metrics.update(pair_metrics)

    write_jsonl(output_dir / f"{split_name}_predictions.jsonl", predictions)
    save_json(output_dir / f"{split_name}_metrics.json", metrics)
    save_error_analysis(output_dir / f"{split_name}_analysis", predictions, pair_records, config["seed"])
    return metrics


def train_multitask_classifier(
    model: torch.nn.Module,
    train_dataloader: DataLoader,
    dev_dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    verdict_loss_fn,
    grounded_loss_fn,
    device: torch.device,
    num_epochs: int,
    warmup_ratio: float,
    output_dir: Path,
    selection_metric: str,
    verdict_loss_weight: float,
    grounded_loss_weight: float,
    use_amp: bool,
) -> dict:
    total_steps = max(len(train_dataloader) * num_epochs, 1)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_metric = None
    best_checkpoint_path = output_dir / "best_model.pt"
    history = []

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        running_verdict_loss = 0.0
        running_grounded_loss = 0.0

        for batch in train_dataloader:
            optimizer.zero_grad(set_to_none=True)
            model_inputs, labels, _ = split_batch(batch, device)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = model(**model_inputs)
                    total_loss, loss_parts = compute_joint_loss(
                        outputs=outputs,
                        labels=labels,
                        verdict_loss_fn=verdict_loss_fn,
                        grounded_loss_fn=grounded_loss_fn,
                        verdict_loss_weight=verdict_loss_weight,
                        grounded_loss_weight=grounded_loss_weight,
                    )
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(**model_inputs)
                total_loss, loss_parts = compute_joint_loss(
                    outputs=outputs,
                    labels=labels,
                    verdict_loss_fn=verdict_loss_fn,
                    grounded_loss_fn=grounded_loss_fn,
                    verdict_loss_weight=verdict_loss_weight,
                    grounded_loss_weight=grounded_loss_weight,
                )
                total_loss.backward()
                optimizer.step()

            scheduler.step()
            running_loss += float(total_loss.item())
            running_verdict_loss += loss_parts["verdict_loss"]
            running_grounded_loss += loss_parts["grounded_loss"]

        dev_metrics, _ = run_multitask_evaluation(
            model=model,
            dataloader=dev_dataloader,
            verdict_loss_fn=verdict_loss_fn,
            grounded_loss_fn=grounded_loss_fn,
            verdict_loss_weight=verdict_loss_weight,
            grounded_loss_weight=grounded_loss_weight,
            device=device,
            threshold=0.5,
        )
        epoch_summary = {
            "epoch": epoch,
            "train_loss": running_loss / max(len(train_dataloader), 1),
            "train_verdict_loss": running_verdict_loss / max(len(train_dataloader), 1),
            "train_grounded_loss": running_grounded_loss / max(len(train_dataloader), 1),
            "dev_loss": dev_metrics["loss"],
            "dev_accuracy": dev_metrics["accuracy"],
            "dev_precision": dev_metrics["precision"],
            "dev_recall": dev_metrics["recall"],
            "dev_f1": dev_metrics["f1"],
            "dev_auroc": dev_metrics["auroc"],
            "dev_verdict_f1": dev_metrics["verdict_head_metrics"]["f1"],
            "dev_grounded_f1": dev_metrics["grounded_head_metrics"]["f1"],
        }
        history.append(epoch_summary)

        metric_value = dev_metrics.get(selection_metric)
        if metric_value is None:
            metric_value = dev_metrics["f1"]
        if best_metric is None or metric_value > best_metric:
            best_metric = metric_value
            save_checkpoint(
                best_checkpoint_path,
                model,
                extra={"epoch": epoch, "selection_metric": selection_metric},
            )

    return {
        "best_metric": best_metric,
        "best_checkpoint_path": str(best_checkpoint_path),
        "history": history,
    }


def main() -> None:
    args = parse_args()
    config = override_config(load_config(args.config), args)
    output_dir = resolve_output_dir(config, args)
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_logging(output_dir / "train.log")
    set_seed(config["seed"])

    if args.config.exists():
        shutil.copy2(args.config, output_dir / "config.yaml")
    save_json(output_dir / "resolved_config.json", config)

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
    tokenizer.save_pretrained(output_dir / "tokenizer")

    train_dataset = JsonlClassificationDataset(
        REPO_ROOT / config["data_dir"] / "train.jsonl",
        max_examples=config.get("max_train_examples"),
        input_mode=config.get("input_mode", "full"),
    )
    dev_dataset = JsonlClassificationDataset(
        REPO_ROOT / config["data_dir"] / "dev.jsonl",
        max_examples=config.get("max_dev_examples"),
        input_mode=config.get("input_mode", "full"),
    )
    test_dataset = JsonlClassificationDataset(
        REPO_ROOT / config["data_dir"] / "test.jsonl",
        max_examples=config.get("max_test_examples"),
        input_mode=config.get("input_mode", "full"),
    )

    train_pairs = list(read_jsonl(REPO_ROOT / config["pair_dir"] / "train.jsonl"))
    dev_pairs = list(read_jsonl(REPO_ROOT / config["pair_dir"] / "dev.jsonl"))
    test_pairs = list(read_jsonl(REPO_ROOT / config["pair_dir"] / "test.jsonl"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_sampler = build_train_sampler(train_dataset, config)
    train_dataloader = build_dataloader(
        dataset=train_dataset,
        tokenizer=tokenizer,
        batch_size=config["train_batch_size"],
        shuffle=True,
        max_length=config["max_length"],
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
        sampler=train_sampler,
    )
    dev_dataloader = build_dataloader(
        dataset=dev_dataset,
        tokenizer=tokenizer,
        batch_size=config["eval_batch_size"],
        shuffle=False,
        max_length=config["max_length"],
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = MultiTaskRationaleVerifier(
        model_name=config["model_name"],
        dropout=config.get("classifier_dropout", 0.1),
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    verdict_loss_fn = build_head_loss(train_dataset, field_name="verdict_correct", device=device)
    grounded_loss_fn = build_head_loss(train_dataset, field_name="grounded", device=device)

    train_summary = train_multitask_classifier(
        model=model,
        train_dataloader=train_dataloader,
        dev_dataloader=dev_dataloader,
        optimizer=optimizer,
        verdict_loss_fn=verdict_loss_fn,
        grounded_loss_fn=grounded_loss_fn,
        device=device,
        num_epochs=int(config["num_epochs"]),
        warmup_ratio=float(config["warmup_ratio"]),
        output_dir=output_dir,
        selection_metric=config.get("selection_metric", "f1"),
        verdict_loss_weight=float(config.get("verdict_loss_weight", 1.0)),
        grounded_loss_weight=float(config.get("grounded_loss_weight", 1.0)),
        use_amp=bool(config.get("use_amp", True) and device.type == "cuda"),
    )
    save_json(output_dir / "train_history.json", train_summary)

    load_checkpoint(Path(train_summary["best_checkpoint_path"]), model, device)
    dev_metrics = evaluate_split(
        model=model,
        dataset=dev_dataset,
        pair_records=dev_pairs,
        tokenizer=tokenizer,
        config=config,
        device=device,
        verdict_loss_fn=verdict_loss_fn,
        grounded_loss_fn=grounded_loss_fn,
        split_name="dev",
        output_dir=output_dir,
    )
    test_metrics = evaluate_split(
        model=model,
        dataset=test_dataset,
        pair_records=test_pairs,
        tokenizer=tokenizer,
        config=config,
        device=device,
        verdict_loss_fn=verdict_loss_fn,
        grounded_loss_fn=grounded_loss_fn,
        split_name="test",
        output_dir=output_dir,
    )

    summary = {
        "device": str(device),
        "input_mode": config.get("input_mode", "full"),
        "training_schema": config["training_schema"],
        "quality_score_combination": config["quality_score_combination"],
        "train_examples": len(train_dataset),
        "dev_examples": len(dev_dataset),
        "test_examples": len(test_dataset),
        "train_pairs": len(train_pairs),
        "dev_pairs": len(dev_pairs),
        "test_pairs": len(test_pairs),
        "best_checkpoint_path": train_summary["best_checkpoint_path"],
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
    }
    save_json(output_dir / "run_summary.json", summary)
    print(f"Training complete. Outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
