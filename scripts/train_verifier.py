import argparse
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


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.collators import VerifierCollator
from src.data.verifier_dataset import JsonlClassificationDataset
from src.models.verifier_model import RationaleVerifier
from src.train.losses import build_bce_with_logits_loss
from src.train.metrics import build_classification_error_slices
from src.train.metrics import build_prediction_map
from src.train.metrics import compute_pairwise_accuracy
from src.train.metrics import sample_examples
from src.train.trainer import load_checkpoint
from src.train.trainer import run_evaluation
from src.train.trainer import train_classifier
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl
from src.utils.logging import configure_logging
from src.utils.seed import set_seed


DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "verifier_roberta_base.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a binary rationale verifier.")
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
    parser.add_argument("--positive-sample-weight", type=float, default=None)
    parser.add_argument("--ungrounded-sample-weight", type=float, default=None)
    parser.add_argument("--verdict-wrong-sample-weight", type=float, default=None)
    return parser.parse_args()


def load_config(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config is None:
        raise ValueError(f"Config file is empty: {config_path}")
    return config


def resolve_output_dir(config: dict, args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir

    run_name = args.run_name or config.get("run_name") or "verifier"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = REPO_ROOT / config["output_root"]
    return output_root / f"{timestamp}_{run_name}"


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
    if args.positive_sample_weight is not None:
        config["positive_sample_weight"] = args.positive_sample_weight
    if args.ungrounded_sample_weight is not None:
        config["ungrounded_sample_weight"] = args.ungrounded_sample_weight
    if args.verdict_wrong_sample_weight is not None:
        config["verdict_wrong_sample_weight"] = args.verdict_wrong_sample_weight
    return config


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
        target = int(record["target"])
        weight = 1.0
        if target == 1:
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
    collator = VerifierCollator(tokenizer=tokenizer, max_length=max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )


def compute_pos_weight(dataset: JsonlClassificationDataset) -> float | None:
    counts = Counter(record["target"] for record in dataset.records)
    positives = counts.get(1, 0)
    negatives = counts.get(0, 0)
    if positives == 0 or negatives == 0:
        return None
    return negatives / positives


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
    loss_fn,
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
    metrics, predictions = run_evaluation(
        model=model,
        dataloader=dataloader,
        loss_fn=loss_fn,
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

    train_sampler = build_train_sampler(train_dataset, config)
    train_dataloader = build_dataloader(
        dataset=train_dataset,
        tokenizer=tokenizer,
        batch_size=config["train_batch_size"],
        shuffle=True,
        max_length=config["max_length"],
        num_workers=config["num_workers"],
        pin_memory=torch.cuda.is_available(),
        sampler=train_sampler,
    )
    dev_dataloader = build_dataloader(
        dataset=dev_dataset,
        tokenizer=tokenizer,
        batch_size=config["eval_batch_size"],
        shuffle=False,
        max_length=config["max_length"],
        num_workers=config["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RationaleVerifier(
        model_name=config["model_name"],
        dropout=config.get("classifier_dropout", 0.1),
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    pos_weight = None
    if config.get("use_pos_weight", True):
        pos_weight = compute_pos_weight(train_dataset)
    loss_fn = build_bce_with_logits_loss(pos_weight=pos_weight, device=device)

    train_summary = train_classifier(
        model=model,
        train_dataloader=train_dataloader,
        dev_dataloader=dev_dataloader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        num_epochs=int(config["num_epochs"]),
        warmup_ratio=float(config["warmup_ratio"]),
        output_dir=output_dir,
        selection_metric=config.get("selection_metric", "f1"),
        use_amp=bool(config.get("use_amp", True) and device.type == "cuda"),
    )
    save_json(output_dir / "train_history.json", train_summary)

    load_checkpoint(train_summary["best_checkpoint_path"], model, device)
    dev_metrics = evaluate_split(
        model=model,
        dataset=dev_dataset,
        pair_records=dev_pairs,
        tokenizer=tokenizer,
        config=config,
        device=device,
        loss_fn=loss_fn,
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
        loss_fn=loss_fn,
        split_name="test",
        output_dir=output_dir,
    )

    summary = {
        "device": str(device),
        "input_mode": config.get("input_mode", "full"),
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
