import argparse
import site
import shutil
import sys
from pathlib import Path

vendor_dir = Path(__file__).resolve().parents[1] / ".vendor"
if vendor_dir.is_dir() and str(vendor_dir) not in sys.path:
    sys.path.insert(0, str(vendor_dir))

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

import torch
import yaml
from torch.utils.data import DataLoader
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
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl
from src.utils.logging import configure_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained rationale verifier.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test", "both"], default="both")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--pair-dir", type=Path, default=None)
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> dict:
    config_path = args.config or args.run_dir / "resolved_config.json"
    if config_path.suffix == ".json":
        import json

        return json.loads(config_path.read_text(encoding="utf-8"))
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def build_dataloader(dataset, tokenizer, batch_size, max_length, num_workers, pin_memory):
    collator = VerifierCollator(tokenizer=tokenizer, max_length=max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )


def save_error_analysis(output_dir: Path, predictions: list[dict], pair_records: list[dict], seed: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    classification_slices = build_classification_error_slices(
        predictions=predictions,
        limit=50,
        seed=seed,
    )
    prediction_map = build_prediction_map(predictions)
    _, pair_slices = compute_pairwise_accuracy(pair_records, prediction_map)

    write_jsonl(output_dir / "false_positive_rationales.jsonl", classification_slices["false_positive_rationales"])
    write_jsonl(output_dir / "false_negative_rationales.jsonl", classification_slices["false_negative_rationales"])
    write_jsonl(
        output_dir / "correctly_ranked_hard_negatives.jsonl",
        sample_examples(pair_slices["correctly_ranked_hard_negatives"], limit=50, seed=seed),
    )
    write_jsonl(
        output_dir / "incorrectly_ranked_pairs.jsonl",
        sample_examples(pair_slices["incorrectly_ranked_pairs"], limit=50, seed=seed),
    )


def evaluate_split(
    split_name: str,
    config: dict,
    tokenizer,
    model,
    loss_fn,
    device: torch.device,
    output_dir: Path,
    data_dir: Path,
    pair_dir: Path,
) -> None:
    dataset = JsonlClassificationDataset(
        data_dir / f"{split_name}.jsonl",
        input_mode=config.get("input_mode", "full"),
    )
    pair_records = list(read_jsonl(pair_dir / f"{split_name}.jsonl"))
    dataloader = build_dataloader(
        dataset=dataset,
        tokenizer=tokenizer,
        batch_size=config["eval_batch_size"],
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
    pair_metrics, _ = compute_pairwise_accuracy(pair_records, build_prediction_map(predictions))
    if pair_metrics is not None:
        metrics.update(pair_metrics)

    write_jsonl(output_dir / f"{split_name}_predictions.jsonl", predictions)
    save_json(output_dir / f"{split_name}_metrics.json", metrics)
    save_error_analysis(output_dir / f"{split_name}_analysis", predictions, pair_records, config["seed"])


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.run_dir / "eval_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "eval.log")

    config = load_config(args)
    save_json(output_dir / "resolved_eval_config.json", config)
    if args.config is not None and args.config.exists():
        shutil.copy2(args.config, output_dir / "config.yaml")

    tokenizer_path = args.run_dir / "tokenizer"
    if tokenizer_path.exists():
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RationaleVerifier(
        model_name=config["model_name"],
        dropout=config.get("classifier_dropout", 0.1),
    ).to(device)
    checkpoint_path = args.checkpoint or args.run_dir / "best_model.pt"
    load_checkpoint(checkpoint_path, model, device)
    loss_fn = build_bce_with_logits_loss(device=device)
    data_dir = args.data_dir or REPO_ROOT / config["data_dir"]
    pair_dir = args.pair_dir or REPO_ROOT / config["pair_dir"]

    requested_splits = ["dev", "test"] if args.split == "both" else [args.split]
    for split_name in requested_splits:
        evaluate_split(
            split_name=split_name,
            config=config,
            tokenizer=tokenizer,
            model=model,
            loss_fn=loss_fn,
            device=device,
            output_dir=output_dir,
            data_dir=data_dir,
            pair_dir=pair_dir,
        )

    print(f"Evaluation complete. Outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
