import argparse
import math
import site
import shutil
import sys
from dataclasses import dataclass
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
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_recall_fscore_support
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from transformers import AutoModelForSeq2SeqLM
from transformers import AutoTokenizer
from transformers import get_linear_schedule_with_warmup


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generation.formatting import parse_generator_output
from src.utils.io import read_jsonl
from src.utils.io import save_json
from src.utils.io import write_jsonl
from src.utils.logging import configure_logging
from src.utils.seed import set_seed


LABELS = ["SUPPORTS", "REFUTES"]


def maybe_initialize_t5_decoder_from_encoder(model, enabled: bool) -> bool:
    if not enabled:
        return False
    config = getattr(model, "config", None)
    if config is None or getattr(config, "model_type", None) != "t5":
        return False
    if not hasattr(model, "encoder") or not hasattr(model, "decoder"):
        return False

    encoder = model.encoder
    decoder = model.decoder

    with torch.no_grad():
        if hasattr(encoder, "final_layer_norm") and hasattr(decoder, "final_layer_norm"):
            decoder.final_layer_norm.weight.copy_(encoder.final_layer_norm.weight)

        num_blocks = min(len(encoder.block), len(decoder.block))
        for block_index in range(num_blocks):
            enc_block = encoder.block[block_index]
            dec_block = decoder.block[block_index]

            enc_self_attn = enc_block.layer[0].SelfAttention
            dec_self_attn = dec_block.layer[0].SelfAttention
            dec_cross_attn = dec_block.layer[1].EncDecAttention
            enc_ff = enc_block.layer[1].DenseReluDense
            dec_ff = dec_block.layer[2].DenseReluDense

            for attr in ["q", "k", "v", "o"]:
                getattr(dec_self_attn, attr).weight.copy_(getattr(enc_self_attn, attr).weight)
                getattr(dec_cross_attn, attr).weight.copy_(getattr(enc_self_attn, attr).weight)

            if hasattr(enc_self_attn, "relative_attention_bias") and hasattr(dec_self_attn, "relative_attention_bias"):
                dec_self_attn.relative_attention_bias.weight.copy_(
                    enc_self_attn.relative_attention_bias.weight
                )

            dec_block.layer[0].layer_norm.weight.copy_(enc_block.layer[0].layer_norm.weight)
            dec_block.layer[1].layer_norm.weight.copy_(enc_block.layer[0].layer_norm.weight)
            dec_block.layer[2].layer_norm.weight.copy_(enc_block.layer[1].layer_norm.weight)

            dec_ff.wi.weight.copy_(enc_ff.wi.weight)
            dec_ff.wo.weight.copy_(enc_ff.wo.weight)

    return True


class GeneratorDataset(Dataset):
    def __init__(self, path: str | Path, max_examples: int | None = None):
        self.path = Path(path)
        self.records = list(read_jsonl(self.path))
        if max_examples is not None:
            self.records = self.records[:max_examples]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return dict(self.records[index])


@dataclass
class GeneratorCollator:
    tokenizer: object
    max_input_length: int
    max_target_length: int

    def __call__(self, features: list[dict]) -> dict:
        prompts = [feature["prompt"] for feature in features]
        targets = [feature["target_text"] for feature in features]
        model_inputs = self.tokenizer(
            prompts,
            truncation=True,
            padding=True,
            max_length=self.max_input_length,
            return_tensors="pt",
        )
        labels = self.tokenizer(
            text_target=targets,
            truncation=True,
            padding=True,
            max_length=self.max_target_length,
            return_tensors="pt",
        )["input_ids"]
        labels[labels == self.tokenizer.pad_token_id] = -100
        model_inputs["labels"] = labels
        model_inputs["metadata"] = features
        return model_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight verdict+rationale generator.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-dev-examples", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    return parser.parse_args()


def load_config(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config is None:
        raise ValueError(f"Empty config file: {config_path}")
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
    if args.data_dir is not None:
        config["data_dir"] = args.data_dir
    return config


def resolve_output_dir(config: dict, args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = config.get("run_name", "generator")
    return REPO_ROOT / config["output_root"] / f"{timestamp}_{run_name}"


def build_dataloader(dataset: Dataset, tokenizer, config: dict, split: str) -> DataLoader:
    collator = GeneratorCollator(
        tokenizer=tokenizer,
        max_input_length=int(config["max_input_length"]),
        max_target_length=int(config["max_target_length"]),
    )
    batch_size = int(config["train_batch_size"] if split == "train" else config["eval_batch_size"])
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=int(config.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
    )


def split_batch(batch: dict, device: torch.device) -> tuple[dict, list[dict]]:
    metadata = batch["metadata"]
    model_inputs = {}
    for key, value in batch.items():
        if key == "metadata":
            continue
        model_inputs[key] = value.to(device)
    return model_inputs, metadata


def evaluate_loss(model, dataloader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for batch in dataloader:
            model_inputs, _ = split_batch(batch, device)
            outputs = model(**model_inputs)
            total_loss += float(outputs.loss.item())
            total_batches += 1
    return total_loss / max(total_batches, 1)


def save_model_checkpoint(model, tokenizer, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


def compute_verdict_metrics(gold_labels: list[str], predicted_labels: list[str]) -> dict:
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        gold_labels,
        predicted_labels,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(gold_labels, predicted_labels),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    }


def run_generation_eval(
    model,
    tokenizer,
    dataset: GeneratorDataset,
    config: dict,
    device: torch.device,
    output_path: Path,
) -> dict:
    model.eval()
    dataloader = DataLoader(
        dataset,
        batch_size=int(config["eval_batch_size"]),
        shuffle=False,
        num_workers=int(config.get("num_workers", 0)),
        collate_fn=lambda features: features,
    )
    predictions = []

    with torch.no_grad():
        for batch_records in dataloader:
            prompts = [record["prompt"] for record in batch_records]
            encoded = tokenizer(
                prompts,
                truncation=True,
                padding=True,
                max_length=int(config["max_input_length"]),
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            outputs = model.generate(
                **encoded,
                max_new_tokens=int(config["generation_max_new_tokens"]),
                num_beams=int(config.get("generation_num_beams", 1)),
                do_sample=False,
            )
            decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            for record, generated_text in zip(batch_records, decoded):
                parsed = parse_generator_output(generated_text)
                predicted_verdict = parsed["predicted_verdict"] or "REFUTES"
                predictions.append(
                    {
                        "id": record["id"],
                        "claim": record["claim"],
                        "evidence_text": record["evidence_text"],
                        "gold_label": record["gold_label"],
                        "target_verdict": record["target_verdict"],
                        "predicted_verdict": predicted_verdict,
                        "predicted_rationale": parsed["rationale"],
                        "raw_text": parsed["raw_text"],
                        "parsed_ok": parsed["parsed_ok"],
                        "parsed_as_json": parsed["parsed_as_json"],
                    }
                )

    gold_labels = [record["gold_label"] for record in predictions]
    predicted_labels = [record["predicted_verdict"] for record in predictions]
    metrics = compute_verdict_metrics(gold_labels, predicted_labels)
    metrics["num_examples"] = len(predictions)
    metrics["parse_rate"] = sum(1 for record in predictions if record["parsed_ok"]) / max(len(predictions), 1)
    output_path.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path / "predictions.jsonl", predictions)
    save_json(output_path / "metrics.json", metrics)
    return metrics


def train_model(model, tokenizer, train_loader: DataLoader, dev_loader: DataLoader, config: dict, output_dir: Path, device: torch.device) -> dict:
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    grad_accum_steps = int(config.get("gradient_accumulation_steps", 1))
    total_steps = max(
        math.ceil(len(train_loader) / grad_accum_steps) * int(config["num_epochs"]),
        1,
    )
    warmup_steps = int(total_steps * float(config["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    use_amp = bool(config.get("use_amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history = []
    best_dev_loss = None
    best_checkpoint_path = output_dir / "best_model"

    for epoch in range(1, int(config["num_epochs"]) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            model_inputs, _ = split_batch(batch, device)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = model(**model_inputs)
                    loss = outputs.loss / grad_accum_steps
                scaler.scale(loss).backward()
                if step % grad_accum_steps == 0 or step == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            else:
                outputs = model(**model_inputs)
                loss = outputs.loss / grad_accum_steps
                loss.backward()
                if step % grad_accum_steps == 0 or step == len(train_loader):
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.item()) * grad_accum_steps

        train_loss = running_loss / max(len(train_loader), 1)
        dev_loss = evaluate_loss(model, dev_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "dev_loss": dev_loss,
            }
        )

        if best_dev_loss is None or dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            save_model_checkpoint(model, tokenizer, best_checkpoint_path)

    return {
        "best_dev_loss": best_dev_loss,
        "best_checkpoint_path": str(best_checkpoint_path),
        "history": history,
    }


def main() -> None:
    args = parse_args()
    config = override_config(load_config(args.config), args)
    output_dir = resolve_output_dir(config, args)
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "train.log")
    set_seed(int(config["seed"]))

    if args.config.exists():
        shutil.copy2(args.config, output_dir / "config.yaml")
    save_json(output_dir / "resolved_config.json", config)

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
    tokenizer.save_pretrained(output_dir / "tokenizer")

    train_dataset = GeneratorDataset(REPO_ROOT / config["data_dir"] / "train.jsonl", config.get("max_train_examples"))
    dev_dataset = GeneratorDataset(REPO_ROOT / config["data_dir"] / "dev.jsonl", config.get("max_dev_examples"))
    test_dataset = GeneratorDataset(REPO_ROOT / config["data_dir"] / "test.jsonl", config.get("max_test_examples"))

    train_loader = build_dataloader(train_dataset, tokenizer, config, "train")
    dev_loader = build_dataloader(dev_dataset, tokenizer, config, "dev")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSeq2SeqLM.from_pretrained(config["model_name"]).to(device)
    if maybe_initialize_t5_decoder_from_encoder(
        model,
        enabled=bool(config.get("init_decoder_from_encoder", False)),
    ):
        print("Initialized T5 decoder from encoder weights.")

    train_summary = train_model(model, tokenizer, train_loader, dev_loader, config, output_dir, device)
    save_json(output_dir / "train_history.json", train_summary)

    best_model_path = Path(train_summary["best_checkpoint_path"])
    model = AutoModelForSeq2SeqLM.from_pretrained(best_model_path).to(device)
    dev_metrics = run_generation_eval(model, tokenizer, dev_dataset, config, device, output_dir / "dev_eval")
    test_metrics = run_generation_eval(model, tokenizer, test_dataset, config, device, output_dir / "test_eval")

    summary = {
        "device": str(device),
        "model_name": config["model_name"],
        "input_mode": config.get("input_mode", "claim_evidence"),
        "train_examples": len(train_dataset),
        "dev_examples": len(dev_dataset),
        "test_examples": len(test_dataset),
        "best_checkpoint_path": train_summary["best_checkpoint_path"],
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
    }
    save_json(output_dir / "run_summary.json", summary)
    print(f"Training complete. Outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
