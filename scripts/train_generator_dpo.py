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
import torch.nn.functional as F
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


class PreferenceDataset(Dataset):
    def __init__(self, path: str | Path, max_examples: int | None = None):
        self.path = Path(path)
        self.records = list(read_jsonl(self.path))
        if max_examples is not None:
            self.records = self.records[:max_examples]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return dict(self.records[index])


class GenerationEvalDataset(Dataset):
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
class PreferenceCollator:
    tokenizer: object
    max_input_length: int
    max_target_length: int

    def __call__(self, features: list[dict]) -> dict:
        prompts = [feature["prompt"] for feature in features]
        prompt_batch = self.tokenizer(
            prompts,
            truncation=True,
            padding=True,
            max_length=self.max_input_length,
            return_tensors="pt",
        )

        chosen_labels = self.tokenizer(
            text_target=[feature["chosen_text"] for feature in features],
            truncation=True,
            padding=True,
            max_length=self.max_target_length,
            return_tensors="pt",
        )["input_ids"]
        rejected_labels = self.tokenizer(
            text_target=[feature["rejected_text"] for feature in features],
            truncation=True,
            padding=True,
            max_length=self.max_target_length,
            return_tensors="pt",
        )["input_ids"]

        chosen_labels[chosen_labels == self.tokenizer.pad_token_id] = -100
        rejected_labels[rejected_labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": prompt_batch["input_ids"],
            "attention_mask": prompt_batch["attention_mask"],
            "chosen_labels": chosen_labels,
            "rejected_labels": rejected_labels,
            "metadata": features,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a minimal seq2seq DPO generator.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-dev-examples", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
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
    return config


def resolve_output_dir(config: dict, args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return REPO_ROOT / config["output_root"] / f"{timestamp}_{config['run_name']}"


def build_pref_dataloader(dataset: Dataset, tokenizer, config: dict, split: str) -> DataLoader:
    collator = PreferenceCollator(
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


def sequence_log_probs(model, input_ids, attention_mask, labels) -> torch.Tensor:
    decoder_input_ids = model.prepare_decoder_input_ids_from_labels(labels=labels)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        decoder_input_ids=decoder_input_ids,
        use_cache=False,
    )
    logits = outputs.logits
    log_probs = F.log_softmax(logits, dim=-1)
    target_labels = labels.clone()
    loss_mask = target_labels.ne(-100)
    target_labels = target_labels.masked_fill(~loss_mask, 0)
    token_log_probs = torch.gather(
        log_probs,
        dim=-1,
        index=target_labels.unsqueeze(-1),
    ).squeeze(-1)
    token_log_probs = token_log_probs * loss_mask
    return token_log_probs.sum(dim=-1)


def dpo_batch_metrics(policy_model, ref_model, batch: dict, beta: float) -> tuple[torch.Tensor, dict]:
    chosen_logps = sequence_log_probs(
        policy_model,
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["chosen_labels"],
    )
    rejected_logps = sequence_log_probs(
        policy_model,
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["rejected_labels"],
    )
    with torch.no_grad():
        ref_chosen_logps = sequence_log_probs(
            ref_model,
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["chosen_labels"],
        )
        ref_rejected_logps = sequence_log_probs(
            ref_model,
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["rejected_labels"],
        )

    policy_logratios = chosen_logps - rejected_logps
    reference_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (policy_logratios - reference_logratios)
    losses = -F.logsigmoid(logits)
    accuracy = (logits > 0).float().mean()
    metrics = {
        "loss": float(losses.mean().item()),
        "reward_margin": float((policy_logratios - reference_logratios).mean().item()),
        "preference_accuracy": float(accuracy.item()),
    }
    return losses.mean(), metrics


def evaluate_preference(model, ref_model, dataloader: DataLoader, beta: float, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    total_margin = 0.0
    total_accuracy = 0.0
    total_batches = 0
    with torch.no_grad():
        for batch in dataloader:
            model_inputs, _ = split_batch(batch, device)
            loss, metrics = dpo_batch_metrics(model, ref_model, model_inputs, beta=beta)
            total_loss += float(loss.item())
            total_margin += metrics["reward_margin"]
            total_accuracy += metrics["preference_accuracy"]
            total_batches += 1
    if total_batches == 0:
        return {"loss": 0.0, "reward_margin": 0.0, "preference_accuracy": 0.0}
    return {
        "loss": total_loss / total_batches,
        "reward_margin": total_margin / total_batches,
        "preference_accuracy": total_accuracy / total_batches,
    }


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


def run_generation_eval(model, tokenizer, dataset: GenerationEvalDataset, config: dict, device: torch.device, output_path: Path) -> dict:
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
                        "predicted_verdict": predicted_verdict,
                        "predicted_rationale": parsed["rationale"],
                        "raw_text": parsed["raw_text"],
                        "parsed_ok": parsed["parsed_ok"],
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


def train_model(policy_model, ref_model, tokenizer, train_loader: DataLoader, dev_loader: DataLoader, config: dict, output_dir: Path, device: torch.device) -> dict:
    optimizer = AdamW(
        policy_model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    grad_accum_steps = int(config.get("gradient_accumulation_steps", 1))
    total_steps = max(math.ceil(len(train_loader) / grad_accum_steps) * int(config["num_epochs"]), 1)
    warmup_steps = int(total_steps * float(config["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    use_amp = bool(config.get("use_amp", False) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    beta = float(config.get("beta", 0.1))
    best_dev_loss = None
    history = []
    best_checkpoint_path = output_dir / "best_model"

    for epoch in range(1, int(config["num_epochs"]) + 1):
        policy_model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_margin = 0.0
        running_accuracy = 0.0

        for step, batch in enumerate(train_loader, start=1):
            model_inputs, _ = split_batch(batch, device)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    loss, metrics = dpo_batch_metrics(policy_model, ref_model, model_inputs, beta=beta)
                    loss = loss / grad_accum_steps
                scaler.scale(loss).backward()
                if step % grad_accum_steps == 0 or step == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            else:
                loss, metrics = dpo_batch_metrics(policy_model, ref_model, model_inputs, beta=beta)
                loss = loss / grad_accum_steps
                loss.backward()
                if step % grad_accum_steps == 0 or step == len(train_loader):
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item()) * grad_accum_steps
            running_margin += metrics["reward_margin"]
            running_accuracy += metrics["preference_accuracy"]

        train_metrics = {
            "loss": running_loss / max(len(train_loader), 1),
            "reward_margin": running_margin / max(len(train_loader), 1),
            "preference_accuracy": running_accuracy / max(len(train_loader), 1),
        }
        dev_metrics = evaluate_preference(policy_model, ref_model, dev_loader, beta=beta, device=device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_reward_margin": train_metrics["reward_margin"],
                "train_preference_accuracy": train_metrics["preference_accuracy"],
                "dev_loss": dev_metrics["loss"],
                "dev_reward_margin": dev_metrics["reward_margin"],
                "dev_preference_accuracy": dev_metrics["preference_accuracy"],
            }
        )

        if best_dev_loss is None or dev_metrics["loss"] < best_dev_loss:
            best_dev_loss = dev_metrics["loss"]
            save_model_checkpoint(policy_model, tokenizer, best_checkpoint_path)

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

    policy_init_dir = REPO_ROOT / config["policy_init_dir"]
    reference_model_dir = REPO_ROOT / config.get("reference_model_dir", config["policy_init_dir"])
    eval_data_dir = REPO_ROOT / config["eval_data_dir"]
    dpo_data_dir = REPO_ROOT / config["dpo_data_dir"]

    tokenizer = AutoTokenizer.from_pretrained(policy_init_dir / "tokenizer", use_fast=True)
    tokenizer.save_pretrained(output_dir / "tokenizer")

    train_dataset = PreferenceDataset(dpo_data_dir / "train.jsonl", config.get("max_train_examples"))
    dev_dataset = PreferenceDataset(dpo_data_dir / "dev.jsonl", config.get("max_dev_examples"))
    test_dataset = GenerationEvalDataset(eval_data_dir / "test.jsonl", config.get("max_test_examples"))
    eval_dev_dataset = GenerationEvalDataset(eval_data_dir / "dev.jsonl", config.get("max_dev_examples"))

    train_loader = build_pref_dataloader(train_dataset, tokenizer, config, "train")
    dev_loader = build_pref_dataloader(dev_dataset, tokenizer, config, "dev")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_model = AutoModelForSeq2SeqLM.from_pretrained(policy_init_dir / "best_model").to(device)
    ref_model = AutoModelForSeq2SeqLM.from_pretrained(reference_model_dir / "best_model").to(device)
    ref_model.eval()
    for parameter in ref_model.parameters():
        parameter.requires_grad = False

    if config.get("gradient_checkpointing", False):
        policy_model.gradient_checkpointing_enable()

    train_summary = train_model(policy_model, ref_model, tokenizer, train_loader, dev_loader, config, output_dir, device)
    save_json(output_dir / "train_history.json", train_summary)

    best_model_path = Path(train_summary["best_checkpoint_path"])
    policy_model = AutoModelForSeq2SeqLM.from_pretrained(best_model_path).to(device)

    preference_dev_metrics = evaluate_preference(policy_model, ref_model, dev_loader, beta=float(config.get("beta", 0.1)), device=device)
    generation_dev_metrics = run_generation_eval(policy_model, tokenizer, eval_dev_dataset, config, device, output_dir / "dev_eval")
    generation_test_metrics = run_generation_eval(policy_model, tokenizer, test_dataset, config, device, output_dir / "test_eval")

    summary = {
        "device": str(device),
        "model_name": str(policy_init_dir),
        "input_mode": config.get("input_mode", "claim_evidence"),
        "training_mode": "dpo_seq2seq_minimal",
        "policy_init_dir": str(policy_init_dir),
        "reference_model_dir": str(reference_model_dir),
        "dpo_data_dir": str(dpo_data_dir),
        "train_pairs": len(train_dataset),
        "dev_pairs": len(dev_dataset),
        "eval_dev_examples": len(eval_dev_dataset),
        "eval_test_examples": len(test_dataset),
        "best_checkpoint_path": train_summary["best_checkpoint_path"],
        "preference_dev_metrics": preference_dev_metrics,
        "generation_dev_metrics": generation_dev_metrics,
        "generation_test_metrics": generation_test_metrics,
    }
    save_json(output_dir / "run_summary.json", summary)
    print(f"DPO training complete. Outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
